import contextlib
import json
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .utils.logger import logger
from .utils.metricas_rendimiento import MetricasRendimiento


class EntrenadorLoRA:
    """Prepara y entrena un adaptador LoRA/QLoRA sobre informes periciales."""

    def __init__(
        self,
        modelo_base,
        tokenizador,
        constructor_prompt,
        dispositivo: str,
        epocas: int = 2,
        ritmo_aprendizaje: float = 1e-4,
        max_tokens_prompt: int = 768,
        lora_rank: int = 8,
        lora_alpha: int = 16,
        lora_dropout: float = 0.0,
        offload_activaciones: bool = False,
        recortar_informes: bool = True,
    ):
        """Inicializa el entrenamiento sobre un modelo y tokenizador ya cargados.

        Parámetros:
            modelo_base: modelo que queremos adaptar a nuestros objetivos
            tokenizador: convertidor de los datos a un formato que el modelo puede procesar
            constructor_prompt: encargado de construir los mensajes que seran pasados al modelo
            dispositivo: indicativo de donde se ejecutara el modelo, pudiendo ser GPU o CPU
            epocas: numero de veces que se recorrera el conjunto de datos para entrenar al modelo
            ritmo_aprendizaje: la velocidad a la que se actualizan los parametros durante el aprendizaje
            max_tokens_prompt: maximo de tokens permitidos en el mensaje que se le envie al modelo
            lora_rank: rango del adaptador LoRA.
            lora_alpha: factor de escala del adaptador.
            lora_dropout: abandono aplicado por LoRA.
            offload_activaciones: guarda activaciones de GPU en CPU/RAM.
            recortar_informes: si es falso, un informe que supere el máximo lanza un error.
        """
        # Convertimos las variables recibidas en estado propio del entrenador.
        self.modelo_base = modelo_base
        self.tokenizador = tokenizador
        self.constructor_prompt = constructor_prompt
        self.dispositivo = dispositivo
        self.epocas = epocas
        self.ritmo_aprendizaje = ritmo_aprendizaje
        self.max_tokens_prompt = max_tokens_prompt
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.offload_activaciones = offload_activaciones
        self.recortar_informes = recortar_informes

        #Creamos nuestro modelo especializado en el problema concreto
        # `_crear_modelo` aplica LoRA; si el modelo base está cuantizado, el resultado es QLoRA.
        self.modelo = self._crear_modelo()

        # Activamos checkpointing para reducir la memoria usada durante el retroceso.
        self.modelo.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
        # La caché de generación se desactiva durante el entrenamiento con gradientes.
        self.modelo.config.use_cache = False

        #Cargamos el optimizador que vayamos a utilizar en el entrenamiento
        # El optimizador solo recibe los parámetros LoRA entrenables.
        self.optimizador = self._crear_optimizador()

    def _crear_optimizador(self):
        """Crea el optimizador AdamW sobre los parámetros entrenables."""
        #En nuestro caso vamos a hacer uso del optimizador Adam al cargarlo de la libreria de pytorch
        return torch.optim.AdamW(
            [parametro for parametro in self.modelo.parameters() if parametro.requires_grad],
            lr=self.ritmo_aprendizaje,
            weight_decay=0.01,
        )

    def _crear_modelo(self):
        """Aplica LoRA o, sobre un modelo cuantizado, QLoRA."""
        modelo_base = self.modelo_base
        # Un modelo cuantizado requiere activar gradientes sobre embeddings y checkpointing.
        if getattr(modelo_base, 'is_quantized', False):
            modelo_base = prepare_model_for_kbit_training(
                modelo_base,
                use_gradient_checkpointing=True,
            )
        #Parametrizacion del entrenador LoRA que vamos a utilizar
        # se considera QLoRA únicamente cuando el modelo base está cuantizado.
        configuracion = LoraConfig(
            r=self.lora_rank,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=['q_proj', 'v_proj'],
            task_type='CAUSAL_LM',
        )
        self.modelo_base = modelo_base

        #Devolucion del modelo especificado en la inicializacion junto con la configuracion de entrenador LoRA realizada
        return get_peft_model(modelo_base, configuracion)


    def _objetivo(self, caso: dict) -> torch.Tensor:
        """Tokeniza la salida JSON esperada para un caso de entrenamiento."""

        constructor = self.constructor_prompt.para(caso['salida'])
        salida = constructor.formato_salida.validar_salida(
            json.dumps(caso['salida'], ensure_ascii=False)
        )
        return self.tokenizador(
            json.dumps(salida, ensure_ascii=False, separators=(',', ':')),
            return_tensors='pt',
            add_special_tokens=False,
        )['input_ids'][0] #Ponemos 0 ya que el tokenizador devuelve en [1] el tamanyo del lote

    def _prompt_tokens(self, informe_markdown: str, caso: dict) -> torch.Tensor:
        """Metodo encargado de tokenizar las llamadas al sistema y al usuario del informe en especifico
                
        Parámetros:
            informe_markdown: texto del informe en formato markdown
            caso: caso al que pertenece; su salida determina las dimensiones pedidas

        Devuelve:
            Tensor de pytorch con el conjunto de identificadores del texto del informe tokenizado
        """

        #Tokenizamos el texto de del sistema y del usuario junto al texto del informe.
        #apply_chat_template nos permite seguir el formato de chat del modelo en especifico, usando los caracteres 
        # especiales propios para referirse a sistema y usuario
        return self.tokenizador.apply_chat_template(
            # mensajes construye los roles system y user del modelo.
            self.constructor_prompt.para(caso['salida']).mensajes(informe_markdown),
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors='pt',
            return_dict=True,
        )['input_ids'][0]

    #TODO la proporcion de inicio y fin deberia poder ser parametrizable como variable de entrada
    def _fragmento_tokens(self, tokens_informe: list[int], presupuesto: int) -> str:
        """Metodo encargado de decodificar un fragmento de texto en especifico, devolviendo una cantidad fija de 
        tokens de dicho fragmento y omitiendo la otra parte de estos
                        
        Parámetros:
            tokens_informe: identificadores de los tokens del informe completo
            presupuesto: cantidad de tokens que queremos mantener en un fragmento

        Devuelve:
            Fragmento inicial y final decodificado del texto en especifico.
        """
        #Nos aseguramos que el presupuesto es un numero positivo
        presupuesto = max(0, presupuesto)

        #Si el numero de tokens del informe es menor a nuestro limite devolvemos todo el texto decodificado
        if len(tokens_informe) <= presupuesto:
            return self.tokenizador.decode(tokens_informe, skip_special_tokens=True).strip()

        #Por el contrario si es mayor, tomamos una porcion del inicio y del final que cumpla el limite de tokens
        tokens_inicio = int(presupuesto * 0.6)
        tokens_final = presupuesto - tokens_inicio
        inicio = tokens_informe[:tokens_inicio]
        final = tokens_informe[-tokens_final:] if tokens_final else []

        #Para despues devolver dicha seccion descodificada y omitir la parte central
        return (
            self.tokenizador.decode(inicio, skip_special_tokens=True)
            + '\n\n[... contenido intermedio omitido ...]\n\n'
            + self.tokenizador.decode(final, skip_special_tokens=True)
        ).strip()

    def _compactar_informe(self, informe_markdown: str, caso: dict) -> str:
        """Metodo encargado de reducir el texto del informe hasta que no se pase del limiote de tokens al combinarlo con los tokens de la
        salida esperada y el prompt que le enviamos al modelo 
                        
        Parámetros:
            informe_markdown: texto del informe en formato markdown
            caso: diccionario que contiene la informacion de entrada que recibe el modelo sobre un informe pericial especifico

        Devuelve:
            fragmento reducido del informe pericial.
        """

        #Primero se sacan los tokens del texto del informe en formato markdown
        tokens_informe = self.tokenizador(
            informe_markdown,
            add_special_tokens=False,
        )['input_ids']

        #Obtenemos el numero de tokens que ocupa la salida esperada
        tokens_objetivo = self._objetivo(caso).numel()

        #Sacamos el numero de tokens que ocupa las directivas prompt que se envian al modelo + el numero de tokens de la salida esperada
        tokens_estructura = self._prompt_tokens('[INFORME]', caso).numel() + tokens_objetivo + 1

        #Una vez que tomamos la informacion vital se calcula cuantos tokens nos quedan del maximo especificado para rellenar
        presupuesto_informe = max(0, self.max_tokens_prompt - tokens_estructura)

        #Sacamos un fragmento que ocupe el numero de tokens que aun nos quede por usar hasta llegar al maximo
        fragmento = self._fragmento_tokens(tokens_informe, presupuesto_informe)

        #Se comprueba que el prompt tokens sobre el fragmento mas los tokens objetivo no superen el numero maximo de tokens, en caso de 
        # hacerlo se ira reduciendo el texto del informe en un 10% cada vez
        while (
            #Se suma 1 ya que hay que contar con el token de End of Sequence
            self._prompt_tokens(fragmento, caso).numel() + tokens_objetivo + 1
            > self.max_tokens_prompt
        ):
            #TODO, habria que hacer parametrizable o por lo menos colocarlo arriba claramente tanto la reduccion que se hace por cada 
            # vuelta como el margen que dejamos, es decir, el 0.9 y el -8
            presupuesto_informe = max(0, int(presupuesto_informe * 0.9) - 8)
            fragmento = self._fragmento_tokens(tokens_informe, presupuesto_informe)
            if presupuesto_informe == 0:
                raise ValueError('El prompt del sistema no deja espacio para el informe.')

        #Se devuelve el fragmento final que haya quedado del texto del informe
        return fragmento

    def ejemplo_entrenamiento(self, caso: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Metodo encargado preparar un ejemplo para que el modelo pueda entrenar sobre el
                        
        Parámetros:
            caso: diccionario que contiene la informacion de entrada que recibe el modelo sobre un informe pericial especifico

        Devuelve:
            Devolvemos el tensor con toda la informacion y las etiquetas para el calculo de la perdida.
        """
        #Primero se compacta el informe para que no supere el limite de tokens, salvo que el recorte este desactivado
        informe_compactado = (
            self._compactar_informe(caso['markdown'], caso)
            if self.recortar_informes
            else caso['markdown']
        )

        logger.debug(
            'Informe compacto preparado',
            longitud=len(informe_compactado),
            inicio=informe_compactado[:50],
        )

        print(f"informe: {len(informe_compactado)} {informe_compactado[:50]}")

        #Despues se saca los datos de entrada que recibira el modelo
        prompt = self._prompt_tokens(informe_compactado, caso)

        #Despues generamos los datos de salida que debe predecir el modelo y sobre los que aprendera
        objetivo = self._objetivo(caso)

        #Concatenamos multiples tensores en uno solo, teniendo este los identificadores de los tokens de los datos de 
        # entrada, la salida esperada y un token que marca el final de la informacion (el EOS "End Of Sequence")
        tokens = torch.cat([
            prompt,
            objetivo,
            torch.tensor([self.tokenizador.eos_token_id]),
        ])

        #Comprobamos que nuestro tensor no supere el maximo tamanyo de tokens que permitimos
        if tokens.numel() > self.max_tokens_prompt:
            raise ValueError(
                f'{caso["informe"]}: {tokens.numel()} tokens superan '
                f'el máximo {self.max_tokens_prompt}.'
            )

        # El prompt no contribuye a la pérdida; solo se aprende la salida JSON y EOS.
        #Clonamos los tokens del tensor debido a que buscamos aislar las etiquetas para usar solo la salida para el calculo de la perdida
        etiquetas = tokens.clone()

        #Por ello toda seccion que no pertenezca a la salida esperada, o lo que es lo mismo, toda seccion de entrada se e da el valor -100
        # para que esta sea ignorada
        etiquetas[:prompt.numel()] = -100

        #Devolvemos por tanto el tensor con toda la informacion y las etiquetas para el calculo de la perdida.
        return tokens, etiquetas

    @staticmethod
    def _es_error_cuda(error: RuntimeError) -> bool:
        """Metodo encargado detectar errores probocados por el limite de memoria de la cuda
                                
        Parámetros:
            error: error detectado

        Devuelve:
            Devolvemos si en efecto se debe al limite de la cuda o no.
        """

        #Sacamos el texto de error que hemos detectado
        mensaje = str(error).casefold()

        #Comprobamos palabras clave del mensaje para comprobar si el error en efecto es del cuda
        indicadores = ('out of memory', 'cudaerror', 'cuda error', 'cudart')

        #Devolvemos true si en efecto se ha encontrado alguno de los indicadores especificados
        return any(indicador in mensaje for indicador in indicadores)

    def _pasar_a_cpu(self) -> None:
        """Metodo encargado cambiar la ejecucion del modelo por cpu debido a un llenado de la cache de cuda"""
        logger.warning('La operación no cabe en CUDA; continuando en RAM/CPU')   
        
        print('La operación no cabe en CUDA; continuando en RAM/CPU.')
        #Cambio de ejecucion a cpu
        self.modelo.to('cpu', dtype=torch.float32)
        self.dispositivo = 'cpu'
        self.optimizador = self._crear_optimizador()

        #Vaciamos la cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _paso(self, tokens: torch.Tensor, etiquetas: torch.Tensor) -> torch.Tensor:
        """Ejecuta forward, calcula pérdida, backward y un paso del optimizador."""
        tokens = tokens.to(self.dispositivo)
        etiquetas = etiquetas.to(self.dispositivo)
        usar_autocast = self.dispositivo == 'cuda'
        tipo_autocast = next(self.modelo.parameters()).dtype
        # Optimización de memoria común a LoRA/QLoRA, no parte del algoritmo QLoRA en sí.
        if self.offload_activaciones and self.dispositivo == 'cuda':
            contexto = torch.autograd.graph.save_on_cpu(pin_memory=True)
        else:
            contexto = contextlib.nullcontext()
        with contexto, torch.autocast(
            device_type=self.dispositivo,
            dtype=tipo_autocast,
            enabled=usar_autocast,
        ):
            n_objetivo = int((etiquetas != -100).sum())
            logits = self.modelo(
                input_ids=tokens.unsqueeze(0),
                attention_mask=torch.ones_like(tokens).unsqueeze(0),
                logits_to_keep=n_objetivo + 1,
            ).logits[0, :-1]
        perdida = torch.nn.functional.cross_entropy(
            logits.float(), tokens[-n_objetivo:]
        )
        perdida.backward()
        self.optimizador.step()
        self.optimizador.zero_grad(set_to_none=True)
        return perdida.detach().to('cpu')

    @staticmethod
    def _formatear_duracion(segundos: float) -> str:
        horas, resto = divmod(int(segundos), 3600)
        minutos, segundos = divmod(resto, 60)
        return f'{horas:02d}:{minutos:02d}:{segundos:02d}'

    def entrenar(self, casos: list[dict]):
        """Entrena durante las épocas configuradas y devuelve el modelo PEFT."""
        if not casos:
            raise ValueError('No hay casos para entrenar LoRA.')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.modelo.train()
        self.optimizador.zero_grad(set_to_none=True)
        nombre_modelo = self.modelo_base.config._name_or_path
        logger.info(f'Modelo en entrenamiento: {nombre_modelo}')
        logger.info(
            'Configuración de entrenamiento',
            modelo=nombre_modelo,
            dispositivo=self.dispositivo,
            epocas=self.epocas,
            learning_rate=getattr(self, 'ritmo_aprendizaje', None),
            lora_rank=getattr(self, 'lora_rank', None),
            lora_alpha=getattr(self, 'lora_alpha', None),
            lora_dropout=getattr(self, 'lora_dropout', None),
            max_tokens_prompt=getattr(self, 'max_tokens_prompt', None),
            offload_activaciones=getattr(self, 'offload_activaciones', False),
            target_modules=['q_proj', 'v_proj'],
            cuantizado=bool(getattr(self.modelo_base, 'is_quantized', False)),
        )
        total_casos = self.epocas * len(casos)
        casos_completados = 0
        tiempos_epocas: list[float] = []
        loss_por_epoca: list[float] = []
        metricas = MetricasRendimiento(self.dispositivo)
        metricas.reiniciar_pico_vram()
        metricas.sincronizar()
        inicio_entrenamiento = time.perf_counter()
        tiempo_transcurrido = 0.0
        for epoca in range(1, self.epocas + 1):
            logger.info(
                'Inicio de época',
                epoca=epoca,
                total_epocas=self.epocas,
                casos=len(casos),
            )
            perdida_total = 0.0
            duracion_epoca = 0.0
            for numero, caso in enumerate(casos, 1):
                metricas.dispositivo = self.dispositivo
                metricas.sincronizar()
                inicio_caso = time.perf_counter()
                logger.info(
                    f'Procesando informe {numero}/{len(casos)} '
                    f'(época {epoca}/{self.epocas})...'
                )
                tokens, etiquetas = self.ejemplo_entrenamiento(caso)
                try:
                    perdida = self._paso(tokens, etiquetas)
                except RuntimeError as error:
                    if self.dispositivo != 'cuda' or not self._es_error_cuda(error):
                        raise
                    self.optimizador.zero_grad(set_to_none=True)
                    self._pasar_a_cpu()
                    perdida = self._paso(tokens, etiquetas)
                perdida_total += perdida.item()
                del tokens, etiquetas, perdida
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                casos_completados += 1
                metricas.dispositivo = self.dispositivo
                metricas.sincronizar()
                duracion_caso = time.perf_counter() - inicio_caso
                duracion_epoca += duracion_caso
                tiempo_transcurrido = time.perf_counter() - inicio_entrenamiento
                tiempo_restante = (
                    tiempo_transcurrido / casos_completados
                    * (total_casos - casos_completados)
                )
                logger.info(
                    f'  Informe {numero}/{len(casos)} terminado en '
                    f'{self._formatear_duracion(duracion_caso)}. '
                    f'Progreso {casos_completados}/{total_casos}; '
                    f'tiempo restante estimado: '
                    f'{self._formatear_duracion(tiempo_restante)} '
                    f'(entrenamiento en {self.dispositivo})'
                )
            duracion_epoca_redondeada = round(duracion_epoca, 4)
            perdida_media = round(perdida_total / len(casos), 6)
            tiempos_epocas.append(duracion_epoca_redondeada)
            loss_por_epoca.append(perdida_media)
            logger.info(
                f'Época {epoca}: pérdida {perdida_media:.4f} '
                f'({self._formatear_duracion(duracion_epoca_redondeada)})'
            )
        duracion_total = round(tiempo_transcurrido, 4)
        metricas.dispositivo = self.dispositivo
        self.metricas_entrenamiento = {
            'total_s': duracion_total,
            'epocas': self.epocas,
            'casos_entrenamiento': len(casos),
            'tiempo_medio_por_caso_s': round(duracion_total / total_casos, 4),
            'por_epoca_s': {
                **metricas.resumir_tiempos(
                    tiempos_epocas,
                    incluir_percentiles=False,
                ),
                'valores': tiempos_epocas,
            },
            'loss_por_epoca': loss_por_epoca,
            'vram_pico_mb': metricas.obtener_pico_vram_mb(),
        }
        # Restauramos el modo inferencia: durante el entrenamiento se desactivó la KV-cache
        # (use_cache=False) por ser incompatible con gradient_checkpointing y no aportar nada
        # en teacher forcing. Al terminar hay que desactivar el checkpointing y reactivar
        # use_cache=True para que model.generate() en la evaluación LoRA reutilice los K/V
        # del prompt en lugar de recalcular toda la secuencia en cada token generado.
        if hasattr(self.modelo, 'gradient_checkpointing_disable'):
            self.modelo.gradient_checkpointing_disable()
        if getattr(self.modelo, 'config', None) is not None:
            self.modelo.config.use_cache = True
        self.modelo.eval()
        return self.modelo
