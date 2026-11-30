from ..datos import CargadorInformes
from ..utils.logger import logger
from .matrices import mostrar_matrices_confusion
from .metricas import PREDICCION_INVALIDA, acierta, matriz_confusion, obtener_prediccion


class ComparadorResultados:
    """Resume y compara resultados de varias configuraciones de modelo.

    TODO: si se añaden más dimensiones evaluables, deberá parametrizarse el acceso
    a etiquetas, métricas y predicciones en lugar de asumir una sola clave de salida.
    """

    PREDICCION_INVALIDA = PREDICCION_INVALIDA

    def __init__(self, modelos: list[dict]):
        """Valida y almacena las configuraciones que se compararán.

        Parámetros:
            modelos: lista de diccionarios con nombre completo, abreviatura y resultados.
        """
        # Primero se comprueba que exista al menos una configuración de modelo.
        if not modelos:
            raise ValueError('Debe proporcionarse al menos un modelo.')

        #Set con las distintas abreviaturas bajo las que se han recogido los modelos
        abreviaturas = set()
        referencia_casos = None
        for modelo in modelos:
            #Primero se comprueba si los diccionarios de modelos tienen las tres claves necesarias para comparar su desempenyo
            if not isinstance(modelo, dict) or not {
                'nombre_completo', 'abreviatura', 'resultados'
            }.issubset(modelo):
                raise ValueError(
                    'Cada modelo debe incluir nombre_completo, abreviatura y resultados.'
                )
            #Se comprueba que el nombre completo del modelo no este vacio

            if not isinstance(modelo['nombre_completo'], str) or not modelo['nombre_completo'].strip():
                raise ValueError('El nombre completo de cada modelo debe ser texto no vacío.')
            
            #Agregamos la abreviatura y comprobamos que en efecto esta clave tiene un valor o que dos modelos no comparten abreviatura
            abreviatura = modelo['abreviatura']
            if not isinstance(abreviatura, str) or not abreviatura.strip():
                raise ValueError('La abreviatura de cada modelo debe ser texto no vacío.')
            if abreviatura in abreviaturas:
                raise ValueError(f'Abreviatura de modelo duplicada: {abreviatura!r}.')
            
            #Anyadimos la abreviatura a nuestro set
            abreviaturas.add(abreviatura)

            #Almacenamos los resultados del modelo y comprobamos que tengan el formato de una lista
            resultados = modelo['resultados']
            if not isinstance(resultados, list):
                raise TypeError(f'Los resultados de {abreviatura!r} deben ser una lista.')

            #Sacamos cada uno de los resultados del modelo que estan en formato de diccionarios compuestos por un id del 
            # informe y el valor que se predijo para dicho documento            
            casos = [(fila['id'], fila['esperada']) for fila in resultados]
            #Comprobamos que los valores escritos en la fila[esperada] se corresponden a los valores permitidos
            if any(valor not in CargadorInformes.VALORES_PERMITIDOS for _, valor in casos):
                raise ValueError(
                    f'Los resultados de {abreviatura!r} contienen una etiqueta no permitida.'
                )
            #Anyadimos los distintos casos (informes) sobre los que se a testeado el modelo, en caso de ya haber sido declarados 
            # (siempre lo hace el primer informe) comprobamos que coincidan estos entre los modelos
            if referencia_casos is None:
                referencia_casos = casos
            elif casos != referencia_casos:
                raise ValueError(
                    'Todos los modelos deben evaluarse sobre los mismos casos y orden.'
                )
        #Almacenamos los modelos como variable de la clase
        self.modelos = modelos

    @classmethod #Nos permite llamar al metodo sin necesidad de crear una instancia de la clase
    def _prediccion(cls, fila: dict) -> str:
        """Obtiene la predicción normalizada de una fila o marca un JSON inválido."""
        return obtener_prediccion(fila)

    @classmethod
    def _acierta(cls, fila: dict) -> bool:
        """Comprueba si la predicción normalizada coincide con la etiqueta esperada."""
        return acierta(fila)

    @classmethod
    def resumir(cls, modelo: dict) -> None:

        """Metodo encargado de mostrar por pantalla el desempeño del modelo, mostrando cuantas predicciones ha hecho, cuantas han sido 
           validas, cuantas a acertado y la tasa de valores que ha predicho
                        
        Parámetros:
            modelos: diccionario que establece las distintas caracteristicas de un modelo como son su nombre o sus resultados en el test
        """
        #Sacamos los resultados que obtuvo el modelo
        resultados = modelo['resultados']

        #Obtenemos el total de dichos resultados que saco
        total = len(resultados)

        #Comprobamos cuantas de dichas predicciones seguian el formato especificado
        validas = sum(obtener_prediccion(fila) != PREDICCION_INVALIDA for fila in resultados)
        
        #Sacamos el numero de aciertos que obtuvo el modelo
        correctas = sum(acierta(fila) for fila in resultados)
        logger.info(
            f"{modelo['nombre_completo']} ({modelo['abreviatura']}): "
            f'{correctas}/{total} correctos; JSON válido: {validas}/{total}'
        )
        
        #Ahora comprobamos la tasa con la que dio como resultado alguno de los valores permitidos
        for valor in sorted(CargadorInformes.VALORES_PERMITIDOS):
            esperadas = [fila for fila in resultados if fila['esperada'] == valor]
            aciertos = sum(acierta(fila) for fila in esperadas)
            predicciones = sum(obtener_prediccion(fila) == valor for fila in resultados)
            logger.info(
                f'  {valor}: aciertos {aciertos}/{len(esperadas)}; '
                f'predicciones {predicciones}/{total}'
            )

    @classmethod
    def _matriz_confusion(cls, resultados: list[dict], etiquetas: list[str]) -> list[list[int]]:
        """Construye la matriz esperado/predicho usando las etiquetas permitidas."""
        return matriz_confusion(resultados, etiquetas)

    def _mostrar_matrices_confusion(self) -> None:
        """Muestra una matriz de confusión por modelo comparado."""
        mostrar_matrices_confusion(self.modelos)

    def mostrar(self, mostrar_matrices: bool = True) -> None:
        """Metodo que muestra toda la informacion sobre el desempenyo de los modelos almacenados en la clase frente a unos informes 
        en especifico"""
        for modelo in self.modelos:
            self.resumir(modelo)
        if mostrar_matrices:
            self._mostrar_matrices_confusion()

        logger.info('Detalle por caso')
        for indice, referencia in enumerate(self.modelos[0]['resultados']):
            predicciones = ' | '.join(
                f"{modelo['abreviatura']}: "
                f'{obtener_prediccion(modelo["resultados"][indice])}'
                for modelo in self.modelos
            )
            logger.info(
                f"- {referencia['id']} | esperado: {referencia['esperada']} | "
                f'{predicciones}'
            )
