import json

from scripts.cargador_informes import CargadorInformes


class ConstructorPrompt:
    """Construye y valida los prompts para evaluar la coherencia de conclusiones."""

    clave_evaluacion = CargadorInformes.CLAVE_EVALUACION
    valores_permitidos = CargadorInformes.VALORES_PERMITIDOS

    criterio = {
        'dimension': 'coherencia_conclusiones',
        'elemento_evaluado': 'conclusiones',
        'objetivo': (
            'Comparar exclusivamente las conclusiones con el resto del informe pericial '
            'y determinar si son coherentes entre sí.'
        ),
        'criterios': [
            'Detectar contradicciones entre una conclusión y los antecedentes, hallazgos, análisis, limitaciones o propuestas del informe.',
            'Detectar conclusiones que afirmen como demostrada una relación que el propio informe presenta como hipótesis, posibilidad o dato pendiente.',
            'Detectar una conclusión incompatible con medidas, hechos, fechas o localizaciones descritos en el resto del informe.',
            'Usar "no se puede determinar" cuando una conclusión se refiere a información, documentos, ensayos, autorizaciones, mediciones o hechos que no aparecen expresamente en el informe.',
        ],
    }

    formato_salida = {
        'tipo': 'JSON',
        'claves_permitidas': [clave_evaluacion],
        'valores_permitidos': sorted(valores_permitidos),
        'ejemplo': {clave_evaluacion: 'correcto'},
        'restricciones': 'Devolver únicamente el JSON, sin explicaciones, evidencias ni otros campos.',
    }

    instrucciones_prompt_engineering = '''
Procede en este orden interno antes de responder:
1. Localiza las conclusiones del informe.
2. Compara cada conclusión con el resto del documento.
3. Marca "incorrecto" solo si el documento ofrece información incompatible con la conclusión.
4. Marca "no se puede determinar" si la conclusión introduce hechos, cifras, ensayos, autorizaciones o documentos externos que no constan en el informe.
5. Marca "correcto" si las conclusiones son coherentes y están respaldadas por el contenido disponible.
6. No confundas una ausencia general de información con una contradicción.
'''.strip()

    def construir_solicitud(self, informe_markdown: str) -> dict:
        if not isinstance(informe_markdown, str) or not informe_markdown.strip():
            raise ValueError('El informe pericial debe contener texto no vacío.')
        return {
            'criterio': self.criterio,
            'formato_salida': self.formato_salida,
            'informe_pericial': informe_markdown,
        }

    def mensajes(self, informe_markdown: str, prompt_engineering: bool = False) -> list[dict]:
        sistema = (
            'Actúa como evaluador del criterio indicado en la solicitud y respeta '
            'estrictamente su formato de salida.'
        )
        if prompt_engineering:
            sistema += f'\n\n{self.instrucciones_prompt_engineering}'
        return [
            {'role': 'system', 'content': sistema},
            {
                'role': 'user',
                'content': json.dumps(
                    self.construir_solicitud(informe_markdown),
                    ensure_ascii=False,
                ),
            },
        ]

    def parsear(self, texto: str) -> dict:
        limpio = texto.strip()
        if limpio.startswith('```'):
            lineas = limpio.splitlines()
            if len(lineas) < 3 or lineas[-1].strip() != '```':
                raise ValueError('El bloque de código JSON no está cerrado.')
            limpio = '\n'.join(lineas[1:-1]).strip()
        resultado = json.loads(limpio)
        if not isinstance(resultado, dict) or set(resultado) != {self.clave_evaluacion}:
            raise ValueError(f'La salida solo puede contener la clave "{self.clave_evaluacion}".')
        if resultado[self.clave_evaluacion] not in self.valores_permitidos:
            raise ValueError(f'Valor no permitido: {resultado[self.clave_evaluacion]!r}')
        return resultado
