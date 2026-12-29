
"""Pruebas unitarias de la dimensión de antecedentes."""

import unittest
from copy import deepcopy

from ajuste_fino_informes_periciales.dimensiones import (
    ANTECEDENTES_VALUES,
    AntecedentesConfigValidator,
    AntecedentesSinteticGenerator,
)


def crear_configuracion():
    """Devuelve una configuración válida con variantes independientes."""

    return {
        'categoria_original': 'correcto',
        'variantes': [
            {
                'id': 'atribucion_01',
                'categoria': 'incorrecto',
                'tipo_error': 'atribucion_incorrecta',
                'ubicacion': {
                    'apartado': '2. ANTECEDENTES',
                    'texto_anterior': '2. ANTECEDENTES\n\n',
                    'texto_posterior': '\n\n3. ACTUACIONES',
                },
                'texto_original': (
                    'La propiedad solicita una valoración '
                    'de las filtraciones.'
                ),
                'texto_modificado': (
                    'El perito comprobó las filtraciones.'
                ),
                'justificacion': (
                    'Se transforma una manifestación de la propiedad '
                    'en una comprobación directa del perito.'
                ),
            },
            {
                'id': 'omision_01',
                'categoria': 'incorrecto',
                'tipo_error': 'omision_relevante',
                'ubicacion': {
                    'apartado': '2. ANTECEDENTES',
                    'texto_anterior': '2. ANTECEDENTES\n\n',
                    'texto_posterior': '\n\n3. ACTUACIONES',
                },
                'texto_original': (
                    'La propiedad solicita una valoración '
                    'de las filtraciones.'
                ),
                'texto_modificado': '',
                'justificacion': (
                    'Se elimina información relevante sobre el motivo '
                    'del encargo.'
                ),
            },
            {
                'id': 'insuficiencia_01',
                'categoria': 'no se puede determinar',
                'tipo_error': 'informacion_insuficiente',
                'ubicacion': {
                    'apartado': '2. ANTECEDENTES',
                    'texto_anterior': '2. ANTECEDENTES\n\n',
                    'texto_posterior': '\n\n3. ACTUACIONES',
                },
                'texto_original': (
                    'La propiedad solicita una valoración '
                    'de las filtraciones.'
                ),
                'texto_modificado': (
                    'La propiedad solicita una valoración '
                    'de las filtraciones.'
                ),
                'justificacion': (
                    'No se dispone de documentación suficiente '
                    'para verificar el origen de las filtraciones.'
                ),
            },
        ],
    }


def crear_informe():
    """Devuelve un informe de prueba con una sección de antecedentes."""

    return (
        'INFORME PERICIAL\n\n'
        '1. OBJETO DEL INFORME\n\n'
        'Evaluar los daños observados.\n\n'
        '2. ANTECEDENTES\n\n'
        'La propiedad solicita una valoración de las filtraciones.\n\n'
        '3. ACTUACIONES\n\n'
        'Posteriormente se realizó una visita.'
    )


class AntecedentesConfigValidatorTest(unittest.TestCase):
    """Pruebas del validador de configuraciones."""

    def setUp(self):
        self.validator = AntecedentesConfigValidator()
        self.config = crear_configuracion()

    def test_acepta_una_configuracion_valida(self):
        validada = self.validator.validar(self.config)

        self.assertEqual(validada, self.config)
        self.assertIsNot(validada, self.config)

    def test_acepta_todas_las_categorias_permitidas(self):
        self.assertEqual(
            ANTECEDENTES_VALUES,
            ('correcto', 'incorrecto', 'no se puede determinar'),
        )

        for categoria in ANTECEDENTES_VALUES:
            config = crear_configuracion()
            config['categoria_original'] = categoria

            self.assertEqual(
                self.validator.validar(config)['categoria_original'],
                categoria,
            )

    def test_rechaza_una_configuracion_que_no_es_un_diccionario(self):
        with self.assertRaises(ValueError):
            self.validator.validar([])

    def test_rechaza_campos_requeridos_ausentes(self):
        config = crear_configuracion()
        del config['variantes']

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_campos_desconocidos(self):
        config = crear_configuracion()
        config['campo_extra'] = 'no permitido'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_una_categoria_original_no_permitida(self):
        config = crear_configuracion()
        config['categoria_original'] = 'dudoso'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_una_lista_de_variantes_vacia(self):
        config = crear_configuracion()
        config['variantes'] = []

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_identificadores_duplicados(self):
        config = crear_configuracion()
        config['variantes'][1]['id'] = (
            config['variantes'][0]['id']
        )

        with self.assertRaisesRegex(ValueError, 'duplicado'):
            self.validator.validar(config)

    def test_rechaza_tipo_de_error_no_permitido(self):
        config = crear_configuracion()
        config['variantes'][0]['tipo_error'] = 'error_inventado'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_informacion_insuficiente_con_categoria_incorrecto(self):
        config = crear_configuracion()
        config['variantes'][2]['categoria'] = 'incorrecto'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_otro_tipo_de_error_con_categoria_indeterminada(self):
        config = crear_configuracion()
        config['variantes'][0]['categoria'] = (
            'no se puede determinar'
        )

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_una_ubicacion_sin_anclas(self):
        config = crear_configuracion()
        config['variantes'][0]['ubicacion'] = {
            'apartado': '2. ANTECEDENTES',
            'texto_anterior': '',
            'texto_posterior': '',
        }

        with self.assertRaisesRegex(ValueError, 'al menos una'):
            self.validator.validar(config)

    def test_rechaza_una_ubicacion_con_campos_desconocidos(self):
        config = crear_configuracion()
        config['variantes'][0]['ubicacion']['pagina'] = 2

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_un_texto_modificado_que_no_sea_cadena(self):
        config = crear_configuracion()
        config['variantes'][0]['texto_modificado'] = None

        with self.assertRaises(ValueError):
            self.validator.validar(config)


class AntecedentesSinteticGeneratorTest(unittest.TestCase):
    """Pruebas de aplicación de modificaciones localizadas."""

    def setUp(self):
        self.generator = AntecedentesSinteticGenerator()
        self.config = crear_configuracion()
        self.informe = crear_informe()

    def test_aplica_una_sustitucion_localizada(self):
        variante = self.config['variantes'][0]

        generado = self.generator._aplicar_variante(
            self.informe,
            variante,
        )

        self.assertIn(
            'El perito comprobó las filtraciones.',
            generado,
        )
        self.assertNotIn(
            variante['texto_original'],
            generado,
        )

    def test_conserva_el_contenido_exterior_a_la_region(self):
        generado = self.generator._aplicar_variante(
            self.informe,
            self.config['variantes'][0],
        )

        self.assertIn('INFORME PERICIAL', generado)
        self.assertIn('1. OBJETO DEL INFORME', generado)
        self.assertIn('3. ACTUACIONES', generado)
        self.assertIn('Posteriormente se realizó una visita.', generado)

    def test_aplica_una_omision(self):
        generado = self.generator._aplicar_variante(
            self.informe,
            self.config['variantes'][1],
        )

        self.assertNotIn(
            'La propiedad solicita una valoración de las filtraciones.',
            generado,
        )
        self.assertIn('2. ANTECEDENTES', generado)
        self.assertIn('3. ACTUACIONES', generado)

    def test_generar_variantes_parte_del_mismo_original(self):
        original = self.informe

        resultados = self.generator.generar_variantes(
            original,
            self.config,
        )

        self.assertEqual(len(resultados), 3)

        self.assertEqual(
            [resultado['id'] for resultado in resultados],
            ['atribucion_01', 'omision_01', 'insuficiencia_01'],
        )

        self.assertEqual(
            [resultado['categoria'] for resultado in resultados],
            ['incorrecto', 'incorrecto', 'no se puede determinar'],
        )

        # La primera variante no debe acumular la modificación
        # de ninguna otra variante.
        self.assertIn(
            'El perito comprobó las filtraciones.',
            resultados[0]['contenido'],
        )

        self.assertNotIn(
            'El perito comprobó las filtraciones.',
            resultados[1]['contenido'],
        )

        self.assertIn(
            'La propiedad solicita una valoración de las filtraciones.',
            resultados[2]['contenido'],
        )

        self.assertEqual(original, self.informe)

    def test_generar_devuelve_el_original_si_la_categoria_es_la_original(self):
        generado = self.generator.generar(
            self.informe,
            self.config,
            'correcto',
        )

        self.assertEqual(generado, self.informe)

    def test_generar_aplica_una_unica_variante_de_la_categoria(self):
        config = {
            'categoria_original': 'correcto',
            'variantes': [self.config['variantes'][0]],
        }

        generado = self.generator.generar(
            self.informe,
            config,
            'incorrecto',
        )

        self.assertIn(
            'El perito comprobó las filtraciones.',
            generado,
        )

    def test_generar_rechaza_una_categoria_no_permitida(self):
        with self.assertRaises(ValueError):
            self.generator.generar(
                self.informe,
                self.config,
                'dudoso',
            )

    def test_generar_rechaza_una_categoria_sin_variantes(self):
        config = {
            'categoria_original': 'correcto',
            'variantes': [self.config['variantes'][0]],
        }

        with self.assertRaisesRegex(ValueError, 'No hay ninguna variante'):
            self.generator.generar(
                self.informe,
                config,
                'no se puede determinar',
            )

    def test_generar_rechaza_varias_variantes_de_una_categoria(self):
        with self.assertRaisesRegex(ValueError, 'varias variantes'):
            self.generator.generar(
                self.informe,
                self.config,
                'incorrecto',
            )

    def test_rechaza_un_ancla_que_no_existe(self):
        variante = deepcopy(self.config['variantes'][0])
        variante['ubicacion']['texto_anterior'] = 'ANCLA INEXISTENTE'

        with self.assertRaisesRegex(ValueError, 'No se encontró'):
            self.generator._aplicar_variante(self.informe, variante)

    def test_rechaza_un_ancla_que_aparece_varias_veces(self):
        variante = deepcopy(self.config['variantes'][0])
        variante['ubicacion']['texto_anterior'] = 'INFORME'

        informe = self.informe + '\nINFORME'

        with self.assertRaisesRegex(ValueError, 'más de una vez'):
            self.generator._aplicar_variante(informe, variante)

    def test_rechaza_anclas_en_orden_incorrecto(self):
        variante = deepcopy(self.config['variantes'][0])
        variante['ubicacion'] = {
            'apartado': '2. ANTECEDENTES',
            'texto_anterior': '3. ACTUACIONES',
            'texto_posterior': '2. ANTECEDENTES',
        }

        with self.assertRaisesRegex(ValueError, 'orden esperado'):
            self.generator._aplicar_variante(self.informe, variante)

    def test_rechaza_un_texto_original_que_no_esta_en_la_region(self):
        variante = deepcopy(self.config['variantes'][0])
        variante['texto_original'] = 'Texto que no existe.'

        with self.assertRaisesRegex(ValueError, 'No se encontró texto_original'):
            self.generator._aplicar_variante(self.informe, variante)

    def test_rechaza_un_texto_original_repetido_en_la_region(self):
        variante = deepcopy(self.config['variantes'][0])

        informe = self.informe.replace(
            '3. ACTUACIONES',
            (
                'La propiedad solicita una valoración de las filtraciones.\n\n'
                '3. ACTUACIONES'
            ),
        )

        with self.assertRaisesRegex(ValueError, 'más de una vez'):
            self.generator._aplicar_variante(informe, variante)


if __name__ == '__main__':
    unittest.main()
