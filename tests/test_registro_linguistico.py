
"""Pruebas unitarias de la dimensión de registro lingüístico."""

import unittest
from copy import deepcopy

from ajuste_fino_informes_periciales.dimensiones import (
    REGISTRO_LINGUISTICO_VALUES,
    RegistroLinguisticoConfigValidator,
    RegistroLinguisticoSinteticGenerator,
)


def crear_configuracion():
    """Devuelve una configuración válida con variantes independientes."""

    return {
        'categoria_original': 'correcto',
        'variantes': [
            {
                'id': 'registro_coloquial_01',
                'categoria': 'incorrecto',
                'texto_original': 'Se procede con la inspección.',
                'texto_modificado': 'Se pasa a revisar la vivienda.',
            },
            {
                'id': 'registro_coloquial_02',
                'categoria': 'incorrecto',
                'texto_original': 'Se observan daños en la cubierta.',
                'texto_modificado': 'Se ven problemas en el tejado.',
            },
        ],
    }


def crear_informe():
    """Devuelve un informe de prueba con dos fragmentos."""

    return (
        'INFORME PERICIAL\n\n'
        'Se procede con la inspección.\n\n'
        'Se observan daños en la cubierta.\n\n'
        'CONCLUSIONES\n\n'
        'Se recomienda realizar las reparaciones necesarias.'
    )


class RegistroLinguisticoConfigValidatorTest(unittest.TestCase):
    """Pruebas del validador de configuraciones."""

    def setUp(self):
        self.validator = RegistroLinguisticoConfigValidator()
        self.config = crear_configuracion()

    def test_acepta_una_configuracion_valida(self):
        validada = self.validator.validar(self.config)

        self.assertEqual(validada, self.config)
        self.assertIsNot(validada, self.config)

    def test_define_las_categorias_permitidas(self):
        self.assertEqual(
            REGISTRO_LINGUISTICO_VALUES,
            ('correcto', 'incorrecto', 'no se puede determinar'),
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

    def test_rechaza_una_categoria_original_distinta_de_correcto(self):
        config = crear_configuracion()
        config['categoria_original'] = 'incorrecto'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_una_lista_de_variantes_vacia(self):
        config = crear_configuracion()
        config['variantes'] = []

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_identificadores_duplicados(self):
        config = crear_configuracion()
        config['variantes'][1]['id'] = config['variantes'][0]['id']

        with self.assertRaisesRegex(ValueError, 'duplicado'):
            self.validator.validar(config)

    def test_rechaza_una_categoria_de_variante_distinta_de_incorrecto(self):
        config = crear_configuracion()
        config['variantes'][0]['categoria'] = 'no se puede determinar'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_campos_desconocidos_en_una_variante(self):
        config = crear_configuracion()
        config['variantes'][0]['tipo_error'] = 'error_inventado'

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_campos_ausentes_en_una_variante(self):
        config = crear_configuracion()
        del config['variantes'][0]['texto_original']

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_un_identificador_vacio(self):
        config = crear_configuracion()
        config['variantes'][0]['id'] = ' '

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_un_texto_original_vacio(self):
        config = crear_configuracion()
        config['variantes'][0]['texto_original'] = ''

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_un_texto_modificado_vacio(self):
        config = crear_configuracion()
        config['variantes'][0]['texto_modificado'] = ''

        with self.assertRaises(ValueError):
            self.validator.validar(config)

    def test_rechaza_textos_original_y_modificado_iguales(self):
        config = crear_configuracion()
        config['variantes'][0]['texto_modificado'] = (
            config['variantes'][0]['texto_original']
        )

        with self.assertRaises(ValueError):
            self.validator.validar(config)


class RegistroLinguisticoSinteticGeneratorTest(unittest.TestCase):
    """Pruebas de generación de variantes de registro lingüístico."""

    def setUp(self):
        self.generator = RegistroLinguisticoSinteticGenerator()
        self.config = crear_configuracion()
        self.informe = crear_informe()

    def test_aplica_una_sustitucion(self):
        generado = self.generator._aplicar_variante(
            self.informe,
            self.config['variantes'][0],
        )

        self.assertIn('Se pasa a revisar la vivienda.', generado)
        self.assertNotIn('Se procede con la inspección.', generado)

    def test_conserva_el_contenido_exterior_a_la_sustitucion(self):
        generado = self.generator._aplicar_variante(
            self.informe,
            self.config['variantes'][0],
        )

        self.assertIn('INFORME PERICIAL', generado)
        self.assertIn('Se observan daños en la cubierta.', generado)
        self.assertIn('CONCLUSIONES', generado)
        self.assertIn(
            'Se recomienda realizar las reparaciones necesarias.',
            generado,
        )

    def test_generar_variantes_parte_del_mismo_original(self):
        resultados = self.generator.generar_variantes(
            self.informe,
            self.config,
        )

        self.assertEqual(len(resultados), 2)

        self.assertEqual(
            [resultado['id'] for resultado in resultados],
            ['registro_coloquial_01', 'registro_coloquial_02'],
        )

        self.assertEqual(
            [resultado['categoria'] for resultado in resultados],
            ['incorrecto', 'incorrecto'],
        )

        self.assertIn(
            'Se pasa a revisar la vivienda.',
            resultados[0]['contenido'],
        )
        self.assertNotIn(
            'Se ven problemas en el tejado.',
            resultados[0]['contenido'],
        )

        self.assertIn(
            'Se ven problemas en el tejado.',
            resultados[1]['contenido'],
        )
        self.assertNotIn(
            'Se pasa a revisar la vivienda.',
            resultados[1]['contenido'],
        )

        self.assertEqual(
            resultados[0]['contenido'].count(
                'Se observan daños en la cubierta.'
            ),
            1,
        )
        self.assertEqual(
            resultados[1]['contenido'].count(
                'Se procede con la inspección.'
            ),
            1,
        )

        self.assertIn(
            'Se procede con la inspección.',
            self.informe,
        )
        self.assertIn(
            'Se observan daños en la cubierta.',
            self.informe,
        )

    def test_generar_devuelve_el_original_si_la_categoria_es_correcto(self):
        generado = self.generator.generar(
            self.informe,
            self.config,
            'correcto',
        )

        self.assertEqual(generado, self.informe)

    def test_generar_aplica_una_unica_variante(self):
        config = {
            'categoria_original': 'correcto',
            'variantes': [self.config['variantes'][0]],
        }

        generado = self.generator.generar(
            self.informe,
            config,
            'incorrecto',
        )

        self.assertIn('Se pasa a revisar la vivienda.', generado)
        self.assertNotIn('Se procede con la inspección.', generado)

    def test_generar_rechaza_una_categoria_no_permitida(self):
        with self.assertRaises(ValueError):
            self.generator.generar(
                self.informe,
                self.config,
                'dudoso',
            )

    def test_generar_rechaza_una_categoria_sin_variantes(self):
        with self.assertRaisesRegex(ValueError, 'No hay ninguna variante'):
            self.generator.generar(
                self.informe,
                self.config,
                'no se puede determinar',
            )

    def test_generar_rechaza_varias_variantes_de_una_categoria(self):
        with self.assertRaisesRegex(ValueError, 'varias variantes'):
            self.generator.generar(
                self.informe,
                self.config,
                'incorrecto',
            )

    def test_rechaza_un_texto_original_que_no_existe(self):
        variante = deepcopy(self.config['variantes'][0])
        variante['texto_original'] = 'Texto inexistente.'

        with self.assertRaisesRegex(ValueError, 'No se encontró'):
            self.generator._aplicar_variante(self.informe, variante)

    def test_rechaza_un_texto_original_que_aparece_varias_veces(self):
        variante = deepcopy(self.config['variantes'][0])
        informe = self.informe + '\nSe procede con la inspección.'

        with self.assertRaisesRegex(ValueError, 'más de una vez'):
            self.generator._aplicar_variante(informe, variante)


if __name__ == '__main__':
    unittest.main()
