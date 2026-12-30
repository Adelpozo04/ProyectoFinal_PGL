import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ajuste_fino_informes_periciales.config.combinations_config import (
    CombinationsConfig,
)
from ajuste_fino_informes_periciales.core import (
    ConfigValidator,
    DimensionHandler,
    DimensionSpec,
    SinteticGenerator,
)
from ajuste_fino_informes_periciales.datos import (
    ConflictosConfiguracionError,
    GeneradorManager,
)

VARIANTES = [
    {'id': f'v{numero}', 'categoria': 'incorrecto'} for numero in range(4)
]


class GeneradorSimple(SinteticGenerator):
    def generar(self, contenido, configuracion, categoria):
        return contenido


class GeneradorConVariantes(GeneradorSimple):
    def generar_variantes(self, contenido, configuracion):
        return [
            {**variante, 'contenido': contenido}
            for variante in configuracion['variantes']
        ]


def _handler(dimension_id, generador=None):
    return DimensionHandler(
        spec=DimensionSpec(dimension_id, ('correcto', 'incorrecto')),
        config_validator=ConfigValidator(
            ('categoria_original',),
            ('categoria_original', 'variantes'),
        ),
        variant_generator=generador or GeneradorSimple(),
    )


class CombinacionesTest(unittest.TestCase):
    def _generar(self, politica, informes=4, train=None):
        """Genera ``informes`` originales; solo el primero tiene variantes en 'd'."""

        train = informes if train is None else train
        manager = GeneradorManager(
            [
                _handler('a'),
                _handler('b'),
                _handler('c'),
                _handler('d', GeneradorConVariantes()),
            ],
            politica,
        )
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            for numero in range(informes):
                dimensiones = {
                    nombre: {'categoria_original': 'correcto'} for nombre in 'abc'
                }
                if numero == 0:
                    dimensiones['d'] = {
                        'categoria_original': 'correcto',
                        'variantes': VARIANTES,
                    }
                (raiz / f'{numero}.md').write_text('Informe.', encoding='utf-8')
                (raiz / f'{numero}.json').write_text(
                    json.dumps({
                        'archivo_original': f'{numero}.md',
                        'dimensiones': dimensiones,
                    }),
                    encoding='utf-8',
                )
            return manager.generar_variaciones_sinteticas(
                raiz, raiz, raiz / 'dataset', train, informes - train, 0
            )

    @staticmethod
    def _alteradas(registro):
        return {
            dimension_id
            for dimension_id, categoria in registro['evaluacion_dimensiones'].items()
            if categoria != 'correcto'
        }

    def test_none_altera_como_maximo_una_dimension(self):
        registros = self._generar(CombinationsConfig(mixing='none'))['entrenamiento']

        self.assertLessEqual(max(len(self._alteradas(r)) for r in registros), 1)
        self.assertEqual(
            set().union(*map(self._alteradas, registros)), {'a', 'b', 'c', 'd'}
        )

    def test_groups_solo_mezcla_dentro_de_un_grupo(self):
        politica = CombinationsConfig(
            mixing='groups', groups=[['a', 'b'], ['b', 'c']]
        )

        registros = self._generar(politica)['entrenamiento']

        mezclas = {
            tuple(sorted(self._alteradas(registro)))
            for registro in registros
            if len(self._alteradas(registro)) > 1
        }
        self.assertEqual(mezclas, {('a', 'b'), ('b', 'c')})
        self.assertIn({'d'}, [self._alteradas(registro) for registro in registros])

    def test_limite_por_split_garantiza_cada_cambio_y_equilibra(self):
        politica = CombinationsConfig(
            max_train=20, max_validation=6, min_per_change=2
        )

        manifiestos = self._generar(politica, informes=6, train=4)

        registros = manifiestos['entrenamiento']
        self.assertEqual(len(registros), 20)
        self.assertEqual(len(manifiestos['validacion']), 6)
        variantes = Counter(
            registro['identificadores_variantes']['d']
            for registro in registros
            if 'identificadores_variantes' in registro
        )
        self.assertEqual(set(variantes), {'v0', 'v1', 'v2', 'v3'})
        self.assertGreaterEqual(min(variantes.values()), 2)
        for dimension_id in 'abc':
            categorias = Counter(
                registro['evaluacion_dimensiones'][dimension_id]
                for registro in registros
            )
            self.assertLessEqual(
                abs(categorias['correcto'] - categorias['incorrecto']), 2
            )
        self.assertEqual(
            {Path(registro['path']).name[0] for registro in registros},
            {'0', '1', '2', '3'},
        )

    def test_seleccion_es_reproducible_y_depende_de_la_semilla(self):
        def generar(semilla):
            return self._generar(CombinationsConfig(max_train=12, seed=semilla))

        self.assertEqual(generar(1), generar(1))
        self.assertNotEqual(generar(1), generar(2))

    def test_minimo_mayor_que_lo_disponible_usa_todo_lo_disponible(self):
        politica = CombinationsConfig(
            mixing='none', max_train=18, min_per_change=3
        )

        registros = self._generar(politica)['entrenamiento']

        variantes = Counter(
            registro['identificadores_variantes']['d']
            for registro in registros
            if 'identificadores_variantes' in registro
        )
        self.assertEqual(variantes, {'v0': 1, 'v1': 1, 'v2': 1, 'v3': 1})

    def test_rechaza_limite_incompatible_con_el_minimo(self):
        with self.assertRaisesRegex(ValueError, "'entrenamiento'.*no permite"):
            self._generar(CombinationsConfig(max_train=3))

    def test_sin_dimensiones_descarta_grupos_que_quedan_vacios(self):
        politica = CombinationsConfig(
            mixing='groups', groups=[['a', 'b', 'c'], ['c', 'd']], max_train=9
        )

        reducida = politica.sin_dimensiones({'c'})
        self.assertEqual(reducida.groups, (('a', 'b'),))
        self.assertEqual(reducida.max_train, 9)
        self.assertEqual(politica.sin_dimensiones({'b', 'c'}).mixing, 'none')

    def test_rechaza_grupos_invalidos(self):
        with self.assertRaisesRegex(ValueError, 'no registradas'):
            GeneradorManager(
                [_handler('a')],
                CombinationsConfig(mixing='groups', groups=[['a', 'tono']]),
            )
        for datos in (
            {'mixing': 'groups'},
            {'groups': [['a', 'b']]},
            {'mixing': 'groups', 'groups': [['a', 'a']]},
        ):
            with self.subTest(datos=datos), self.assertRaises(ValueError):
                CombinationsConfig(**datos)


class GeneradorReemplazo(SinteticGenerator):
    """Sustituye ``de`` por ``a``; sin ``de`` sobrescribe todo el informe."""

    def generar(self, contenido, configuracion, categoria):
        if categoria == configuracion['categoria_original']:
            return contenido
        if configuracion['de'] is None:
            return configuracion['a']
        if configuracion['de'] not in contenido:
            raise ValueError('texto no encontrado')
        return contenido.replace(configuracion['de'], configuracion['a'])


class MezclasPorInformeTest(unittest.TestCase):
    GRUPO_AB = {'mixing': 'groups', 'groups': [['a', 'b']]}

    def setUp(self):
        temporal = tempfile.TemporaryDirectory()
        self.addCleanup(temporal.cleanup)
        self.raiz = Path(temporal.name)

    def _informe(self, nombre, de_b, combinations=None):
        datos = {
            'archivo_original': f'{nombre}.md',
            'dimensiones': {
                'a': {'categoria_original': 'correcto', 'de': 'uno', 'a': '1'},
                'b': {'categoria_original': 'correcto', 'de': de_b, 'a': '2'},
                'c': {'categoria_original': 'correcto', 'de': 'tres', 'a': '3'},
            },
        }
        if combinations is not None:
            datos['combinations'] = combinations
        (self.raiz / f'{nombre}.md').write_text('uno dos tres', encoding='utf-8')
        (self.raiz / f'{nombre}.json').write_text(json.dumps(datos), encoding='utf-8')

    def _generar(self, **politica):
        manager = GeneradorManager(
            [
                DimensionHandler(
                    spec=DimensionSpec(dimension_id, ('correcto', 'incorrecto')),
                    config_validator=ConfigValidator(('categoria_original', 'de', 'a')),
                    variant_generator=GeneradorReemplazo(),
                )
                for dimension_id in 'abc'
            ],
            CombinationsConfig(**politica),
        )
        return manager.generar_variaciones_sinteticas(
            self.raiz, self.raiz, self.raiz / 'dataset', 1.0, 0.0, 0.0
        )['entrenamiento']

    @staticmethod
    def _mezclas(registros, informe):
        alteradas = [
            CombinacionesTest._alteradas(registro)
            for registro in registros
            if Path(registro['path']).name.startswith(f'{informe}__')
        ]
        return {tuple(sorted(mezcla)) for mezcla in alteradas if len(mezcla) > 1}

    def test_el_bloque_restringe_solo_su_informe(self):
        self._informe(
            'conflicto', 'uno', {'mixing': 'groups', 'groups': [['a', 'c'], ['b', 'c']]}
        )
        self._informe('libre', 'dos')

        registros = self._generar()

        self.assertEqual(
            self._mezclas(registros, 'conflicto'), {('a', 'c'), ('b', 'c')}
        )
        self.assertIn(('a', 'b', 'c'), self._mezclas(registros, 'libre'))

    def test_el_bloque_no_amplia_la_politica_global(self):
        self._informe('informe', 'dos', self.GRUPO_AB)

        registros = self._generar(mixing='groups', groups=[['b', 'c']])

        self.assertEqual(self._mezclas(registros, 'informe'), set())

    def test_conflicto_no_declarado_lanza_excepcion_sin_escribir(self):
        self._informe('conflicto', 'uno')
        self._informe('libre', 'dos')

        with self.assertRaises(ConflictosConfiguracionError) as contexto:
            self._generar(max_train=2)

        self.assertEqual(len(contexto.exception.problemas), 1)
        self.assertRegex(
            contexto.exception.problemas[0],
            "conflicto.json: 'a' y 'b' no se pueden cambiar juntas",
        )
        self.assertFalse((self.raiz / 'dataset').exists())

    def test_cambio_sobrescrito_por_otro_es_un_conflicto(self):
        self._informe('informe', None, self.GRUPO_AB)

        with self.assertRaisesRegex(ValueError, "el cambio de 'a' se pierde"):
            self._generar()

    def test_reune_los_problemas_de_todos_los_informes(self):
        self._informe('primero', 'ausente')
        self._informe('segundo', 'ausente')

        with self.assertRaises(ConflictosConfiguracionError) as contexto:
            self._generar()

        self.assertEqual(len(contexto.exception.problemas), 2)
        self.assertIn("un cambio de 'b'", contexto.exception.problemas[0])

    def test_rechaza_bloques_invalidos(self):
        for bloque, mensaje in (
            ({'mixing': 'groups', 'groups': [['a', 'tono']]}, 'no configura'),
            ({'max_train': 5}, 'max_train'),
        ):
            with self.subTest(bloque=bloque):
                self._informe('informe', 'dos', bloque)
                with self.assertRaisesRegex(ValueError, mensaje):
                    self._generar()


if __name__ == '__main__':
    unittest.main()
