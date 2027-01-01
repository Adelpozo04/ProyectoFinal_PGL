import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ajuste_fino_informes_periciales import run_experiments


class RunExperimentsTest(unittest.TestCase):
    def test_recoge_directorios_recursivos_y_elimina_duplicados(self):
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            sub = raiz / 'sub' / 'anidado'
            sub.mkdir(parents=True)
            cfg_a = raiz / 'a.json'
            cfg_b = sub / 'b.json'
            ignorado = raiz / 'notas.txt'
            cfg_a.write_text('{}', encoding='utf-8')
            cfg_b.write_text('{}', encoding='utf-8')
            ignorado.write_text('hola', encoding='utf-8')

            # cfg_a aparece tanto en el directorio como en la lista explícita
            encontradas = run_experiments.recoger_experimentos(
                directorios=[raiz],
                rutas=[cfg_a, cfg_b],
            )

            self.assertEqual(
                encontradas,
                sorted([cfg_a.resolve(), cfg_b.resolve()]),
            )

    def test_main_sin_argumentos_usa_listas_predefinidas_sin_duplicar(self):
        with tempfile.TemporaryDirectory() as temporal:
            raiz = Path(temporal)
            cfg_1 = raiz / 'exp1.json'
            cfg_2 = raiz / 'exp2.json'
            cfg_1.write_text('{}', encoding='utf-8')
            cfg_2.write_text('{}', encoding='utf-8')

            with (
                mock.patch.object(
                    run_experiments,
                    'DIRECTORIOS_EXPERIMENTOS',
                    [raiz],
                ),
                mock.patch.object(
                    run_experiments,
                    'RUTAS_EXPERIMENTOS',
                    [cfg_1],
                ),
                mock.patch.object(
                    run_experiments.subprocess,
                    'run',
                    return_value=mock.Mock(returncode=0),
                ) as run_mock,
            ):
                codigo = run_experiments.main([])

            self.assertEqual(codigo, 0)
            self.assertEqual(run_mock.call_count, 2)
            rutas_llamadas = [
                Path(call.args[0][-1]) for call in run_mock.call_args_list
            ]
            self.assertEqual(
                rutas_llamadas,
                sorted([cfg_1.resolve(), cfg_2.resolve()]),
            )


if __name__ == '__main__':
    unittest.main()
