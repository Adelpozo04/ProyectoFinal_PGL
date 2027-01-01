import unittest

from ajuste_fino_informes_periciales.utils.metricas_rendimiento import (
    MetricasRendimiento,
)


class MetricasRendimientoTest(unittest.TestCase):
    def test_resumir_tiempos_con_y_sin_percentiles(self):
        resumen = MetricasRendimiento.resumir_tiempos(
            [1.0, 2.0, 3.0, 4.0, 5.0],
            incluir_percentiles=True,
        )
        self.assertEqual(resumen['min'], 1.0)
        self.assertEqual(resumen['max'], 5.0)
        self.assertEqual(resumen['media'], 3.0)
        self.assertEqual(resumen['p50'], 3.0)
        self.assertEqual(resumen['p25'], 2.0)
        self.assertEqual(resumen['p75'], 4.0)
        for p in (1, 5, 25, 50, 75, 95, 99):
            self.assertIn(f'p{p}', resumen)

        sin_percentiles = MetricasRendimiento.resumir_tiempos(
            [2.0, 4.0],
            incluir_percentiles=False,
        )
        self.assertEqual(sin_percentiles, {'min': 2.0, 'max': 4.0, 'media': 3.0})

    def test_resumir_tiempos_vacio(self):
        vacio = MetricasRendimiento.resumir_tiempos([], incluir_percentiles=True)
        self.assertIsNone(vacio['min'])
        self.assertIsNone(vacio['p99'])

    def test_vram_en_cpu_devuelve_none_sin_fallar(self):
        metricas = MetricasRendimiento('cpu')
        self.assertFalse(metricas.cuda_activo)
        metricas.sincronizar()
        metricas.reiniciar_pico_vram()
        self.assertIsNone(metricas.obtener_pico_vram_mb())


if __name__ == '__main__':
    unittest.main()
