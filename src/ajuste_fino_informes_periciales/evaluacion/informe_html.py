"""Generación de un informe HTML autocontenido a partir de resultados de inferencia."""

import json
from collections.abc import Iterable
from datetime import datetime, timezone
from html import escape
from pathlib import Path

from ..config.settings import settings
from ..core import DimensionSpec
from .metricas import Metricas


class InformeHtml:
    """Persiste los resultados JSON y genera una vista comparativa multidimensional."""

    def __init__(
        self,
        modelos: list[dict],
        dimension_specs: Iterable[DimensionSpec],
        ruta_plantilla: Path | None = None,
        comparativo: bool | None = None,
    ) -> None:
        self.modelos = modelos
        self.metricas = Metricas(dimension_specs)
        self.dimension_specs = self.metricas.dimension_specs
        self.ruta_plantilla = ruta_plantilla or settings.report_template_file
        self.comparativo = True if comparativo is None else comparativo

    def guardar_resultados(
        self,
        ruta_resultados: Path,
        metadatos: dict | None = None,
    ) -> Path:
        """Guarda los resultados en formato JSON sin generar HTML."""

        ruta_resultados = ruta_resultados.expanduser().resolve()
        ruta_resultados.parent.mkdir(parents=True, exist_ok=True)
        documento = self._documento_resultados(metadatos=metadatos)
        ruta_resultados.write_text(
            json.dumps(documento, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        return ruta_resultados

    def generar_solo_html(self, ruta_informe: Path) -> Path:
        """Genera únicamente el informe HTML directamente desde los resultados."""

        ruta_informe = ruta_informe.expanduser().resolve()
        ruta_informe.parent.mkdir(parents=True, exist_ok=True)
        documento = self._documento_resultados()
        ruta_informe.write_text(self._renderizar(documento), encoding='utf-8')
        return ruta_informe

    def generar(
        self,
        ruta_informe: Path,
        ruta_resultados: Path | None = None,
    ) -> tuple[Path, Path]:
        """Guarda el JSON fuente y el informe HTML y devuelve ambas rutas."""

        ruta_informe = ruta_informe.expanduser().resolve()
        ruta_resultados = (
            ruta_resultados.expanduser().resolve()
            if ruta_resultados is not None
            else ruta_informe.with_name('resultados-inferencia.json')
        )
        ruta_informe.parent.mkdir(parents=True, exist_ok=True)
        ruta_resultados.parent.mkdir(parents=True, exist_ok=True)

        documento = self._documento_resultados()
        ruta_resultados.write_text(
            json.dumps(documento, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )
        fuente = json.loads(ruta_resultados.read_text(encoding='utf-8-sig'))
        ruta_informe.write_text(self._renderizar(fuente), encoding='utf-8')
        return ruta_resultados, ruta_informe

    def _documento_resultados(self, metadatos: dict | None = None) -> dict:
        documento = {
            'generado_en': datetime.now(timezone.utc).isoformat(),
        }
        if metadatos:
            documento.update(metadatos)
        documento.update({
            'dimensiones': [
                {
                    'id': spec.id,
                    'valores_permitidos': list(spec.valores_permitidos),
                }
                for spec in self.dimension_specs
            ],
            'modelos': self.modelos,
        })
        return documento

    def _resumen_modelo(self, modelo: dict) -> dict:
        resultados = modelo['resultados']
        total = len(resultados)
        resumen = {
            'nombre': modelo['nombre_completo'],
            'abreviatura': modelo['abreviatura'],
            'total': total,
            'json_validos': sum(
                self.metricas.salida_valida(fila) for fila in resultados
            ),
            'correctos': sum(
                self.metricas.acierta_todas(fila) for fila in resultados
            ),
            'dimensiones': {},
        }
        for spec in self.dimension_specs:
            evaluables = self.metricas.filas_evaluables(resultados, spec.id)
            aciertos = sum(
                self.metricas.acierta(fila, spec.id) for fila in evaluables
            )
            resumen['dimensiones'][spec.id] = {
                'aciertos': aciertos,
                'total': len(evaluables),
                'porcentaje': self._porcentaje(aciertos, len(evaluables)),
            }
        return resumen

    @staticmethod
    def _porcentaje(valor: int, total: int) -> float:
        return round(100 * valor / total, 1) if total else 0.0

    @staticmethod
    def _texto(valor: object) -> str:
        if valor is None:
            return ''
        if isinstance(valor, (dict, list)):
            return json.dumps(valor, ensure_ascii=False)
        return str(valor)

    def _renderizar_diagnostico(self, resultado: dict) -> str:
        filas = []
        errores = []
        for dimension_id in self.metricas.dimensiones_fila(resultado):
            esperado = self.metricas.valor_esperado(resultado, dimension_id)
            predicho = self.metricas.obtener_prediccion(resultado, dimension_id)
            acierto = self.metricas.acierta(resultado, dimension_id)
            if not acierto:
                errores.append(dimension_id)
            filas.append(
                '<tr>'
                f'<th>{escape(dimension_id)}</th>'
                f'<td>{escape(self._texto(esperado))}</td>'
                f'<td>{escape(self._texto(predicho))}</td>'
                f'<td class="{"diagnostic-ok" if acierto else "diagnostic-error"}">'
                f'{"Correcto" if acierto else "Error"}</td>'
                '</tr>'
            )
        return (
            '<div class="diagnostic">'
            '<strong>Diagnóstico por dimensión</strong>'
            '<p class="diagnostic-summary">'
            + (
                f'Dimensiones con error: {escape(", ".join(errores))}'
                if errores
                else 'Todas las dimensiones son correctas.'
            )
            + '</p>'
            '<table><thead><tr><th>Dimensión</th><th>Esperado</th>'
            '<th>Predicho</th><th>Resultado</th></tr></thead>'
            f'<tbody>{"".join(filas)}</tbody></table>'
            '</div>'
        )

    def _renderizar_filas(self, modelos: list[dict]) -> str:
        casos = []
        referencia = modelos[0]['resultados'] if modelos else []
        for indice, caso in enumerate(referencia):
            celdas_modelos = []
            for modelo in modelos:
                resultado = modelo['resultados'][indice]
                correcta = self.metricas.acierta_todas(resultado)
                valida = self.metricas.salida_valida(resultado)
                estado = 'correcta' if correcta else 'incorrecta'
                nombre = (
                    f'<strong>{escape(modelo["abreviatura"])}</strong>'
                    if self.comparativo
                    else '<strong>Resultado del modelo</strong>'
                )
                celdas_modelos.append(
                    '<div class="prediction '
                    f'{estado}">'
                    f'{nombre}'
                    f'<pre>{escape(self._texto(resultado.get("evaluacion")))}</pre>'
                    f'<small>Salida cruda: {escape(self._texto(resultado.get("texto")))}</small>'
                    f'<small>JSON válido: {"sí" if valida else "no"}</small>'
                    f'<small>Error: {escape(self._texto(resultado.get("error")))}</small>'
                    f'{self._renderizar_diagnostico(resultado)}'
                    '</div>'
                )
            salida_esperada = (
                '<div class="case-expected">'
                '<strong>Salida esperada</strong>'
                f'<pre>{escape(self._texto(caso.get("esperada")))}</pre>'
                '</div>'
                if self.comparativo
                else ''
            )
            casos.append(
                f'<article id="case-{indice}" class="case-card" hidden>'
                f'<h2 class="case-title">Caso {indice + 1}</h2>'
                f'<p class="meta">{escape(self._texto(caso.get("id")))}</p>'
                f'{salida_esperada}'
                '<div class="case-models">'
                f'{"".join(celdas_modelos)}'
                '</div>'
                '</article>'
            )
        return ''.join(casos)

    def _renderizar_menu(self, modelos: list[dict]) -> str:
        referencia = modelos[0]['resultados'] if modelos else []
        elementos = []
        for indice, caso in enumerate(referencia):
            estados = ' · '.join(
                f'{modelo["abreviatura"]}: '
                f'{"correcto" if self.metricas.acierta_todas(modelo["resultados"][indice]) else "revisar"}'
                for modelo in modelos
            )
            elementos.append(
                f'<button class="menu-item" data-target="case-{indice}">'
                f'Caso {indice + 1}'
                f'<small>{escape(self._texto(caso.get("id")))}</small>'
                f'<small>{escape(estados) if self.comparativo else self._estado_individual(modelos, indice)}</small>'
                '</button>'
            )
        return ''.join(elementos)

    def _estado_individual(self, modelos: list[dict], indice: int) -> str:
        resultado = modelos[0]['resultados'][indice]
        if self.metricas.acierta_todas(resultado):
            return 'Todas las dimensiones correctas'
        errores = sum(
            not self.metricas.acierta(resultado, dimension_id)
            for dimension_id in self.metricas.dimensiones_fila(resultado)
        )
        return f'{errores} dimensión{"es" if errores != 1 else ""} con error'

    def _renderizar_resumenes(self, modelos: list[dict]) -> str:
        tarjetas = []
        for modelo in modelos:
            resumen = self._resumen_modelo(modelo)
            porcentaje = self._porcentaje(resumen['correctos'], resumen['total'])
            dimensiones = ''.join(
                '<li>'
                f'<span>{escape(dimension_id)}</span>'
                + (
                    f'<strong>{datos["aciertos"]}/{datos["total"]} '
                    f'({datos["porcentaje"]:.1f}%)</strong>'
                    if datos['total']
                    else '<strong>sin casos</strong>'
                )
                +
                '</li>'
                for dimension_id, datos in resumen['dimensiones'].items()
            )
            tarjetas.append(
                '<article class="model-card">'
                f'<h3>{escape(resumen["nombre"])}</h3>'
                f'<div class="score">{porcentaje:.1f}%</div>'
                '<div class="metric">'
                f'Correctos: {resumen["correctos"]}/{resumen["total"]}'
                '</div>'
                '<div class="metric">'
                f'JSON válido: {resumen["json_validos"]}/{resumen["total"]}'
                '</div>'
                f'<ul class="dimensions">{dimensiones}</ul>'
                '</article>'
            )
        return ''.join(tarjetas)

    def _renderizar_matrices(self, modelos: list[dict]) -> str:
        secciones = []
        for spec in self.dimension_specs:
            etiquetas = self.metricas.etiquetas_matriz(spec.id)
            for modelo in modelos:
                if not self.metricas.filas_evaluables(modelo['resultados'], spec.id):
                    continue
                matriz = self.metricas.matriz_confusion(
                    modelo['resultados'], spec.id
                )
                encabezados = ''.join(
                    f'<th>{escape(etiqueta)}</th>' for etiqueta in etiquetas
                )
                cuerpo = ''.join(
                    '<tr>'
                    f'<th>{escape(etiqueta)}</th>'
                    + ''.join(f'<td>{valor}</td>' for valor in fila)
                    + '</tr>'
                    for etiqueta, fila in zip(etiquetas, matriz)
                )
                secciones.append(
                    '<article class="matrix-card">'
                    f'<h4>{escape(modelo["abreviatura"])} · {escape(spec.id)}</h4>'
                    '<table class="matrix" aria-label="Matriz de confusión">'
                    f'<thead><tr><th>Esperada \\ Predicha</th>{encabezados}</tr></thead>'
                    f'<tbody>{cuerpo}</tbody>'
                    '</table>'
                    '</article>'
                )
        return ''.join(secciones)

    def _renderizar(self, documento: dict) -> str:
        modelos = documento['modelos']
        dimensiones = documento['dimensiones']
        chips = ''.join(
            '<span class="chip">'
            f'<strong>{escape(dimension["id"])}</strong>: '
            f'{escape(", ".join(dimension["valores_permitidos"]))}'
            '</span>'
            for dimension in dimensiones
        )
        valores = {
            '{{GENERADO_EN}}': escape(documento['generado_en']),
            '{{DIMENSIONES}}': chips,
            '{{RESUMENES}}': self._renderizar_resumenes(modelos),
            '{{MATRICES}}': self._renderizar_matrices(modelos),
            '{{MENU_CASOS}}': self._renderizar_menu(modelos),
            '{{CASOS}}': self._renderizar_filas(modelos),
        }
        ruta_plantilla = self.ruta_plantilla.expanduser().resolve()
        if not ruta_plantilla.is_file():
            raise FileNotFoundError(
                f'No existe la plantilla del informe HTML: {ruta_plantilla}'
            )
        plantilla = ruta_plantilla.read_text(encoding='utf-8-sig')
        marcadores_ausentes = [
            marcador for marcador in valores if marcador not in plantilla
        ]
        if marcadores_ausentes:
            raise ValueError(
                'La plantilla del informe HTML no contiene los marcadores requeridos: '
                f'{", ".join(marcadores_ausentes)}'
            )
        for marcador, valor in valores.items():
            plantilla = plantilla.replace(marcador, valor)
        return plantilla
