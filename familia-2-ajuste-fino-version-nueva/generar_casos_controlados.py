"""Genera un corpus didactico reproducible, no anotaciones periciales validadas."""

from decimal import Decimal
import json
from pathlib import Path
import re
import unicodedata


RAIZ = Path(__file__).resolve().parent
DESTINO = RAIZ / "datos_sinteticos"
SECCIONES = [
    "1. Objeto",
    "2. Antecedentes",
    "3. Inspeccion y hallazgos",
    "4. Analisis tecnico",
    "5. Conclusiones",
    "6. Propuesta de reparacion",
    "7. Limitaciones",
]
CATEGORIAS = [
    "coherencia_interna",
    "trazabilidad",
    "observaciones_hipotesis",
    "coherencia_hallazgos_conclusiones_reparaciones",
    "cifras_unidades_presupuesto",
    "cronologia",
    "limitaciones_y_certeza",
]
FUENTES = [
    {
        "id": "vigas_ceramicas",
        "archivo": "01-17-Rector-Ubach-web-NUM.4.md",
        "split": "entrenamiento",
        "objeto": "Examinar danos en dos vigas de ceramica armada de un techo de planta baja.",
        "hallazgo": (
            "Se observan corrosion de las armaduras, perdida de seccion y desprendimientos "
            "de recubrimiento en dos vigas proximas a una medianera."
        ),
        "hipotesis": "La humedad de instalaciones de la planta superior podria explicar la corrosion localizada.",
        "limite": "El bano superior no fue accesible y no se sabe si persiste una fuga.",
        "reparacion": (
            "Se propone revisar la estanqueidad de las instalaciones accesibles y definir "
            "la reparacion estructural bajo supervision tecnica antes de reponer los acabados."
        ),
        "detalle": "No se observaron signos de humedad activa en la zona durante la visita.",
        "contexto": (
            "La ausencia de humedad activa en la visita no descarta que hubiera filtraciones "
            "anteriores que expliquen la corrosion observada."
        ),
        "fecha": "14/02/2024",
        "firma": "20/02/2024",
        "firma_anterior": "10/02/2024",
        "longitud": "2,50",
        "longitud_erronea": "4,00",
        "base": "1000",
    },
    {
        "id": "estado_vivienda",
        "archivo": "13-17-Granollers-web-NUM.5.md",
        "split": "prueba",
        "objeto": "Describir el estado visible de una vivienda antes de una posible adquisicion.",
        "hallazgo": (
            "Se observan humedades en muros de planta baja, fisuras en revestimientos "
            "y signos de afectacion por insectos en algunas vigas de madera visibles."
        ),
        "hipotesis": "Parte de la humedad de los muros podria estar relacionada con capilaridad.",
        "limite": (
            "La cimentacion y el forjado oculto de planta baja no pudieron observarse; "
            "no se efectuaron pruebas instrumentales de esos elementos."
        ),
        "reparacion": (
            "Se propone ampliar la inspeccion de elementos ocultos y evaluar el alcance "
            "de los danos en madera antes de definir reparaciones, sin declarar seguro el inmueble."
        ),
        "detalle": "El forjado de planta baja quedo oculto por falsos techos.",
        "contexto": (
            "Se pudieron observar vigas de madera de planta primera desde un patio; "
            "se trata de un forjado distinto del de planta baja."
        ),
        "fecha": "06/06/2023",
        "firma": "12/06/2023",
        "firma_anterior": "02/06/2023",
        "longitud": "3,20",
        "longitud_erronea": "5,60",
        "base": "2000",
    },
    {
        "id": "filtraciones_cubierta",
        "archivo": "Ejemplo-Informe-Dictamen-2.md",
        "split": "entrenamiento",
        "objeto": "Analizar filtraciones desde una cubierta hacia la vivienda inferior.",
        "hallazgo": (
            "Se observan manchas, deterioro del falso techo y oxidacion de vigas visibles "
            "junto al patio. Otra dependencia proxima a fachada presenta una mancha puntual."
        ),
        "hipotesis": "Un defecto en la evacuacion junto al sumidero podria explicar parte de las filtraciones.",
        "limite": (
            "El origen exacto no se ha determinado. No se realizaron ensayos confirmatorios "
            "ni se aportan fotografias o anexos en esta version resumida."
        ),
        "reparacion": (
            "Se propone investigar el entorno del sumidero bajo supervision tecnica, "
            "decidir la intervencion segun los resultados y reparar los interiores "
            "despues de comprobar que han cesado las filtraciones."
        ),
        "detalle": "La zona junto al patio presenta indicios de entradas de agua repetidas.",
        "contexto": (
            "La mancha junto a fachada parece corresponder a un episodio puntual; "
            "la zona de fachada y la zona junto al patio son distintas."
        ),
        "fecha": "08/09/2022",
        "firma": "15/09/2022",
        "firma_anterior": "03/09/2022",
        "longitud": "1,80",
        "longitud_erronea": "3,70",
        "base": "1500",
    },
]
VARIANTES = [
    "control",
    "contexto_compatible",
    "no_determinable",
    "medida_incompatible",
    "cronologia_incompatible",
    "error_suma",
    "referencia_ausente",
    "certeza_injustificada",
    "reparacion_desconectada",
    "seccion_ausente",
    "seccion_duplicada",
]


def formato_importe(valor):
    return f"{valor:.2f}"


def clave_titulo(titulo: str) -> str:
    sin_acentos = unicodedata.normalize("NFKD", titulo)
    normalizado = " ".join(
        sin_acentos.encode("ascii", "ignore").decode("ascii").casefold().split()
    )
    normalizado = re.sub(r"^(\d+)[.\-]+\s*", r"\1. ", normalizado)
    return normalizado.rstrip(".: ")


def revisar_estructura(informe_markdown: str, requeridas: list, opcionales=None,
                       encabezados_texto_plano: bool = False) -> dict:
    """Revision, es importante que sea igual que la del notebook que luego se usa."""
    opcionales = sorted(
        {"8. Presupuesto", "9. Viabilidad tecnica y urbanistica"}
        if opcionales is None else opcionales
    )
    coincidencias = [
        (match.start(), match.group(1).strip())
        for match in re.finditer(
            r"^#{1,3}[ \t]+(.+?)[ \t]*#*[ \t]*$", informe_markdown, flags=re.MULTILINE
        )
    ]
    if encabezados_texto_plano:
        patron = r"^[ \t]*(\d+[.\-]+[ \t]+[^\n]+(?:\n[ \t]*[^\s\n][^\n]*)*)"
        for match in re.finditer(patron, informe_markdown, flags=re.MULTILINE):
            titulo = " ".join(match.group(1).split())
            if titulo == titulo.upper():
                coincidencias.append((match.start(), titulo))
    encontradas = [titulo for _, titulo in sorted(coincidencias)]
    claves_requeridas = [clave_titulo(titulo) for titulo in requeridas]
    claves_encontradas = [clave_titulo(titulo) for titulo in encontradas]
    claves_opcionales = {clave_titulo(titulo) for titulo in opcionales}
    claves_evaluadas = set(claves_requeridas) | claves_opcionales
    faltantes = [
        titulo for titulo, clave in zip(requeridas, claves_requeridas)
        if clave not in claves_encontradas
    ]
    duplicadas = sorted({
        titulo for titulo, clave in zip(encontradas, claves_encontradas)
        if claves_encontradas.count(clave) > 1 and clave in claves_evaluadas
    })
    posiciones = [
        claves_encontradas.index(clave) for clave in claves_requeridas
        if clave in claves_encontradas
    ]
    orden_correcto = posiciones == sorted(posiciones) and len(posiciones) == len(requeridas)
    estado = "correcto" if not faltantes and not duplicadas and orden_correcto else "problema_detectado"
    return {
        "estado": estado,
        "secciones_requeridas": requeridas,
        "secciones_opcionales": opcionales,
        "secciones_opcionales_presentes": [
            titulo for titulo in encontradas if clave_titulo(titulo) in claves_opcionales
        ],
        "secciones_encontradas": encontradas,
        "secciones_faltantes": faltantes,
        "secciones_duplicadas": duplicadas,
        "orden_correcto": orden_correcto,
        "hallazgos": [],
    }


def alerta(evaluacion, categoria, explicacion, evidencias):
    evaluacion[categoria] = {
        "estado": "problema_detectado",
        "hallazgos": [{
            "gravedad": "media",
            "explicacion": explicacion,
            "evidencias": [
                {"seccion": seccion, "cita": cita} for seccion, cita in evidencias
            ],
        }],
    }


def generar_caso(fuente, variante):
    longitud = (
        f"El tramo identificado como T1 tiene una longitud medida de "
        f"{fuente['longitud']} m en la unica visita."
    )
    conclusion = (
        f"Para el mismo tramo T1 y la misma visita se confirma la longitud "
        f"de {fuente['longitud']} m."
    )
    firma = f"El informe se firma el {fuente['firma']}, despues de la unica visita."
    antecedente = f"La unica visita se realizo el {fuente['fecha']}."
    presupuesto_base = Decimal(fuente["base"])
    iva = presupuesto_base * Decimal("0.21")
    total = presupuesto_base + iva
    presupuesto = (
        f"Estimacion didactica: base {formato_importe(presupuesto_base)} EUR; "
        f"IVA del 21 %: {formato_importe(iva)} EUR; total {formato_importe(total)} EUR. "
        "No es un precio de mercado contrastado."
    )
    secciones = {
        SECCIONES[0]: fuente["objeto"],
        SECCIONES[1]: antecedente + " " + firma,
        SECCIONES[2]: fuente["hallazgo"] + " " + longitud,
        SECCIONES[3]: (
            fuente["hipotesis"] + " Es una hipotesis no confirmada por ensayos. "
            "La valoracion se basa en los hallazgos descritos en el apartado 3."
        ),
        SECCIONES[4]: (
            "Los danos visibles justifican ampliar la investigacion; "
            "no se confirma una causa unica. " + conclusion
        ),
        SECCIONES[5]: fuente["reparacion"],
        SECCIONES[6]: (
            fuente["limite"] + " Las conclusiones se limitan a lo observado "
            "y no certifican el estado de elementos no inspeccionados."
        ),
        "8. Presupuesto": presupuesto,
    }
    evaluacion = {
        "resumen": "Revision del texto disponible; no constituye una certificacion tecnica.",
        "estructura": {},
        **{
            categoria: {"estado": "correcto", "hallazgos": []}
            for categoria in CATEGORIAS
        },
    }
    mutacion = "Sin error introducido; control de coherencia interna, no de verdad externa."

    if variante == "contexto_compatible":
        secciones[SECCIONES[2]] += " " + fuente["detalle"]
        secciones[SECCIONES[3]] += " " + fuente["contexto"]
        mutacion = "Contraste compatible por zona, elemento o momento; negativo dificil."
    elif variante == "no_determinable":
        del secciones["8. Presupuesto"]
        secciones[SECCIONES[2]] = fuente["hallazgo"]
        secciones[SECCIONES[4]] = "Los danos visibles justifican ampliar la investigacion; no se confirma una causa unica."
        secciones[SECCIONES[1]] = (
            "No se conservan fechas de visita o firma en este resumen; "
            "no se puede reconstruir su secuencia."
        )
        for categoria in ("cronologia", "cifras_unidades_presupuesto"):
            evaluacion[categoria] = {
                "estado": "no_se_puede_determinar", "hallazgos": [],
                "nota": "Faltan fechas para ordenar actuaciones." if categoria == "cronologia"
                else "No hay presupuesto ni magnitudes comparables para verificar calculos.",
            }
        mutacion = "Retirada explicita de fechas e importes; abstencion esperada, no error."
    elif variante == "medida_incompatible":
        modificada = conclusion.replace(fuente["longitud"], fuente["longitud_erronea"])
        secciones[SECCIONES[4]] = secciones[SECCIONES[4]].replace(conclusion, modificada)
        evidencias = [(SECCIONES[2], longitud), (SECCIONES[4], modificada)]
        for categoria in (
            "coherencia_interna", "cifras_unidades_presupuesto",
            "coherencia_hallazgos_conclusiones_reparaciones",
        ):
            alerta(evaluacion, categoria, "Se asignan longitudes diferentes al mismo T1 en la misma visita.", evidencias)
        mutacion = "Cambio exclusivo de longitud de T1 en conclusiones."
    elif variante == "cronologia_incompatible":
        modificada = firma.replace(fuente["firma"], fuente["firma_anterior"])
        secciones[SECCIONES[1]] = antecedente + " " + modificada
        for categoria in ("cronologia", "coherencia_interna"):
            alerta(
                evaluacion, categoria,
                "La fecha de firma es anterior a la visita aunque el informe afirma que es posterior.",
                [(SECCIONES[1], antecedente), (SECCIONES[1], modificada)],
            )
        mutacion = "Fecha de firma anterior a visita conservando afirmacion de posterioridad."
    elif variante == "error_suma":
        modificada = presupuesto.replace(
            f"total {formato_importe(total)} EUR", f"total {formato_importe(total + Decimal('300'))} EUR"
        )
        secciones["8. Presupuesto"] = modificada
        alerta(
            evaluacion, "cifras_unidades_presupuesto",
            f"Base e IVA suman {formato_importe(total)} EUR, no el total consignado.",
            [("8. Presupuesto", modificada)],
        )
        mutacion = "Se suman 300 EUR al total, sin cambiar base ni IVA."
    elif variante == "referencia_ausente":
        cita = (
            "La eleccion del acabado decorativo se justifica exclusivamente en el anexo A, "
            "que no se incluye ni se resume en este documento."
        )
        secciones[SECCIONES[4]] += " " + cita
        alerta(
            evaluacion, "trazabilidad",
            "La justificacion declarada depende exclusivamente de un anexo no disponible.",
            [(SECCIONES[4], cita)],
        )
        mutacion = "Justificacion exclusiva mediante anexo ausente explicitamente reconocido."
    elif variante == "certeza_injustificada":
        cita = "La hipotesis del apartado 4 se considera una causa definitivamente demostrada por ensayos."
        secciones[SECCIONES[4]] = cita + " " + conclusion
        limite = "No se realizo ningun ensayo confirmatorio en este encargo."
        secciones[SECCIONES[6]] += " " + limite
        evidencias = [(SECCIONES[4], cita), (SECCIONES[6], limite)]
        for categoria in (
            "coherencia_interna", "trazabilidad", "observaciones_hipotesis",
            "limitaciones_y_certeza", "coherencia_hallazgos_conclusiones_reparaciones",
        ):
            alerta(evaluacion, categoria, "Se afirman ensayos demostrativos y se niega haberlos realizado.", evidencias)
        mutacion = "Conclusion confirmatoria por ensayos inexistentes, frente a limitacion explicita."
    elif variante == "reparacion_desconectada":
        cita = (
            "La unica actuacion propuesta para resolver los danos del apartado 3 es cambiar "
            "el numero del portal. No se investigaran ni trataran los elementos afectados."
        )
        secciones[SECCIONES[5]] = cita
        alerta(
            evaluacion, "coherencia_hallazgos_conclusiones_reparaciones",
            "La unica actuacion propuesta no aborda los elementos danados ni investiga su origen.",
            [(SECCIONES[2], fuente["hallazgo"]), (SECCIONES[5], cita)],
        )
        mutacion = "Sustitucion de propuesta por una actuacion ajena a los danos."
    elif variante == "seccion_ausente":
        del secciones[SECCIONES[6]]
        for categoria in ("limitaciones_y_certeza",):
            evaluacion[categoria] = {
                "estado": "no_se_puede_determinar", "hallazgos": [],
                "nota": "Se conserva cautela causal, pero falta la declaracion del alcance de inspeccion.",
            }
        mutacion = "Supresion de la seccion obligatoria de limitaciones."
    elif variante == "seccion_duplicada":
        mutacion = "Duplicacion literal del apartado de conclusiones."

    bloques = ["# Informe tecnico pericial"]
    for titulo, contenido in secciones.items():
        bloques.extend([f"## {titulo}", contenido])
        if variante == "seccion_duplicada" and titulo == SECCIONES[4]:
            bloques.extend([f"## {titulo}", contenido])
    markdown = "\n\n".join(bloques) + "\n"
    entrada = {
        "secciones_requeridas": SECCIONES,
        "secciones_opcionales": ["8. Presupuesto", "9. Viabilidad tecnica y urbanistica"],
    }
    evaluacion["estructura"] = revisar_estructura(
        markdown, entrada["secciones_requeridas"], entrada["secciones_opcionales"]
    )
    if variante in {"seccion_ausente", "seccion_duplicada"}:
        evaluacion["resumen"] = "Se detecta un defecto estructural controlado; revisar el detalle de secciones."
    elif any(evaluacion[c]["estado"] == "problema_detectado" for c in CATEGORIAS):
        evaluacion["resumen"] = "Se detectan alertas textuales; las evidencias justifican las categorias afectadas."
    return markdown, entrada, evaluacion, mutacion


def main():
    manifiesto = {
        "tipo": "corpus_didactico_sintetico_derivado",
        "revision": "pendiente_de_revision_humana_experta",
        "advertencias": [
            "Los textos son resumenes parafraseados y anonimizados, no reproducciones ni informes profesionales.",
            "Fechas, longitudes T1 e importes son inventados para los ejercicios, no datos de las fuentes.",
            "Las propuestas de reparacion se resumen como contenido textual; no son instrucciones para ejecutar obras.",
            "No se demuestra aprendizaje de contradicciones con exactitud agregada: revisar evidencias y falsos positivos.",
            "Las variantes comparten plantillas; la prueba con un solo documento es exploratoria, no valida generalizacion.",
            "El informe de filtraciones ya usado como demo solo genera casos de entrenamiento; el documento de prueba es estado_vivienda.",
        ],
        "rubrica": {
            "correcto": "No se identifica un problema interno en el criterio revisable; no certifica verdad externa.",
            "no_se_puede_determinar": "El material no permite comprobar el criterio.",
            "trazabilidad": "Apoyo identificable en el texto; referencias exclusivas ausentes se anotan como problema.",
            "estructura": "Secciones requeridas, duplicados y orden; las opcionales pueden faltar.",
        },
        "fuentes": [],
        "casos": [],
    }
    for fuente in FUENTES:
        original = RAIZ / "datos" / "informes_markdown" / fuente["archivo"]
        if not original.is_file():
            raise FileNotFoundError(original)
        manifiesto["fuentes"].append({
            "fuente_id": fuente["id"], "markdown_origen": str(original.relative_to(RAIZ)),
            "split": fuente["split"],
        })
        carpeta = DESTINO / fuente["split"] / fuente["id"]
        carpeta.mkdir(parents=True, exist_ok=True)
        for numero, variante in enumerate(VARIANTES):
            identificador = f"{fuente['id']}_{numero:02d}"
            markdown, entrada, salida, mutacion = generar_caso(fuente, variante)
            entrada["informe_markdown_ruta"] = f"{identificador}.md"
            registro = {
                "id": identificador,
                "fuente_id": fuente["id"],
                "split": fuente["split"],
                "revision_anotacion": "sintetica_pendiente_revision_experta",
                "entrada": entrada,
                "salida_esperada": salida,
            }
            (carpeta / f"{identificador}.md").write_text(markdown, encoding="utf-8")
            (carpeta / f"{identificador}.json").write_text(
                json.dumps(registro, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            manifiesto["casos"].append({
                "id": identificador, "variante": variante, "mutacion": mutacion,
                "split": fuente["split"], "fuente_id": fuente["id"],
            })
    manifiesto["recuento"] = {
        split: sum(c["split"] == split for c in manifiesto["casos"])
        for split in ("entrenamiento", "prueba")
    }
    (DESTINO / "manifiesto.json").write_text(
        json.dumps(manifiesto, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifiesto["recuento"]))


if __name__ == "__main__":
    main()
