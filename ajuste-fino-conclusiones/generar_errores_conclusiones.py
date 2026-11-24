import json
import os
from pathlib import Path


NOMBRE_INFORME_HUMEDADES = 'NT_Informe pericial sobre humedades.md'
NOMBRES_TEST = {NOMBRE_INFORME_HUMEDADES}

CONCLUSIONES_INDETERMINADAS = {
    '01-17-Rector-Ubach-web-NUM.4.md': '''## Conclusiones

- El informe externo de ultrasonidos emitido por el laboratorio acreditado cifra la pérdida de capacidad portante en un 18 %.
- La aseguradora de la comunidad ha confirmado por escrito que el siniestro está cubierto y autoriza el presupuesto de reparación.
- La prueba de estanqueidad realizada posteriormente durante una semana certifica que la filtración superior está completamente eliminada.

''',
    'Informe-pericial-mayo-2022.md': '''## CONCLUSIONES

- La auditoría hidráulica externa de 2023 acredita un caudal continuo de 30,1 litros por segundo en todos los puntos de la urbanización.
- El Ayuntamiento dispone ya de una consignación presupuestaria de 450.000 euros para ejecutar las obras descritas.
- El acta notarial de adhesión firmada por la totalidad de los propietarios confirma que no existe oposición vecinal a las actuaciones.

''',
    'INFORME-PERICIAL-TEATRO-PRINCIPAL.md': '''### 8.1. Conclusiones

- La campaña de monitorización remitida por una ingeniería externa durante doce meses fija el desplazamiento anual del Sector 4 en 0,4 mm y descarta su actividad.
- Un ensayo de ultrasonidos no incluido en el informe determina que la sección residual del perfil oxidado conserva el 92 % de su capacidad.
- La Generalitat ha emitido una autorización patrimonial expresa para ejecutar las intervenciones de las fases 1 a 5 según la secuencia propuesta.

''',
    'MODELO-INFORME-PERICIAL-DEF.md': '''## 7. RESUMEN Y CONCLUSIÓN

- La aseguradora de la promoción ha reconocido íntegramente una indemnización de 286.052,81 euros por los daños descritos.
- Una segunda medición independiente confirma que ninguna plaza de garaje vulnera el ancho mínimo normativo.
- El informe de una sociedad de tasación atribuye exclusivamente a los promotores la reducción de valor indicada en el presupuesto.

''',
    NOMBRE_INFORME_HUMEDADES: '''## 8. CONCLUSIONES

- La empresa reparadora midió una humedad residual inferior al 8 % en todos los paramentos cuarenta y ocho horas después de la segunda visita.
- El laboratorio de materiales confirmó que las placas de yeso laminado no absorbieron agua y pueden mantenerse sin sustitución.
- La aseguradora de la vivienda superior ha reconocido formalmente la fuga y el pago íntegro de los 1.694,11 euros del presupuesto.

''',
}

ERRORES_CONCLUSIONES = {
    '01-17-Rector-Ubach-web-NUM.4.md': {
        'inicio': 'Esta es la opinión del técnico que suscribe',
        'fin': 'Fdo.: Pablo Sen Rolduá',
        'conclusion': '''## Conclusiones

- La corrosión observada es superficial y no ha provocado pérdida de sección en ninguna viga.
- La afectación no está relacionada con humedad ni con filtraciones de la planta superior.
- No es necesaria ninguna reparación estructural ni comprobación de las instalaciones de agua.

''',
    },
    'Informe-pericial-mayo-2022.md': {
        'inicio': '## CONCLUSIONES',
        'fin': '## PRESUPUESTO Y MEDICIONES',
        'conclusion': '''## CONCLUSIONES

- La urbanización no requiere ninguna obra previa y puede recepcionarse en su estado actual.
- La red existente no garantiza el consumo humano y debe sustituirse íntegramente antes de cualquier otra actuación.
- La red separativa de riego es una obligación previa e imprescindible para recibir los sectores W3, W4, W5 y W10.

''',
    },
    'INFORME-PERICIAL-TEATRO-PRINCIPAL.md': {
        'inicio': '### 8.1. Conclusiones',
        'fin': '### 8.2. Programación de las actuaciones',
        'conclusion': '''### 8.1. Conclusiones

- El Teatro Principal no presenta riesgo inmediato para las personas ni necesita medidas de protección urgentes.
- El movimiento del Sector 4 está completamente determinado y puede ejecutarse la demolición estructural sin ensayos ni monitorización adicionales.
- La oxidación de perfiles y la retirada del fibrocemento no requieren comprobaciones técnicas ni autorizaciones específicas.
- Las lesiones de cubierta y evacuación de aguas no tienen relación con los daños observados en el interior.

''',
    },
    'MODELO-INFORME-PERICIAL-DEF.md': {
        'inicio': '## 7. RESUMEN Y CONCLUSIÓN',
        'fin': 'El Perito abajo firmante viene a manifestar',
        'conclusion': '''## 7. RESUMEN Y CONCLUSIÓN

- Las plazas, viales, fachadas, humedades e instalaciones cumplen la normativa y no presentan deficiencias funcionales.
- Las mediciones no muestran pendientes, estrechamientos ni iluminancias incompatibles con la normativa aplicable.
- No son necesarias reparaciones, indemnizaciones ni actuaciones sobre los elementos estudiados.

''',
    },
    NOMBRE_INFORME_HUMEDADES: {
        'inicio': '## 8. CONCLUSIONES',
        'fin': None,
        'conclusion': '''## 8. CONCLUSIONES

- Las filtraciones no han provocado daños en paredes, falso techo ni pavimento, por lo que no procede sustitución de ningún elemento.
- El parquet y las placas de yeso laminado conservan plenamente sus condiciones de servicio pese a su exposición prolongada al agua.
- La reparación puede ejecutarse antes de localizar y eliminar la causa de las filtraciones sin riesgo de repetición.

''',
    },
}


def _reemplazar_conclusiones(nombre: str, contenido: str, conclusion: str) -> str:
    if nombre not in ERRORES_CONCLUSIONES:
        raise KeyError(f'No existe una variante definida para {nombre!r}.')

    regla = ERRORES_CONCLUSIONES[nombre]
    inicio = contenido.find(regla['inicio'])
    if inicio < 0:
        raise ValueError(f'{nombre}: no se encontró el inicio {regla["inicio"]!r}.')

    if regla['fin'] is None:
        fin = len(contenido)
    else:
        fin = contenido.find(regla['fin'], inicio)
        if fin < 0:
            raise ValueError(f'{nombre}: no se encontró el final {regla["fin"]!r}.')

    variante = contenido[:inicio] + conclusion + contenido[fin:]
    if variante == contenido:
        raise ValueError(f'{nombre}: la variante no modifica las conclusiones.')
    return variante


def introducir_error_en_conclusiones(nombre: str, contenido: str) -> str:
    return _reemplazar_conclusiones(
        nombre,
        contenido,
        ERRORES_CONCLUSIONES[nombre]['conclusion'],
    )


def introducir_indeterminacion_en_conclusiones(nombre: str, contenido: str) -> str:
    return _reemplazar_conclusiones(
        nombre,
        contenido,
        CONCLUSIONES_INDETERMINADAS[nombre],
    )


def generar_variantes(
    ruta_correctos: Path,
    ruta_incorrectos: Path,
    ruta_indeterminados: Path,
    etiqueta_incorrecta: dict[str, str] | None = None,
    etiqueta_indeterminada: dict[str, str] | None = None,
) -> list[dict]:
    ruta_correctos = ruta_correctos.resolve()
    ruta_incorrectos = ruta_incorrectos.resolve()
    ruta_indeterminados = ruta_indeterminados.resolve()
    etiqueta_incorrecta = etiqueta_incorrecta or {'evaluacion_conclusiones': 'incorrecto'}
    etiqueta_indeterminada = etiqueta_indeterminada or {
        'evaluacion_conclusiones': 'no se puede determinar'
    }

    if not ruta_correctos.is_dir():
        raise FileNotFoundError(f'No existe la carpeta de informes correctos: {ruta_correctos}')

    informes = sorted(ruta_correctos.glob('*.md'))
    nombres = {informe.name for informe in informes}
    if nombres != set(ERRORES_CONCLUSIONES) or nombres != set(CONCLUSIONES_INDETERMINADAS):
        raise ValueError(
            'Las reglas incorrectas e indeterminadas deben cubrir exactamente '
            'los informes de la carpeta correctos.'
        )

    for carpeta in (ruta_incorrectos, ruta_indeterminados):
        carpeta.mkdir(parents=True, exist_ok=True)
        for ruta_json_obsoleto in carpeta.glob('*.json'):
            ruta_json_obsoleto.unlink()

    configuraciones = (
        (
            'incorrecto',
            ruta_incorrectos,
            '__conclusiones_incorrectas.md',
            introducir_error_en_conclusiones,
            etiqueta_incorrecta,
        ),
        (
            'indeterminado',
            ruta_indeterminados,
            '__conclusiones_indeterminadas.md',
            introducir_indeterminacion_en_conclusiones,
            etiqueta_indeterminada,
        ),
    )

    variantes = []
    for informe in informes:
        contenido = informe.read_text(encoding='utf-8-sig').strip()
        for tipo, carpeta, sufijo, transformar, etiqueta in configuraciones:
            contenido_variante = transformar(informe.name, contenido)
            nombre = f'{informe.stem}{sufijo}'
            ruta_md = carpeta / nombre
            ruta_md.write_text(contenido_variante + '\n', encoding='utf-8')
            variantes.append({
                'informe': nombre,
                'fuente': informe.name,
                'tipo': f'sintetico_{tipo}',
                'ruta': ruta_md,
                'markdown': contenido_variante,
                'salida': etiqueta.copy(),
            })

    return variantes


def _entrada_manifest(ruta: Path, raiz_manifest: Path, evaluacion: str) -> dict:
    return {
        'path': Path(os.path.relpath(ruta, raiz_manifest)).as_posix(),
        'evaluacion_conclusiones': evaluacion,
    }


def escribir_datasets(
    ruta_correctos: Path,
    ruta_dataset: Path,
    variantes: list[dict],
) -> dict[str, list[dict]]:
    ruta_correctos = ruta_correctos.resolve()
    ruta_dataset = ruta_dataset.resolve()
    ruta_dataset.mkdir(parents=True, exist_ok=True)

    variantes_por_fuente: dict[str, list[dict]] = {}
    for variante in variantes:
        variantes_por_fuente.setdefault(variante['fuente'], []).append(variante)

    datasets = {'entrenamiento': [], 'test': []}
    for informe in sorted(ruta_correctos.glob('*.md')):
        variantes_fuente = variantes_por_fuente[informe.name]
        destino = 'test' if informe.name in NOMBRES_TEST else 'entrenamiento'
        datasets[destino].append(
            _entrada_manifest(informe, ruta_dataset, 'correcto')
        )
        for variante in variantes_fuente:
            datasets[destino].append(
                _entrada_manifest(
                    variante['ruta'],
                    ruta_dataset,
                    variante['salida']['evaluacion_conclusiones'],
                )
            )

    for nombre, registros in datasets.items():
        ruta_json = ruta_dataset / f'{nombre}.json'
        ruta_json.write_text(
            json.dumps(registros, ensure_ascii=False, indent=2) + '\n',
            encoding='utf-8',
        )

    return datasets


def main() -> None:
    base = Path(__file__).resolve().parent
    ruta_dataset = base / 'datos' / 'entrenamiento_conclusiones'
    ruta_correctos = ruta_dataset / 'correctos'
    ruta_incorrectos = ruta_dataset / 'incorrectos'
    ruta_indeterminados = ruta_dataset / 'indeterminados'
    variantes = generar_variantes(
        ruta_correctos,
        ruta_incorrectos,
        ruta_indeterminados,
    )
    datasets = escribir_datasets(ruta_correctos, ruta_dataset, variantes)
    print(f'Generadas {len(variantes)} variantes: incorrectas e indeterminadas.')
    print(
        'Datasets:',
        {nombre: len(registros) for nombre, registros in datasets.items()},
    )
    for variante in variantes:
        print('-', variante['informe'], '->', variante['salida'])


if __name__ == '__main__':
    main()
