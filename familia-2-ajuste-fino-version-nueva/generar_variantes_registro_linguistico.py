
import json
from pathlib import Path


# ============================================================
# 1. RUTAS Y CONFIGURACIÓN
# ============================================================

# Directorio principal: familia-2-ajuste-fino-version-nueva
RAIZ = Path(__file__).resolve().parent

RUTA_CONFIGURACION = (
    RAIZ
    / "configuraciones_registro_linguistico"
    / "Ejemplo-Informe-Dictamen-2.json"
)

CARPETA_SALIDA = RAIZ / "datos" / "sinteticos_registro_linguistico"

NOMBRE_MANIFIESTO = "manifiesto_registro_linguistico.json"


# ============================================================
# 2. CARGA DE CONFIGURACIÓN
# ============================================================

def cargar_configuracion():
    """Carga y valida el archivo JSON de configuración."""

    if not RUTA_CONFIGURACION.exists():
        raise FileNotFoundError(
            f"No se encuentra el archivo de configuración:\n"
            f"{RUTA_CONFIGURACION}"
        )

    with open(RUTA_CONFIGURACION, "r", encoding="utf-8-sig") as archivo:
        configuracion = json.load(archivo)

    campos_obligatorios = [
        "archivo_original",
        "ruta_original",
        "categoria",
        "descripcion",
        "fragmentos",
    ]

    for campo in campos_obligatorios:
        if campo not in configuracion:
            raise ValueError(
                f"Falta el campo obligatorio '{campo}' en la configuración."
            )

    if not isinstance(configuracion["fragmentos"], list):
        raise ValueError("'fragmentos' debe ser una lista.")

    if not configuracion["fragmentos"]:
        raise ValueError("No se ha definido ningún fragmento.")

    return configuracion


# ============================================================
# 3. CARGA DEL INFORME ORIGINAL
# ============================================================

def cargar_informe(ruta_relativa):
    """Lee el informe Markdown original."""

    ruta = RAIZ / ruta_relativa

    if not ruta.exists():
        raise FileNotFoundError(
            f"No se encuentra el informe original:\n{ruta}"
        )

    with open(ruta, "r", encoding="utf-8-sig") as archivo:
        contenido = archivo.read()

    return contenido, ruta


# ============================================================
# 4. VALIDACIÓN DE LOS FRAGMENTOS
# ============================================================

def validar_fragmentos(contenido, fragmentos):
    """
    Comprueba que cada fragmento original aparece exactamente
    una vez en el documento y que no existen fragmentos solapados.
    """

    ids = set()
    posiciones = []

    for fragmento in fragmentos:

        campos = ["id", "original", "modificado"]

        for campo in campos:
            if campo not in fragmento:
                raise ValueError(
                    f"Falta el campo '{campo}' en un fragmento."
                )

        identificador = fragmento["id"]
        original = fragmento["original"]
        modificado = fragmento["modificado"]

        if identificador in ids:
            raise ValueError(
                f"El identificador '{identificador}' está repetido."
            )

        ids.add(identificador)

        if not isinstance(original, str) or not original:
            raise ValueError(
                f"El texto original de '{identificador}' está vacío "
                "o no es válido."
            )

        if not isinstance(modificado, str) or not modificado:
            raise ValueError(
                f"El texto modificado de '{identificador}' está vacío "
                "o no es válido."
            )

        if original == modificado:
            raise ValueError(
                f"El fragmento '{identificador}' no introduce ningún cambio."
            )

        apariciones = contenido.count(original)

        if apariciones != 1:
            raise ValueError(
                f"El fragmento '{identificador}' aparece {apariciones} veces "
                "en el documento. Se esperaba exactamente una."
            )

        inicio = contenido.find(original)
        fin = inicio + len(original)

        posiciones.append((inicio, fin, identificador))

    # Comprobamos que los fragmentos no se solapan.
    posiciones.sort()

    for i in range(1, len(posiciones)):
        fin_anterior = posiciones[i - 1][1]
        inicio_actual = posiciones[i][0]

        if inicio_actual < fin_anterior:
            raise ValueError(
                "Se han encontrado fragmentos que se solapan: "
                f"'{posiciones[i - 1][2]}' y '{posiciones[i][2]}'."
            )

    print(f"Validación correcta: {len(fragmentos)} fragmentos encontrados.")

    
# ============================================================
# 5. GENERACIÓN DE UNA VARIANTE
# ============================================================

def generar_variante(contenido_original, fragmentos_seleccionados):
    """
    Sustituye únicamente los fragmentos seleccionados.
    El resto del documento permanece intacto.
    """

    contenido_modificado = contenido_original

    for fragmento in fragmentos_seleccionados:

        texto_original = fragmento["original"]
        texto_modificado = fragmento["modificado"]

        # Se sustituye una única aparición.
        contenido_modificado = contenido_modificado.replace(
            texto_original,
            texto_modificado,
            1
        )

    return contenido_modificado


# ============================================================
# 6. DEFINICIÓN DE LAS VARIANTES
# ============================================================

def preparar_variantes(contenido_original, fragmentos, configuracion):
    """Prepara el documento original y todas sus variantes."""

    variantes = []

    nombre_base = Path(configuracion["archivo_original"]).stem

    # Variante 1: documento original, sin modificaciones.
    variantes.append({
        "nombre": f"{nombre_base}__registro_correcto.md",
        "categoria": "correcto",
        "fragmentos_modificados": [],
        "contenido": contenido_original,
    })

    # Variantes 2-9: un único fragmento modificado.
    for fragmento in fragmentos:

        contenido = generar_variante(
            contenido_original,
            [fragmento]
        )

        variantes.append({
            "nombre": (
                f"{nombre_base}__registro_coloquial_"
                f"{fragmento['id']}.md"
            ),
            "categoria": "registro_linguistico_coloquial",
            "fragmentos_modificados": [fragmento["id"]],
            "contenido": contenido,
        })

    # Variante 10: todos los fragmentos modificados.
    contenido_completo = generar_variante(
        contenido_original,
        fragmentos
    )

    variantes.append({
        "nombre": f"{nombre_base}__registro_coloquial_completo.md",
        "categoria": "registro_linguistico_coloquial",
        "fragmentos_modificados": [
            fragmento["id"] for fragmento in fragmentos
        ],
        "contenido": contenido_completo,
    })

    return variantes


# ============================================================
# 7. COMPROBACIÓN Y GUARDADO DE RESULTADOS
# ============================================================

def guardar_resultados(variantes, configuracion, ruta_original):
    """Guarda los documentos y el manifiesto de generación."""

    CARPETA_SALIDA.mkdir(parents=True, exist_ok=True)

    ruta_manifiesto = CARPETA_SALIDA / NOMBRE_MANIFIESTO

    # No sobrescribimos archivos de ejecuciones anteriores.
    rutas_destino = [
        CARPETA_SALIDA / variante["nombre"]
        for variante in variantes
    ]
    rutas_destino.append(ruta_manifiesto)

    existentes = [ruta for ruta in rutas_destino if ruta.exists()]

    if existentes:
        listado = "\n".join(str(ruta) for ruta in existentes)

        raise FileExistsError(
            "Ya existen algunos archivos de salida. "
            "No se ha sobrescrito ninguno:\n"
            f"{listado}"
        )

    documentos_manifest = []

    for variante, ruta_destino in zip(variantes, rutas_destino):

        if ruta_destino == ruta_manifiesto:
            continue

        with open(ruta_destino, "w", encoding="utf-8") as archivo:
            archivo.write(variante["contenido"])

        documentos_manifest.append({
            "archivo": variante["nombre"],
            "categoria": variante["categoria"],
            "fragmentos_modificados": variante["fragmentos_modificados"],
        })

        print(f"Generado: {variante['nombre']}")

    manifiesto = {
        "fuente": str(ruta_original.relative_to(RAIZ)),
        "categoria": configuracion["categoria"],
        "descripcion": configuracion["descripcion"],
        "documentos_generados": documentos_manifest,
    }

    with open(ruta_manifiesto, "w", encoding="utf-8") as archivo:
        json.dump(
            manifiesto,
            archivo,
            ensure_ascii=False,
            indent=4
        )

    print(f"\nManifiesto generado: {NOMBRE_MANIFIESTO}")


# ============================================================
# 8. FUNCIÓN PRINCIPAL
# ============================================================

def main():

    print("GENERADOR DE VARIANTES DE REGISTRO LINGÜÍSTICO")
    print("=" * 55)

    # Cargar configuración.
    configuracion = cargar_configuracion()

    # Cargar informe original.
    contenido_original, ruta_original = cargar_informe(
        configuracion["ruta_original"]
    )

    fragmentos = configuracion["fragmentos"]

    # Validar fragmentos antes de generar nada.
    validar_fragmentos(contenido_original, fragmentos)

    # Preparar las diez variantes.
    variantes = preparar_variantes(
        contenido_original,
        fragmentos,
        configuracion
    )

    # Guardar documentos y manifiesto.
    guardar_resultados(
        variantes,
        configuracion,
        ruta_original
    )

    print("\n" + "=" * 55)
    print(f"Proceso finalizado. Documentos generados: {len(variantes)}")


if __name__ == "__main__":
    main()
