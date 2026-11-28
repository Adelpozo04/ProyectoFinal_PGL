
#!/usr/bin/env python3
"""
Reformatea documentos Markdown:
- Los apartados X. se convierten en encabezados de nivel 1 (#).
- Los subapartados X.X. se convierten en encabezados de nivel 2 (##).
- El texto normal se concatena en párrafos.
- Un párrafo termina cuando una línea acaba en punto.
- No modifica el contenido textual, solo los saltos de línea y espacios
  usados para unir líneas.

Si se ejecuta sin argumentos:
- Procesa todos los archivos .md del directorio actual.
- Guarda los resultados en una subcarpeta llamada "formated".
"""

import argparse
from pathlib import Path
import re


def reformatear(texto: str) -> str:
    lineas = texto.splitlines()
    resultado = []
    fragmentos_parrafo = []

    def cerrar_parrafo():
        """Añade al resultado el párrafo acumulado, si existe."""
        if fragmentos_parrafo:
            parrafo = " ".join(
                fragmento.strip() for fragmento in fragmentos_parrafo
            )
            if parrafo:
                resultado.append(parrafo)
            fragmentos_parrafo.clear()

    for linea in lineas:
        # Ignorar líneas vacías: son formato, no contenido.
        if not linea.strip():
            continue

        linea_limpia = linea.strip()

        # Apartado principal: X. (ej. 1. OBJETO).
        if re.match(r"^\d+\.\s+", linea_limpia):
            cerrar_parrafo()
            resultado.append(f"# {linea_limpia}")
            continue

        # Subapartado: X.X. (ej. 3.1. DAÑOS).
        if re.match(r"^\d+\.\d+\.?\s+", linea_limpia):
            cerrar_parrafo()
            resultado.append(f"## {linea_limpia}")
            continue

        # Línea normal: añadirla al párrafo actual.
        fragmento = linea_limpia
        fragmentos_parrafo.append(fragmento)

        # El punto final indica que el párrafo ha terminado.
        if fragmento.endswith("."):
            cerrar_parrafo()

    # Añadir el último párrafo, si el archivo no termina en punto.
    cerrar_parrafo()

    # Una línea en blanco entre todos los bloques.
    return "\n\n".join(resultado) + ("\n" if resultado else "")


def procesar_archivo(entrada: Path, salida: Path):
    """Reformatea un archivo y guarda el resultado."""
    texto = entrada.read_text(encoding="utf-8")
    resultado = reformatear(texto)

    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(resultado, encoding="utf-8", newline="\n")

    print(f"Documento reformateado correctamente: {salida}")


def main():
    parser = argparse.ArgumentParser(
        description="Reformatea uno o varios documentos Markdown."
    )

    parser.add_argument(
        "entrada",
        nargs="?",
        type=Path,
        help="Archivo Markdown de entrada (opcional).",
    )

    parser.add_argument(
        "-o",
        "--salida",
        type=Path,
        help="Archivo de salida para el procesamiento individual.",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # MODO 1: Sin argumentos -> procesar todos los .md.
    # --------------------------------------------------
    if args.entrada is None:

        if args.salida is not None:
            parser.error("--salida requiere especificar un archivo de entrada.")

        directorio = Path.cwd()
        carpeta_salida = directorio / "formated"

        # glob() solo busca en el directorio actual.
        # No entra en subdirectorios, evitando procesar
        # los archivos generados dentro de "formated".
        archivos = sorted(directorio.glob("*.md"))

        if not archivos:
            print("No se han encontrado archivos .md.")
            return

        for archivo in archivos:
            salida = carpeta_salida / (
                f"{archivo.stem}_formateado{archivo.suffix}"
            )
            procesar_archivo(archivo, salida)

        print(
            f"\nProcesamiento terminado. "
            f"Archivos guardados en: {carpeta_salida}"
        )

        return

    # --------------------------------------------------
    # MODO 2: Archivo especificado -> procesamiento individual.
    # --------------------------------------------------
    if not args.entrada.is_file():
        parser.error(f"No existe el archivo: {args.entrada}")

    salida = args.salida or args.entrada.with_name(
        f"{args.entrada.stem}_formateado{args.entrada.suffix}"
    )

    procesar_archivo(args.entrada, salida)


if __name__ == "__main__":
    main()
