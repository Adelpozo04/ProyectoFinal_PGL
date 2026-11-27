import json
import os
from pathlib import Path
import shutil


RUTA_INFORMES_ORIGINALES = Path('datos') / 'informes' / 'originales'
RUTA_SINTETICOS = Path('sinteticos')

CATEGORIAS_CONCLUSION = ('correcto', 'incorrecto', 'no se puede determinar')

# categoria -> nombre campo en JSON configuracion
CLAVES_CONCLUSION = {
    'correcto': 'correcta',
    'incorrecto': 'incorrecta',
    'no se puede determinar': 'indeterminada',
}

# sufijos para los nombres
SUFIJOS_VARIANTE = {
    'correcto': '__conclusiones_correctas.md',
    'incorrecto': '__conclusiones_incorrectas.md',
    'no se puede determinar': '__conclusiones_indeterminadas.md',
}
SUFIJO_ORIGINAL = '__sin_modificar.md'

# 
NOMBRES_TEST = {
    'NT_Informe pericial sobre humedades.md',
    'NT_Daños por Filtración de Agua en Vivienda.md',
    'Ejemplo-Informe-Dictamen-2.md',
    'informe-pericial.md',
}


class GeneradorInformesSinteticos:
    """Carga las configuraciones y genera informes y manifiestos para el dataset."""

    @staticmethod
    def cargar_configuraciones(ruta_configuraciones: Path) -> list[dict]:
        """Lee y valida los JSON de configuración asociados a los informes originales."""
        ruta_configuraciones = ruta_configuraciones.resolve()
        raiz_proyecto = ruta_configuraciones.parent
        configuraciones = []
        nombres = set()
        campos_configuracion = {'archivo_original', 'conclusion'}
        campos_conclusion_base = {'inicio', 'fin', 'categoria_original'}

        if not ruta_configuraciones.is_dir():
            raise FileNotFoundError(
                f'No existe la carpeta de configuraciones: {ruta_configuraciones}'
            )

        for ruta_json in sorted(ruta_configuraciones.glob('*.json')):
            configuracion = json.loads(ruta_json.read_text(encoding='utf-8-sig'))
            if (
                not isinstance(configuracion, dict)
                or set(configuracion) != campos_configuracion
                or not isinstance(configuracion['conclusion'], dict)
                or not campos_conclusion_base.issubset(configuracion['conclusion'])
            ):
                raise ValueError(f'{ruta_json}: estructura de configuración inválida.')

            conclusion = configuracion['conclusion']
            nombre = configuracion['archivo_original']
            if not isinstance(nombre, str):
                raise ValueError(f'{ruta_json}: archivo_original debe ser un nombre .md.')
            if not nombre.strip():
                nombre = f'{ruta_json.stem}.md'
                configuracion['archivo_original'] = nombre
            if Path(nombre).name != nombre or not nombre.endswith('.md'):
                raise ValueError(f'{ruta_json}: archivo_original debe ser un nombre .md.')
            if nombre in nombres:
                raise ValueError(f'{ruta_json}: configuración duplicada para {nombre!r}.')
            nombres.add(nombre)

            ruta_original = (raiz_proyecto / RUTA_INFORMES_ORIGINALES / nombre).resolve()
            if not ruta_original.is_file():
                raise FileNotFoundError(
                    f'{ruta_json}: no existe el original {ruta_original}.'
                )
            categoria_original = conclusion['categoria_original']
            if (
                not isinstance(categoria_original, str)
                or categoria_original not in CATEGORIAS_CONCLUSION
            ):
                raise ValueError(
                    f'{ruta_json}: categoria_original no permitida: '
                    f'{conclusion["categoria_original"]!r}.'
                )
            claves_requeridas = campos_conclusion_base | {
                clave
                for categoria, clave in CLAVES_CONCLUSION.items()
                if categoria != categoria_original
            }
            claves_permitidas = claves_requeridas | {
                CLAVES_CONCLUSION[categoria_original]
            }
            if (
                not claves_requeridas.issubset(conclusion)
                or not set(conclusion).issubset(claves_permitidas)
            ):
                raise ValueError(f'{ruta_json}: estructura de conclusión inválida.')
            if not isinstance(conclusion['inicio'], str) or not conclusion['inicio']:
                raise ValueError(f'{ruta_json}: inicio debe ser texto no vacío.')
            if conclusion['fin'] is not None and not isinstance(conclusion['fin'], str):
                raise ValueError(f'{ruta_json}: fin debe ser texto o null.')
            for categoria, clave in CLAVES_CONCLUSION.items():
                if clave not in conclusion:
                    continue
                texto = conclusion[clave]
                if isinstance(texto, list) and all(
                    isinstance(linea, str) for linea in texto
                ):
                    texto = '\n'.join(texto)
                    conclusion[clave] = texto
                if not isinstance(texto, str) or (
                    categoria != categoria_original and not texto.strip()
                ):
                    raise ValueError(f'{ruta_json}: {clave} debe ser texto no vacío.')

            configuracion['_ruta_original'] = ruta_original
            configuraciones.append(configuracion)

        if not configuraciones:
            raise ValueError(f'No hay configuraciones JSON en {ruta_configuraciones}.')
        return configuraciones

    @staticmethod
    def extraer_conclusiones(contenido: str, configuracion: dict) -> tuple[int, int]:
        """Devuelve los límites del bloque de conclusiones dentro del informe."""
        conclusion = configuracion['conclusion']
        inicio = contenido.find(conclusion['inicio'])
        if inicio < 0:
            raise ValueError(
                f'{configuracion["archivo_original"]}: no se encontró el inicio '
                f'{conclusion["inicio"]!r}.'
            )

        if conclusion['fin'] is None:
            fin = len(contenido)
        else:
            fin = contenido.find(conclusion['fin'], inicio)
            if fin < 0:
                raise ValueError(
                    f'{configuracion["archivo_original"]}: no se encontró el final '
                    f'{conclusion["fin"]!r}.'
                )
        return inicio, fin

    @staticmethod
    def reemplazar_conclusiones(
        contenido: str,
        configuracion: dict,
        categoria: str,
    ) -> str:
        """Sustituye las conclusiones de un informe por el texto de una categoría."""
        inicio, fin = GeneradorInformesSinteticos.extraer_conclusiones(
            contenido,
            configuracion,
        )
        conclusion = configuracion['conclusion'][CLAVES_CONCLUSION[categoria]]
        return contenido[:inicio] + conclusion + contenido[fin:]

    @staticmethod
    def generar_variantes(
        ruta_configuraciones: Path,
        ruta_dataset: Path,
    ) -> list[dict]:
        """Genera en `sinteticos/` las copias originales y sus variantes de conclusión."""
        ruta_dataset = ruta_dataset.resolve()
        raiz_proyecto = ruta_configuraciones.resolve().parent
        ruta_originales = raiz_proyecto / RUTA_INFORMES_ORIGINALES
        configuraciones = GeneradorInformesSinteticos.cargar_configuraciones(
            ruta_configuraciones
        )
        nombres_originales = {ruta.name for ruta in ruta_originales.glob('*.md')}
        nombres_configurados = {
            config['archivo_original'] for config in configuraciones
        }
        if nombres_originales != nombres_configurados:
            raise ValueError(
                'Los originales y las configuraciones deben contener exactamente '
                'los mismos nombres de archivo.'
            )

        nombres_test_desconocidos = NOMBRES_TEST - nombres_configurados
        if nombres_test_desconocidos:
            raise ValueError(
                f'Informes de test sin configuración: '
                f'{sorted(nombres_test_desconocidos)}'
            )

        preparados = []
        for configuracion in configuraciones:
            ruta_original = configuracion['_ruta_original']
            contenido = ruta_original.read_text(encoding='utf-8-sig').strip()
            GeneradorInformesSinteticos.extraer_conclusiones(
                contenido,
                configuracion,
            )
            preparados.append((configuracion, contenido))

        ruta_sinteticos = ruta_dataset / RUTA_SINTETICOS
        ruta_sinteticos.mkdir(parents=True, exist_ok=True)
        for informe_obsoleto in ruta_sinteticos.glob('*.md'):
            informe_obsoleto.unlink()

        registros = []
        for configuracion, contenido in preparados:
            nombre_original = configuracion['archivo_original']
            categoria_original = configuracion['conclusion']['categoria_original']
            nombre_copia = f'{Path(nombre_original).stem}{SUFIJO_ORIGINAL}'
            ruta_copia = ruta_sinteticos / nombre_copia
            shutil.copyfile(configuracion['_ruta_original'], ruta_copia)
            registros.append({
                'fuente': nombre_original,
                'ruta': ruta_copia,
                'tipo': 'original',
                'evaluacion_conclusiones': categoria_original,
            })

            for categoria in CATEGORIAS_CONCLUSION:
                if categoria == categoria_original:
                    continue
                variante = GeneradorInformesSinteticos.reemplazar_conclusiones(
                    contenido,
                    configuracion,
                    categoria,
                )
                nombre_variante = (
                    f'{Path(nombre_original).stem}{SUFIJOS_VARIANTE[categoria]}'
                )
                ruta_variante = ruta_sinteticos / nombre_variante
                ruta_variante.write_text(variante + '\n', encoding='utf-8')
                registros.append({
                    'fuente': nombre_original,
                    'ruta': ruta_variante,
                    'tipo': 'sintetico',
                    'evaluacion_conclusiones': categoria,
                })

        return registros

    @staticmethod
    def escribir_datasets(
        ruta_dataset: Path,
        registros: list[dict],
    ) -> dict[str, list[dict]]:
        """Escribe los manifiestos de entrenamiento y test a partir de los registros."""
        ruta_dataset = ruta_dataset.resolve()
        datasets = {'entrenamiento': [], 'test': []}
        for registro in registros:
            nombre_dataset = (
                'test' if registro['fuente'] in NOMBRES_TEST else 'entrenamiento'
            )
            ruta_relativa = Path(
                os.path.relpath(registro['ruta'], ruta_dataset)
            ).as_posix()
            datasets[nombre_dataset].append({
                'path': ruta_relativa,
                'evaluacion_conclusiones': registro['evaluacion_conclusiones'],
                'tipo': registro['tipo'],
            })

        for nombre, entradas in datasets.items():
            orden_categorias = {
                categoria: indice
                for indice, categoria in enumerate(CATEGORIAS_CONCLUSION)
            }
            orden_tipos = {'original': 0, 'sintetico': 1}
            entradas.sort(
                key=lambda entrada: (
                    orden_categorias[entrada['evaluacion_conclusiones']],
                    orden_tipos[entrada['tipo']],
                )
            )
            ruta_json = ruta_dataset / f'{nombre}.json'
            ruta_json.write_text(
                json.dumps(entradas, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
        return datasets

    @staticmethod
    def main() -> None:
        """Genera los informes sintéticos y escribe los manifiestos del proyecto."""
        base = Path(__file__).resolve().parents[1]
        ruta_dataset = base / 'datos' / 'informes'
        registros = GeneradorInformesSinteticos.generar_variantes(
            base / 'configuraciones_variaciones_sinteticas',
            ruta_dataset,
        )
        datasets = GeneradorInformesSinteticos.escribir_datasets(
            ruta_dataset,
            registros,
        )
        sinteticos = sum(registro['tipo'] == 'sintetico' for registro in registros)
        print(
            f'Generados {sinteticos} informes sintéticos y '
            f'{len(registros) - sinteticos} originales.'
        )
        print('Datasets:', {nombre: len(entradas) for nombre, entradas in datasets.items()})


if __name__ == '__main__':
    GeneradorInformesSinteticos.main()
