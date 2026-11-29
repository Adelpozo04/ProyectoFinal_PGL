from ..datos import CargadorInformes


PREDICCION_INVALIDA = 'sin JSON válido'


def obtener_prediccion(fila: dict) -> str:
    evaluacion = fila['evaluacion']
    if not isinstance(evaluacion, dict):
        return PREDICCION_INVALIDA
    prediccion = evaluacion.get(CargadorInformes.CLAVE_EVALUACION)
    if not isinstance(prediccion, str) or prediccion not in CargadorInformes.VALORES_PERMITIDOS:
        return PREDICCION_INVALIDA
    return prediccion


def acierta(fila: dict) -> bool:
    return obtener_prediccion(fila) == fila['esperada']


def matriz_confusion(resultados: list[dict], etiquetas: list[str]) -> list[list[int]]:
    indices = {etiqueta: indice for indice, etiqueta in enumerate(etiquetas)}
    matriz = [[0 for _ in etiquetas] for _ in etiquetas]
    for fila in resultados:
        matriz[indices[fila['esperada']]][indices[obtener_prediccion(fila)]] += 1
    return matriz
