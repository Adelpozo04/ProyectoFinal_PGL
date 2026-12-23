from ..dimensiones.conclusiones_data import (
    CONCLUSION_DIMENSION_ID,
    CONCLUSION_VALUES,
)


# Etiqueta usada para contabilizar respuestas que no cumplen el contrato JSON esperado.
PREDICCION_INVALIDA = 'sin JSON válido'


def obtener_prediccion(fila: dict) -> str:
    """Metodo encargado de evaluar y obtener el valor concreto la prediccion que haya hecho el modelo respecto a un informe
            
    Parámetros:
        fila: resultados del modelo al predecir un informe en especifico

    Devuelve:
        Prediccion que ha hecho el modelo respecto al informe que se le haya aportado
    """
    #TODO deteccion de errores si el diccionario fila no tiene las claves esperadas
    #Sacamos la prediccion parseada que haya hecho el modelo
    evaluacion = fila['evaluacion']

    #Primero comprobamos que el formato de esta es correcto, es decir, un diccionario
    if not isinstance(evaluacion, dict):
        return PREDICCION_INVALIDA
    
    #Despues obtenemos la palabra clave que nos marca su prediccion respecto al informe, comprobando asi mismo que esta dentro de las
    # opciones permitidas
    prediccion = evaluacion.get(CONCLUSION_DIMENSION_ID)
    if not isinstance(prediccion, str) or prediccion not in CONCLUSION_VALUES:
        return PREDICCION_INVALIDA

    #Si todo sale bien devolvemos aislada la palabra que indica la prediccion que ha hecho el modelo
    return prediccion


def acierta(fila: dict) -> bool:
    """Metodo encargado comprobar si la prediccion del modelo corresponde al valor real
                    
    Parámetros:
        fila: resultados del modelo al predecir un informe en especifico

    Devuelve:
        Booleano que indica si se ha acertado con la prediccion o no
    """
    #TODO este metodo cabria repensarlo no solo para incluir al resto de secciones que se revisen, 
    # sino para poder saber en cuales se equivoca mas o menos cada modelo
    return obtener_prediccion(fila) == fila['esperada']


def matriz_confusion(resultados: list[dict], etiquetas: list[str]) -> list[list[int]]:
    """Metodo encargado generar una matriz de confusion con el respecto a los valores predecidos por el modelo y el 
    resultado que se esperaba de ellos
                            
    Parámetros:
        resultados: lista con los distintos resultados que obtuvo el modelo frente a los distintos informes evaluados
        etiquetas: conjunto de valores permitidos que podia predecir el modelo

    Devuelve:
        Matriz de confusion con los resultados esperados y predecidos por el modelo
    """
    #Sacamos los distintos valores permitidos de las etiquetas
    indices = {etiqueta: indice for indice, etiqueta in enumerate(etiquetas)}
    
    #Creamos una matriz del tamaño de NxN siendo N el numero de valores permitidos
    matriz = [[0 for _ in etiquetas] for _ in etiquetas]
    for fila in resultados:
        matriz[indices[fila['esperada']]][indices[obtener_prediccion(fila)]] += 1
    return matriz
