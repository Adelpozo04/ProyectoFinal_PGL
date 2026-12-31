from pathlib import Path

import pytest

from ajuste_fino_informes_periciales.utils.logger import Logger, logger


def _crear_logger_unico(request, **kwargs) -> Logger:
    return Logger(name=f'test-logger-{request.node.name}', **kwargs)


def test_configuracion_por_defecto_logger_global():
    assert logger.log_dir == Path('output/logs')
    assert logger.global_log_path == Path('output/logs/ALL_LOGS.log')


def test_fichero_global_recibe_todas_las_salidas(tmp_path, capsys, request):
    log = _crear_logger_unico(
        request,
        level='DEBUG',
        log_dir=tmp_path,
        global_log_file='ALL_LOGS',
    )
    try:
        log.info('Mensaje normal', paso=1)
        log.debug('Mensaje silencioso', stdout=False, paso=2)
        log.warning('Mensaje dirigido', log_file='tarea', stdout=False, paso=3)
        log.info('Mensaje en todos', log_file='tarea', paso=4)
    finally:
        log.close()

    salida_stdout = capsys.readouterr().out
    contenido_global = (tmp_path / 'ALL_LOGS.log').read_text(encoding='utf-8')
    contenido_tarea = (tmp_path / 'tarea.log').read_text(encoding='utf-8')

    # stdout solo recibe los que no tienen stdout=False
    assert 'Mensaje normal' in salida_stdout
    assert 'Mensaje en todos' in salida_stdout
    assert 'Mensaje silencioso' not in salida_stdout
    assert 'Mensaje dirigido' not in salida_stdout

    # ALL_LOGS.log recibe TODOS sin excepción
    assert 'Mensaje normal' in contenido_global
    assert 'Mensaje silencioso' in contenido_global
    assert 'Mensaje dirigido' in contenido_global
    assert 'Mensaje en todos' in contenido_global

    # tarea.log solo recibe los mensajes dirigidos a 'tarea'
    assert 'Mensaje normal' not in contenido_tarea
    assert 'Mensaje silencioso' not in contenido_tarea
    assert 'Mensaje dirigido' in contenido_tarea
    assert 'Mensaje en todos' in contenido_tarea


def test_no_duplica_extension_ni_lineas_si_coincide_con_global(tmp_path, request):
    log = _crear_logger_unico(
        request,
        level='INFO',
        log_dir=tmp_path,
        global_log_file='ALL_LOGS.log',
    )
    try:
        log.info('Unica linea', log_file='ALL_LOGS', stdout=False)
        log.info('Otra linea', log_file='extra.log', stdout=False)
    finally:
        log.close()

    assert (tmp_path / 'ALL_LOGS.log').exists()
    assert not (tmp_path / 'ALL_LOGS.log.log').exists()
    assert (tmp_path / 'extra.log').exists()
    assert not (tmp_path / 'extra.log.log').exists()

    lineas_global = (tmp_path / 'ALL_LOGS.log').read_text(encoding='utf-8').splitlines()
    assert sum('Unica linea' in linea for linea in lineas_global) == 1


def test_logger_sin_fichero_global(tmp_path, capsys, request):
    log = _crear_logger_unico(
        request,
        level='INFO',
        log_dir=tmp_path,
        global_log_file=None,
    )
    try:
        assert log.global_log_path is None
        log.info('Solo consola')
        log.info('Solo fichero extra', log_file='especifico', stdout=False)
    finally:
        log.close()

    salida_stdout = capsys.readouterr().out
    assert 'Solo consola' in salida_stdout
    assert 'Solo fichero extra' not in salida_stdout

    archivos = list(tmp_path.glob('*.log'))
    assert archivos == [tmp_path / 'especifico.log']
    assert 'Solo fichero extra' in archivos[0].read_text(encoding='utf-8')


def test_error_con_excepcion_en_fichero_adicional(tmp_path, capsys, request):
    log = _crear_logger_unico(
        request,
        level='DEBUG',
        log_dir=tmp_path,
        global_log_file='ALL_LOGS',
    )
    try:
        try:
            raise RuntimeError('fallo controlado')
        except RuntimeError as exc:
            log.error('Error en proceso', exc, log_file='errores', stdout=False, id=7)
    finally:
        log.close()

    assert capsys.readouterr().out == ''
    for nombre in ('ALL_LOGS.log', 'errores.log'):
        contenido = (tmp_path / nombre).read_text(encoding='utf-8')
        assert 'Error en proceso' in contenido
        assert 'error="fallo controlado"' in contenido
        assert 'traceback=' in contenido
        assert 'id=7' in contenido


def test_setup_logger_conserva_ficheros_y_respeta_nivel(tmp_path, request):
    log = _crear_logger_unico(
        request,
        level='DEBUG',
        log_dir=tmp_path,
        global_log_file='ALL_LOGS',
    )
    try:
        log.setup_logger('WARNING')
        log.debug('No debe escribirse', log_file='descartado', stdout=False)
        log.warning('Si debe escribirse', log_file='avisos', stdout=False)
    finally:
        log.close()

    assert not (tmp_path / 'descartado.log').exists()
    assert 'Si debe escribirse' in (tmp_path / 'ALL_LOGS.log').read_text(encoding='utf-8')
    assert 'Si debe escribirse' in (tmp_path / 'avisos.log').read_text(encoding='utf-8')


def test_nombre_fichero_vacio_lanza_error(tmp_path, request):
    with pytest.raises(ValueError):
        _crear_logger_unico(
            request,
            log_dir=tmp_path,
            global_log_file='   ',
        )


def test_variables_entorno_para_defaults(monkeypatch):
    import importlib
    import ajuste_fino_informes_periciales.utils.logger as logger_mod

    monkeypatch.setenv('LOG_DIR', 'custom/logs')
    monkeypatch.setenv('GLOBAL_LOG_FILE', 'MI_GLOBAL')
    try:
        reloaded = importlib.reload(logger_mod)
        assert reloaded.DEFAULT_LOG_DIR == Path('custom/logs')
        assert reloaded.DEFAULT_GLOBAL_LOG_FILE == 'MI_GLOBAL'
        assert reloaded.logger.log_dir == Path('custom/logs')
        assert reloaded.logger.global_log_path == Path('custom/logs/MI_GLOBAL.log')
    finally:
        monkeypatch.undo()
        importlib.reload(logger_mod)
