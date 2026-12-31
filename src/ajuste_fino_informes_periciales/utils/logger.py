"""Utilidades de logging estructurado (estilo logfmt) del proyecto.

Este módulo encapsula ``logging`` de la librería estándar para ofrecer una
interfaz uniforme basada en mensajes con pares ``clave=valor`` (logfmt) y
enrutamiento flexible hacia consola y ficheros de log.

Reglas de salida:
    1. **Fichero global**: si el logger se inicializa con ``global_log_file``,
       **todos** los mensajes emitidos (que superen el nivel configurado) se
       escriben siempre en ese fichero, sin excepción.
    2. **Salida estándar (``stdout``)**: por defecto todos los mensajes se
       muestran también en ``sys.stdout``, salvo que en la llamada se indique
       expresamente ``stdout=False``.
    3. **Fichero adicional por mensaje**: cualquier llamada (``debug``,
       ``info``, ``warning``, ``error``) puede indicar ``log_file='nombre'``
       para escribir además ese registro en un fichero específico dentro de
       ``log_dir``. La extensión ``.log`` se añade automáticamente si no está
       presente.

Uso habitual::

    from ajuste_fino_informes_periciales.utils.logger import logger

    # Va a stdout y a output/logs/ALL_LOGS.log
    logger.info('Modelo cargado', modelo='qwen', dispositivo='cuda')

    # Va a output/logs/ALL_LOGS.log y a output/logs/entrenamiento.log, sin stdout
    logger.debug(
        'Paso completado',
        log_file='entrenamiento',
        stdout=False,
        paso=42,
    )

La instancia global ``logger`` toma su configuración por defecto de las
variables de entorno (cargando ``.env`` automáticamente si existe):

- ``LOG_LEVEL``: nivel inicial de severidad (por defecto ``'DEBUG'``).
- ``LOG_DIR``: carpeta base de ficheros de log (por defecto ``'output/logs'``).
- ``GLOBAL_LOG_FILE``: nombre del fichero global sin ``.log`` (por defecto
  ``'ALL_LOGS'``, resultando en ``output/logs/ALL_LOGS.log``). Si se deja vacío
  o como ``none``/``null``, se desactiva el fichero global.
"""

import logging
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Optional, Protocol, Union

from dotenv import find_dotenv, load_dotenv

_ENV_FILE = find_dotenv(usecwd=True)
if _ENV_FILE:
    load_dotenv(_ENV_FILE, override=False)


def _leer_env_opcional(nombre: str, default: Optional[str]) -> Optional[str]:
    """Lee una variable de entorno opcional normalizando valores vacíos a ``None``."""
    valor = os.getenv(nombre)
    if valor is None:
        return default
    valor_limpio = valor.strip()
    if valor_limpio.lower() in {'', 'none', 'null'}:
        return None
    return valor_limpio


LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
DEFAULT_LOG_DIR = Path(
    (os.getenv('LOG_DIR') or '').strip() or 'output/logs'
)
DEFAULT_GLOBAL_LOG_FILE = _leer_env_opcional('GLOBAL_LOG_FILE', 'ALL_LOGS')
_UNSET: Any = object()


class SupportsStr(Protocol):
    """Protocolo para objetos convertibles a cadena mediante ``str()``."""

    def __str__(self) -> str: ...


class LogfmtMessage:
    """Representa un mensaje de log con contexto estructurado en formato logfmt.

    Combina un mensaje principal con pares ``clave=valor`` escapados para
    mantener cada entrada en una sola línea legible tanto por humanos como por
    parsers de logs.

    Args:
        message: Mensaje principal del evento. Es solo posicional para evitar
            colisiones si se pasa una clave ``message`` en ``kwargs``.
        **kwargs: Campos de contexto adicionales convertibles a cadena.
    """

    def __init__(self, message: str, /, **kwargs: SupportsStr):
        self.message = message
        self.kwargs = kwargs

    def __str__(self) -> str:
        """Serializa el mensaje y sus pares de contexto en una línea logfmt."""
        contexto = ' '.join(
            f'{clave}={_escape(str(valor))}'
            for clave, valor in self.kwargs.items()
        )
        return f'{_escape(self.message)} {contexto}'.rstrip()


def _escape(value: str) -> str:
    """Escapa una cadena para su emisión segura en formato logfmt.

    Si ``value`` contiene espacios, comillas dobles o saltos de línea, escapa
    barras invertidas, comillas dobles y saltos de línea, y envuelve el
    resultado entre comillas dobles. En caso contrario devuelve ``value`` sin
    modificaciones.

    Args:
        value: Cadena de texto a escapar.

    Returns:
        Cadena lista para insertarse en una línea logfmt.
    """
    if '"' in value or ' ' in value or '\n' in value:
        escaped = value.replace('\\', '\\\\').replace('"', '\\"')
        escaped = escaped.replace('\n', '\\n')
        return f'"{escaped}"'
    return value


def _resolver_ruta_log(log_dir: Path, filename: Union[str, Path]) -> Path:
    """Resuelve la ruta completa de un fichero de log dentro de ``log_dir``.

    Añade automáticamente la extensión ``.log`` cuando el nombre indicado no
    termina ya en ``.log``. Admite nombres simples (``'entrenamiento'``) o
    subrutas relativas dentro de ``log_dir`` (``'tareas/evaluacion'``).

    Args:
        log_dir: Carpeta base configurada para los ficheros de log.
        filename: Nombre del fichero de log (con o sin extensión ``.log``).

    Returns:
        Ruta completa al fichero ``.log`` dentro de ``log_dir``.

    Raises:
        ValueError: Si ``filename`` está vacío o solo contiene espacios.
    """
    nombre = str(filename).strip()
    if not nombre:
        raise ValueError('El nombre del fichero de log no puede estar vacío.')
    if not nombre.lower().endswith('.log'):
        nombre = f'{nombre}.log'
    return log_dir / nombre


class DynamicStdoutHandler(logging.StreamHandler):
    """``StreamHandler`` que resuelve ``sys.stdout`` en cada emisión.

    A diferencia del ``StreamHandler`` estándar —que guarda la referencia al
    stream al inicializarse—, este handler actualiza ``self.stream`` a
    ``sys.stdout`` en cada llamada a ``emit``. Esto garantiza que redirecciones
    dinámicas de salida estándar (como ``capsys`` en ``pytest`` o
    ``contextlib.redirect_stdout``) capturen correctamente los logs.

    Además respeta el atributo ``emit_stdout`` del ``LogRecord`` (``True`` por
    defecto), permitiendo silenciar mensajes concretos en consola sin afectar a
    los ficheros de log.
    """

    def emit(self, record: logging.LogRecord) -> None:
        """Emite el registro en ``sys.stdout`` salvo que ``emit_stdout`` sea ``False``."""
        if not getattr(record, 'emit_stdout', True):
            return
        self.stream = sys.stdout
        super().emit(record)


class DynamicFileRouterHandler(logging.Handler):
    """Handler que enruta registros a un fichero adicional indicado por mensaje.

    Inspecciona el atributo ``extra_log_file`` del ``LogRecord``. Cuando está
    informado, resuelve la ruta dentro de ``log_dir`` (añadiendo ``.log`` si
    falta), reutiliza o crea un ``logging.FileHandler`` UTF-8 para ese fichero
    y escribe el registro con el mismo formato que el resto de salidas.

    Si la ruta resuelta coincide con el fichero global del logger, omite la
    escritura para evitar duplicar la misma línea en dicho fichero.
    """

    def __init__(
        self,
        log_dir: Path,
        formatter: logging.Formatter,
        global_log_path: Optional[Path] = None,
    ):
        super().__init__()
        self._log_dir = log_dir
        self._formatter = formatter
        self._global_log_path = (
            global_log_path.resolve() if global_log_path is not None else None
        )
        self._handlers: dict[Path, logging.FileHandler] = {}

    def configure(
        self,
        log_dir: Path,
        global_log_path: Optional[Path] = None,
    ) -> None:
        """Actualiza la carpeta base y la ruta del fichero global."""
        self._log_dir = log_dir
        self._global_log_path = (
            global_log_path.resolve() if global_log_path is not None else None
        )

    def setLevel(self, level: Union[int, str]) -> None:
        """Sincroniza el nivel de severidad en el router y sus handlers cacheados."""
        super().setLevel(level)
        for handler in self._handlers.values():
            handler.setLevel(level)

    def _obtener_handler(self, ruta: Path) -> logging.FileHandler:
        handler = self._handlers.get(ruta)
        if handler is None:
            ruta.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(ruta, encoding='utf-8')
            handler.setFormatter(self._formatter)
            handler.setLevel(self.level)
            self._handlers[ruta] = handler
        return handler

    def emit(self, record: logging.LogRecord) -> None:
        """Escribe el registro en el fichero adicional especificado, si aplica."""
        extra_log_file = getattr(record, 'extra_log_file', None)
        if not extra_log_file:
            return
        ruta = _resolver_ruta_log(self._log_dir, extra_log_file).resolve()
        if self._global_log_path is not None and ruta == self._global_log_path:
            return
        handler = self._obtener_handler(ruta)
        handler.emit(record)

    def close(self) -> None:
        """Cierra y libera todos los ``FileHandler`` adicionales abiertos."""
        for handler in self._handlers.values():
            handler.close()
        self._handlers.clear()
        super().close()


class Logger:
    """Logger compartido del proyecto con salida a ``stdout`` y ficheros en logfmt.

    Envuelve un ``logging.Logger`` estándar evitando la propagación al logger
    raíz y formateando cada registro como::

        %(asctime)s - %(name)s - %(levelname)s - %(message)s

    donde ``%(message)s`` se genera con :class:`LogfmtMessage`.

    Política de enrutamiento:
        - Si ``global_log_file`` está configurado, **todos** los logs se
          escriben siempre en ``<log_dir>/<global_log_file>.log``.
        - Cada log se escribe también en ``stdout`` salvo que se pase
          ``stdout=False``.
        - Si en una llamada se indica ``log_file='nombre'``, ese log se escribe
          además en ``<log_dir>/<nombre>.log`` (sin necesidad de incluir
          ``.log``).

    Args:
        name: Nombre del logger subyacente en el registro de ``logging``.
        level: Nivel inicial de severidad (``'DEBUG'``, ``'INFO'``,
            ``'WARNING'``, ``'ERROR'``, ``'CRITICAL'``). Si no es válido, se
            usa ``logging.DEBUG``.
        log_dir: Carpeta base donde se guardan el fichero global y los ficheros
            adicionales por llamada. Por defecto ``output/logs``.
        global_log_file: Nombre del fichero global que recibirá todas las
            salidas sin excepción (sin necesidad de añadir ``.log``). Si es
            ``None``, no se crea fichero global.
    """

    def __init__(
        self,
        name: str = 'ajuste-informes',
        level: str = 'DEBUG',
        log_dir: Union[str, Path] = DEFAULT_LOG_DIR,
        global_log_file: Optional[Union[str, Path]] = None,
    ):
        self._logger = logging.getLogger(name)
        self._formatter = logging.Formatter(LOG_FORMAT)
        self._log_dir = Path(log_dir)
        self._global_log_file = global_log_file
        self._global_log_path: Optional[Path] = None
        self._stdout_handler: Optional[DynamicStdoutHandler] = None
        self._global_file_handler: Optional[logging.FileHandler] = None
        self._extra_file_router: Optional[DynamicFileRouterHandler] = None
        self.setup_logger(level)

    @property
    def log_dir(self) -> Path:
        """Carpeta base configurada para los ficheros de log."""
        return self._log_dir

    @property
    def global_log_path(self) -> Optional[Path]:
        """Ruta completa al fichero global de logs, o ``None`` si no está activo."""
        return self._global_log_path

    def setup_logger(
        self,
        level: str,
        *,
        log_dir: Union[str, Path] = _UNSET,
        global_log_file: Optional[Union[str, Path]] = _UNSET,
    ) -> None:
        """Configura el nivel, la propagación y los handlers del logger.

        Si ``log_dir`` o ``global_log_file`` no se indican, conserva la
        configuración actual del logger. Sincroniza el nivel en el logger y en
        todos sus handlers (consola, fichero global y ficheros adicionales).

        Args:
            level: Nombre del nivel de logging (insensible a mayúsculas).
                Ante un valor desconocido, aplica ``logging.DEBUG``.
            log_dir: Nueva carpeta base de ficheros de log (opcional).
            global_log_file: Nuevo nombre del fichero global sin ``.log``
                (opcional). Pasar ``None`` desactiva el fichero global.
        """
        if log_dir is not _UNSET:
            self._log_dir = Path(log_dir)
        if global_log_file is not _UNSET:
            self._global_log_file = global_log_file

        nivel = getattr(logging, level.upper(), logging.DEBUG)
        self._logger.setLevel(nivel)
        self._logger.propagate = False

        if (
            self._stdout_handler is None
            or self._stdout_handler not in self._logger.handlers
        ):
            self._stdout_handler = DynamicStdoutHandler()
            self._stdout_handler.setFormatter(self._formatter)
            self._logger.addHandler(self._stdout_handler)

        self._configurar_fichero_global()

        if (
            self._extra_file_router is None
            or self._extra_file_router not in self._logger.handlers
        ):
            self._extra_file_router = DynamicFileRouterHandler(
                log_dir=self._log_dir,
                formatter=self._formatter,
                global_log_path=self._global_log_path,
            )
            self._logger.addHandler(self._extra_file_router)
        else:
            self._extra_file_router.configure(
                log_dir=self._log_dir,
                global_log_path=self._global_log_path,
            )

        for handler in self._logger.handlers:
            handler.setLevel(nivel)

    def _configurar_fichero_global(self) -> None:
        if self._global_log_file is None:
            if self._global_file_handler is not None:
                self._logger.removeHandler(self._global_file_handler)
                self._global_file_handler.close()
                self._global_file_handler = None
            self._global_log_path = None
            return

        ruta_global = _resolver_ruta_log(self._log_dir, self._global_log_file)
        misma_ruta = (
            self._global_log_path is not None
            and self._global_log_path.resolve() == ruta_global.resolve()
        )
        if (
            misma_ruta
            and self._global_file_handler is not None
            and self._global_file_handler in self._logger.handlers
        ):
            return

        if self._global_file_handler is not None:
            self._logger.removeHandler(self._global_file_handler)
            self._global_file_handler.close()

        ruta_global.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(ruta_global, encoding='utf-8', delay=True)
        handler.setFormatter(self._formatter)
        self._logger.addHandler(handler)
        self._global_file_handler = handler
        self._global_log_path = ruta_global

    def _emitir(
        self,
        level: int,
        message: str,
        *,
        log_file: Optional[Union[str, Path]] = None,
        stdout: bool = True,
        **kwargs: SupportsStr,
    ) -> None:
        if not self._logger.isEnabledFor(level):
            return
        self._logger.log(
            level,
            str(LogfmtMessage(message, **kwargs)),
            extra={
                'emit_stdout': stdout,
                'extra_log_file': log_file,
            },
        )

    def info(
        self,
        message: str,
        *,
        log_file: Optional[Union[str, Path]] = None,
        stdout: bool = True,
        **kwargs: SupportsStr,
    ) -> None:
        """Registra un evento informativo (nivel ``INFO``).

        Args:
            message: Descripción principal del evento.
            log_file: Nombre de un fichero adicional dentro de ``log_dir``
                donde escribir también este mensaje (la extensión ``.log`` se
                añade automáticamente).
            stdout: Si es ``True`` (por defecto), muestra el mensaje por
                ``stdout``. Si es ``False``, lo omite en consola pero lo
                mantiene en el fichero global y en ``log_file``.
            **kwargs: Pares ``clave=valor`` de contexto estructurado.
        """
        self._emitir(
            logging.INFO,
            message,
            log_file=log_file,
            stdout=stdout,
            **kwargs,
        )

    def error(
        self,
        message: str,
        error: Optional[Exception] = None,
        *,
        log_file: Optional[Union[str, Path]] = None,
        stdout: bool = True,
        **kwargs: SupportsStr,
    ) -> None:
        """Registra un error (nivel ``ERROR``), opcionalmente con excepción.

        Cuando se proporciona ``error``, se añaden automáticamente al contexto
        los campos ``error`` (representación textual de la excepción) y
        ``traceback`` (traza obtenida mediante ``traceback.format_exc()``).

        Args:
            message: Descripción principal del error.
            error: Excepción asociada, si existe. Para obtener la traza real,
                debe invocarse dentro de un bloque ``except`` activo.
            log_file: Nombre de un fichero adicional dentro de ``log_dir``
                donde escribir también este mensaje (la extensión ``.log`` se
                añade automáticamente).
            stdout: Si es ``True`` (por defecto), muestra el mensaje por
                ``stdout``. Si es ``False``, lo omite en consola pero lo
                mantiene en el fichero global y en ``log_file``.
            **kwargs: Pares ``clave=valor`` de contexto estructurado.
        """
        if error is not None:
            kwargs['error'] = str(error)
            kwargs['traceback'] = traceback.format_exc()
        self._emitir(
            logging.ERROR,
            message,
            log_file=log_file,
            stdout=stdout,
            **kwargs,
        )

    def warning(
        self,
        message: str,
        *,
        log_file: Optional[Union[str, Path]] = None,
        stdout: bool = True,
        **kwargs: SupportsStr,
    ) -> None:
        """Registra una advertencia (nivel ``WARNING``).

        Args:
            message: Descripción principal de la advertencia.
            log_file: Nombre de un fichero adicional dentro de ``log_dir``
                donde escribir también este mensaje (la extensión ``.log`` se
                añade automáticamente).
            stdout: Si es ``True`` (por defecto), muestra el mensaje por
                ``stdout``. Si es ``False``, lo omite en consola pero lo
                mantiene en el fichero global y en ``log_file``.
            **kwargs: Pares ``clave=valor`` de contexto estructurado.
        """
        self._emitir(
            logging.WARNING,
            message,
            log_file=log_file,
            stdout=stdout,
            **kwargs,
        )

    def debug(
        self,
        message: str,
        *,
        log_file: Optional[Union[str, Path]] = None,
        stdout: bool = True,
        **kwargs: SupportsStr,
    ) -> None:
        """Registra un mensaje de depuración (nivel ``DEBUG``).

        Args:
            message: Descripción principal de depuración.
            log_file: Nombre de un fichero adicional dentro de ``log_dir``
                donde escribir también este mensaje (la extensión ``.log`` se
                añade automáticamente).
            stdout: Si es ``True`` (por defecto), muestra el mensaje por
                ``stdout``. Si es ``False``, lo omite en consola pero lo
                mantiene en el fichero global y en ``log_file``.
            **kwargs: Pares ``clave=valor`` de contexto estructurado.
        """
        self._emitir(
            logging.DEBUG,
            message,
            log_file=log_file,
            stdout=stdout,
            **kwargs,
        )

    def close(self) -> None:
        """Cierra todos los handlers de fichero asociados al logger."""
        if self._global_file_handler is not None:
            self._logger.removeHandler(self._global_file_handler)
            self._global_file_handler.close()
            self._global_file_handler = None
        if self._extra_file_router is not None:
            self._extra_file_router.close()


#: Instancia global compartida del logger.
#: Escribe todas las salidas en ``output/logs/ALL_LOGS.log`` y por defecto en
#: ``stdout``, con nivel inicial leído de ``LOG_LEVEL`` (por defecto ``'DEBUG'``).
logger = Logger(
    level=os.getenv('LOG_LEVEL', 'DEBUG'),
    log_dir=DEFAULT_LOG_DIR,
    global_log_file=DEFAULT_GLOBAL_LOG_FILE,
)
