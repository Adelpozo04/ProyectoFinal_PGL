import logging
import os
import sys
import traceback
from typing import Optional, Protocol


class SupportsStr(Protocol):
    def __str__(self) -> str: ...


class LogfmtMessage:
    def __init__(self, message: str, /, **kwargs: SupportsStr):
        self.message = message
        self.kwargs = kwargs

    def __str__(self) -> str:
        contexto = ' '.join(
            f'{clave}={_escape(str(valor))}'
            for clave, valor in self.kwargs.items()
        )
        return f'{_escape(self.message)} {contexto}'.rstrip()


def _escape(value: str) -> str:
    if '"' in value or ' ' in value or '\n' in value:
        escaped = value.replace('\\', '\\\\').replace('"', '\\"')
        escaped = escaped.replace('\n', '\\n')
        return f'"{escaped}"'
    return value


class DynamicStdoutHandler(logging.StreamHandler):
    def emit(self, record) -> None:
        self.stream = sys.stdout
        super().emit(record)


class Logger:
    """Logger compartido del proyecto con salida stdout en formato estándar."""

    def __init__(self, name: str = 'ajuste-informes', level: str = 'DEBUG'):
        self._logger = logging.getLogger(name)
        self.setup_logger(level)

    def setup_logger(self, level: str) -> None:
        nivel = getattr(logging, level.upper(), logging.DEBUG)
        self._logger.setLevel(nivel)
        self._logger.propagate = False
        if not self._logger.handlers:
            handler = DynamicStdoutHandler()
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            ))
            self._logger.addHandler(handler)
        for handler in self._logger.handlers:
            handler.setLevel(nivel)

    def info(self, message: str, **kwargs) -> None:
        self._logger.info(str(LogfmtMessage(message, **kwargs)))

    def error(
        self,
        message: str,
        error: Optional[Exception] = None,
        **kwargs,
    ) -> None:
        if error is not None:
            kwargs['error'] = str(error)
            kwargs['traceback'] = traceback.format_exc()
        self._logger.error(str(LogfmtMessage(message, **kwargs)))

    def warning(self, message: str, **kwargs) -> None:
        self._logger.warning(str(LogfmtMessage(message, **kwargs)))

    def debug(self, message: str, **kwargs) -> None:
        self._logger.debug(str(LogfmtMessage(message, **kwargs)))


logger = Logger(level=os.getenv('LOG_LEVEL', 'DEBUG'))
