import logging
from collections.abc import Callable
from typing import Any

from func_timeout import FunctionTimedOut, func_timeout

_default_logging_format = "%(asctime)s [%(levelname)s] (%(process)d): %(message)s"
_empty_logging_format = "%(message)s"


def getLogger(
    name: str,
    format: str = _default_logging_format,
    empty_format: bool = False,
    level: str = "INFO",
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    ch = logging.StreamHandler()
    ch.setLevel(level)
    formatter = logging.Formatter(_empty_logging_format if empty_format else format)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def setLevel(
    logger: logging.Logger,
    level: str,
):
    logger.setLevel(level)
    for hdl in logger.handlers:
        hdl.setLevel(level)


def addFileHandler(
    logger: logging.Logger,
    file: str,
    empty_format: bool = False,
) -> logging.Handler:
    fch = logging.FileHandler(file)
    fch.setLevel(logger.getEffectiveLevel())
    formatter = logging.Formatter(
        _empty_logging_format if empty_format else _default_logging_format
    )
    fch.setFormatter(formatter)
    logger.addHandler(fch)

    return fch


def removeFileHandler(logger: logging.Logger, handler: logging.Handler):
    logger.removeHandler(handler)


logger = getLogger(__name__)


class TimeoutFunction:
    @staticmethod
    def call_for(
        timeout_sec: float | None,
        func: Callable,
        args: tuple | None = None,
        kwargs: dict | None = None,
    ) -> tuple[Any, str]:
        args = args or ()
        kwargs = kwargs or {}
        func_name = func.__name__

        try:
            out = func_timeout(timeout_sec, func, args, kwargs)
            return out, ""

        except FunctionTimedOut:
            msg = f"Calling `{func_name}` timed out after {timeout_sec} sec"
            logger.warning(msg)
            return None, msg

        except Exception as e:
            msg = f"Exception when calling `{func_name}`: {e}"
            logger.error(msg, exc_info=e)
            return None, msg
