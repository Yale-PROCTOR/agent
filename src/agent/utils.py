import logging
import sys
from contextlib import contextmanager
from typing import Any, TextIO

_default_logging_format = "%(asctime)s [%(levelname)s] (%(process)d): %(message)s"
_empty_logging_format = "%(message)s"

_root_sh = logging.StreamHandler(sys.stderr)
_root_sh.set_name("root")

_common_sh = logging.StreamHandler(sys.stderr)
_common_sh.set_name("common")


def getLogger(
    name: str,
    format: str = _default_logging_format,
    empty_format: bool = False,
    level: str = "INFO",
    is_root: bool = False,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)

    sh = _root_sh if is_root else _common_sh
    sh.setLevel(level)
    formatter = logging.Formatter(_empty_logging_format if empty_format else format)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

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


@contextmanager
def redirectStream(
    new_out_stream: TextIO | Any,
    new_err_stream: TextIO | Any,
    is_root: bool = False,
):
    sh = _root_sh if is_root else _common_sh
    orig_sys_out = sys.stdout
    orig_sys_err = sys.stderr

    new_sys_out = new_out_stream or orig_sys_out
    new_sys_err = new_err_stream or orig_sys_err

    try:
        sys.stdout = new_sys_out
        sys.stderr = new_sys_err
        old_sh_stream = sh.setStream(new_sys_err)
        yield

    finally:
        sys.stdout = orig_sys_out
        sys.stderr = orig_sys_err
        if old_sh_stream:
            sh.setStream(old_sh_stream)
