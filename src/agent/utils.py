import logging
import sys
from contextlib import contextmanager
from typing import Any, TextIO
from warnings import filterwarnings

_default_logging_format = (
    "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | "
    "%(processName)s | %(message)s"
)
_empty_logging_format = "%(message)s"

# the handler of main has a separate one
_main_sh = logging.StreamHandler(sys.stderr)
_main_sh.set_name("main")

_common_sh = logging.StreamHandler(sys.stderr)
_common_sh.set_name("common")

filterwarnings("ignore", message="Cost calculation failed")


def getLogger(
    name: str,
    format: str = _default_logging_format,
    empty_format: bool = False,
    level: str = "INFO",
    is_main: bool = False,
) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    sh = _main_sh if is_main else _common_sh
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


def setLevelOH(level: str):
    from rich.logging import RichHandler

    root_logger = logging.root
    if root_logger.hasHandlers():
        handler = logging.root.handlers[0]
        if isinstance(handler, RichHandler):
            handler.setLevel(level)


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
    is_main: bool = False,
):
    from rich.logging import RichHandler

    sh = _main_sh if is_main else _common_sh
    old_sh_stream = None
    redirect_sh_stream = isinstance(sh, logging.StreamHandler)

    # openhands uses the root logger
    root_logger = logging.root
    old_root_sh_stream = None
    orig_root_sh: RichHandler | None = None
    if root_logger.hasHandlers():
        handler = logging.root.handlers[0]
        if isinstance(handler, RichHandler):
            orig_root_sh = handler

    orig_sys_out = sys.stdout
    orig_sys_err = sys.stderr

    new_sys_out = new_out_stream or orig_sys_out
    new_sys_err = new_err_stream or orig_sys_err

    try:
        sys.stdout = new_sys_out
        sys.stderr = new_sys_err
        if redirect_sh_stream:
            old_sh_stream = sh.setStream(new_sys_err)

            if orig_root_sh:
                old_root_sh_stream = orig_root_sh.console.file
                orig_root_sh.console.file = new_out_stream
        yield

    finally:
        sys.stdout = orig_sys_out
        sys.stderr = orig_sys_err
        if redirect_sh_stream:
            if old_sh_stream:
                sh.setStream(old_sh_stream)

            if old_root_sh_stream and orig_root_sh:
                orig_root_sh.console.file = old_root_sh_stream
