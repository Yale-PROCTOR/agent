import logging
import os
import shutil
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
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
def redirect_streams(path: Path) -> Iterator[None]:
    """Point process stdout, stderr, and logging handlers at `path` until block ends."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = os.dup(1), os.dup(2)
    saved_streams = sys.stdout, sys.stderr

    old_main_stream = _main_sh.stream
    old_common_stream = _common_sh.stream

    orig_root_sh = None
    old_root_sh_stream = None
    try:
        from rich.logging import RichHandler

        root_logger = logging.root
        if root_logger.hasHandlers():
            handler = root_logger.handlers[0]
            if isinstance(handler, RichHandler):
                orig_root_sh = handler
                old_root_sh_stream = orig_root_sh.console.file
    except ImportError:
        pass

    with path.open("a", encoding="utf-8", buffering=1) as sink:
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            sys.stdout = sys.stderr = sink
            _main_sh.setStream(sink)
            _common_sh.setStream(sink)
            if orig_root_sh is not None:
                orig_root_sh.console.file = sink
            yield
        finally:
            sys.stdout, sys.stderr = saved_streams
            _main_sh.setStream(old_main_stream)
            _common_sh.setStream(old_common_stream)
            if orig_root_sh is not None and old_root_sh_stream is not None:
                orig_root_sh.console.file = old_root_sh_stream
            sink.flush()
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])


redirectStream = redirect_streams


def empty_directory(path: Path, preserve: Iterable[Path] | None = None) -> None:
    """Empty the contents of `path` without deleting `path` itself."""
    if not path.exists():
        return

    preserved_pairs = (
        [(p.resolve(), p.absolute()) for p in preserve if p is not None]
        if preserve
        else []
    )

    path_resolved = path.resolve()
    path_abs = path.absolute()
    if any(
        p_res == path_resolved or p_abs == path_abs for p_res, p_abs in preserved_pairs
    ):
        return

    for item in path.iterdir():
        item_resolved = item.resolve()
        item_abs = item.absolute()

        if any(
            p_res == item_resolved
            or p_abs == item_abs
            or item_resolved.is_relative_to(p_res)
            or item_abs.is_relative_to(p_abs)
            for p_res, p_abs in preserved_pairs
        ):
            continue

        if item.is_dir() and not item.is_symlink():
            if any(
                p_res.is_relative_to(item_resolved) or p_abs.is_relative_to(item_abs)
                for p_res, p_abs in preserved_pairs
            ):
                empty_directory(item, preserve=preserve)
                continue
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)
