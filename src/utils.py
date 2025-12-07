import logging
from pathlib import Path
from typing import Optional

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


def format_pair(pair: tuple) -> str:
    return str(pair).encode().decode("unicode-escape")


class TimeoutFunction:
    @staticmethod
    def call_for(
        timeout_sec: Optional[float],
        func: callable,
        args: tuple = None,
        kwargs: dict = None,
    ) -> tuple[any, str]:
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


def traverse_project(project_dir: Path) -> tuple[list[Path], list[Path]]:
    src_files = []
    src_dir = project_dir / "src"
    if src_dir.exists():
        for file in src_dir.iterdir():
            if file.name.endswith(".c") or file.name.endswith(".h"):
                src_files.append(file)

    include_files = []
    include_dir = project_dir / "include"
    if include_dir.exists():
        for file in include_dir.iterdir():
            if file.name.endswith(".h"):
                include_files.append(file)

    return src_files, include_files


def process_c_file(file: Path) -> str:
    content = remove_license(file.read_text())
    header = f"// file: {file.name}"
    return f"{header}\n\n{content}"


def remove_license(content: str) -> str:
    _initial_line = "// Copyright 2025 MIT Lincoln Laboratory"

    new_lines = []
    inside_copyright = False
    for line in content.splitlines():
        if line == _initial_line:
            inside_copyright = True

        elif inside_copyright:
            if not line.startswith("//"):
                # copyright ended
                inside_copyright = False
                new_lines.append(line)

        else:
            new_lines.append(line)

    return "\n".join(new_lines)


if __name__ == "__main__":
    from sys import argv

    src_files, include_files = traverse_project(Path(argv[1]))

    logger.info("Files in src")
    for file in src_files:
        logger.info(f">>> {file.name} <<<")
        logger.info(f"\n```c\n{process_c_file(file)}\n```")

    logger.info("Files in include")
    for file in include_files:
        logger.info(f">>> {file.name} <<<")
        logger.info(f"\n```c\n{process_c_file(file)}\n```")
