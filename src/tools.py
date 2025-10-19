from clippy import run_clippy
from utils import getLogger
from pathlib import Path
from os import getenv
import json


logger = getLogger(__name__)


def clippy_tool(
    manifest: str,
    lint_to_group_dct: dict,
    timeout: int = 120,
) -> tuple[dict, str]:
    """TODO"""
    return run_clippy(manifest, lint_to_group_dct, timeout)


if __name__ == "__main__":
    from sys import argv

    manifest = argv[1]

    json_dir = Path(getenv("CLIPPY_CONF_DIR", "."))
    lint_to_group_json = json_dir / "clippy_lint_to_group.json"
    with open(lint_to_group_json, "rt") as fd:
        lint_to_group_dct = json.load(fd)

    res = clippy_tool(manifest, lint_to_group_dct)
    logger.info(f"Clippy: {res}")
