from utils import getLogger
import subprocess
import argparse
import json
import os

logger = getLogger(__name__)


def format(dct: dict):
    res = ""
    idx = 1

    for key_0, dict_0 in dct.items():
        for key_1, dict_1 in dict_0.items():
            for key_2, list_2 in dict_1.items():
                for dict_3 in list_2:
                    content = dict_3["rendered"]
                    res += f"{idx}) [{key_0}][{key_1}][{key_2}]\n{content}\n"
                    idx += 1

    return res


def run_clippy(
    manifest: str,
    lint_to_group_dct: dict,
    timeout: int = 120,
    fix: bool = False,
) -> tuple[dict[str, dict[str, dict[str, list[dict[str, any]]]]], str]:
    """
    Returns a tuple of a dictionary and an error message.
    The dictionary is of the format:
    {
        "rustc": {
            "level": {
                "code": [{}, ...],
            }
        },
        "clippy": {
            "group": {
                "lint": [{}, ...},
            }
        }
    }
    """

    rustc_msgs = {}
    clippy_msgs = {}

    clippy_lint_args = (
        ("-D", "correctness"),
        ("-W", "suspicious"),
        ("-W", "complexity"),
        ("-W", "perf"),
        ("-W", "style"),
    )

    args = [
        "cargo",
        "clippy",
        "--message-format",
        "json",
        "--manifest-path",
        manifest,
        *(["--fix", "--allow-no-vcs", "--allow-dirty"] if fix else []),
        "--",
        "-A",
        "clippy::all",
    ]
    for flag, name in clippy_lint_args:
        args.extend([flag, f"clippy::{name}"])

    try:
        res = subprocess.run(
            args,
            timeout=timeout,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception as e:
        logger.error(f"stdout during clippy:\n{e.stdout}")
        logger.error(f"stderr during clippy:\n{e.stderr}")
        logger.error("Exception occured during clippy", exc_info=e)
        return {}, str(e)

    for line in res.stdout.split("\n"):
        if not line.startswith("{"):
            continue

        dct = json.loads(line)

        if dct["reason"] != "compiler-message":
            logger.debug(f"Other: {dct}\n")
            continue

        msg = dct.get("message", {})
        if not msg:
            continue
        logger.debug(f"\nmessage: {dct}\n")

        rendered = msg.get("rendered", "")
        logger.debug(f"\n> rendered: {rendered}\n")

        level = msg.get("level", "")
        logger.debug(f"\n> level: {level}\n")

        code_dct = msg.get("code", {})
        if not code_dct:
            continue

        logger.debug(f"\n> code_dict: {code_dct}\n")
        kind = code_dct.get("code", "")

        info_dct = {"rendered": rendered}

        if kind.startswith("clippy::"):
            lint = kind.removeprefix("clippy::")
            group = lint_to_group_dct[lint]

            clippy_msgs.setdefault(group, {})
            clippy_msgs[group].setdefault(lint, [])
            clippy_msgs[group][lint].append(info_dct)

        else:
            rustc_msgs.setdefault(level, {})
            rustc_msgs[level].setdefault(kind, [])
            rustc_msgs[level][kind].append(info_dct)

    ret = {}
    if rustc_msgs:
        ret["rustc"] = rustc_msgs

    if clippy_msgs:
        ret["clippy"] = clippy_msgs

    return ret, ""


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--manifest",
        required=True,
        type=str,
        default="/tmp/src/Cargo.toml",
        help="the Cargo.toml file of the project",
    )

    json_dir = os.getenv("CLIPPY_CONF_DIR", ".")
    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=str,
        default=f"{json_dir}/clippy_lint_to_group.json",
        help="the json file with lint to group mappings",
    )

    return parser


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    with open(args.clippy_lint_to_group_json) as fd:
        lint_to_group_dct = json.load(fd)

    dct, error = run_clippy(args.manifest, lint_to_group_dct)
    if error:
        logger.error(error)
    else:
        logger.info("\n" + format(dct))
