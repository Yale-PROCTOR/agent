import argparse
import json
import os
import subprocess

from utils import getLogger, setLevel

logger = getLogger(__name__)


def rustup_add_clippy(timeout: int = 300):
    try:
        subprocess.run(
            ["rustup", "component", "add", "clippy"],
            timeout=timeout,
            check=True,
            capture_output=True,
            text=True,
        )

    except Exception as e:
        logger.error("Exception occured during rustup add clippy", exc_info=e)
        logger.error(f"stdout: {e.stdout}")
        logger.error(f"stderr: {e.stderr}")


def format(dct: dict):
    res = ""
    idx = 1

    for key_0, dict_0 in dct.items():
        for key_1, dict_1 in dict_0.items():
            for key_2, list_2 in dict_1.items():
                for dict_3 in list_2:
                    content = dict_3["rendered"]
                    res += f"{idx}) [{key_0}][{key_1}][{key_2}]\n{content}\n\n"
                    idx += 1

    return res


def run_clippy(
    lint_to_group_dct: dict,
    timeout: int = 300,
    fix: bool = False,
) -> tuple[dict[str, dict[str, dict[str, list[dict[str, any]]]]], str]:
    """
    Runs clippy in the current directory, which needs to be a Rust project.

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

    def collect_lints(out_channel: str) -> dict:
        rustc_msgs = {}
        clippy_msgs = {}

        for line in out_channel.split("\n"):
            if not line.startswith("{"):
                continue

            dct = json.loads(line)

            if dct["reason"] != "compiler-message":
                logger.debug(f"Other:\n{dct}\n")
                continue

            msg = dct.get("message") or {}
            rendered = msg.get("rendered").strip() or "nothing"
            level = msg.get("level") or "unknown"
            code_dct = msg.get("code") or {}
            kind = code_dct.get("code") or "unknown"

            logger.debug(
                f"message:\n{dct}\n"
                f"> rendered:\n{rendered}\n"
                f"> level: {level}\n"
                f"> code_dct: {code_dct}\n"
                f"> kind: {kind}\n"
            )

            info_dct = {"rendered": rendered}

            if kind.startswith("clippy::"):
                lint = kind.removeprefix("clippy::")
                group = lint_to_group_dct.get(lint, "unknown")

                clippy_msgs.setdefault(group, {})
                clippy_msgs[group].setdefault(lint, [])

                msg_list = clippy_msgs[group][lint]
                if info_dct not in msg_list:
                    msg_list.append(info_dct)

            # skip one-line errors/warnings
            elif rendered.count("\n") == 0:
                logger.debug(f"Skipping: {rendered}")
                continue

            else:
                rustc_msgs.setdefault(level, {})
                rustc_msgs[level].setdefault(kind, [])

                msg_list = rustc_msgs[level][kind]
                if info_dct not in msg_list:
                    msg_list.append(info_dct)

        ret = {}
        if rustc_msgs:
            ret["rustc"] = rustc_msgs

        if clippy_msgs:
            ret["clippy"] = clippy_msgs

        return ret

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
        return collect_lints(res.stdout), ""

    except subprocess.CalledProcessError as e:
        logger.warning(f"Clippy terminated with return code: {e.returncode}")
        return collect_lints(e.stdout), str(e.stderr.strip())

    except Exception as e:
        logger.error("Exception occured during clippy", exc_info=e)
        return collect_lints(e.stdout), str(e)


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--project_dir",
        required=True,
        type=str,
        help="the directory of the Rust project",
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        help="use clippy fix",
    )

    json_dir = os.getenv("CLIPPY_CONF_DIR", ".")
    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=str,
        default=f"{json_dir}/clippy_lint_to_group.json",
        help="the json file with lint to group mappings",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


if __name__ == "__main__":
    from os import chdir

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    with open(args.clippy_lint_to_group_json) as fd:
        lint_to_group_dct = json.load(fd)

    chdir(args.project_dir)
    rustup_add_clippy()

    dct, error = run_clippy(
        lint_to_group_dct=lint_to_group_dct,
        fix=args.fix,
    )

    logger.info(f"\ndct:\n{format(dct)}\nerror:\n{error}")
