import argparse
import json
import subprocess

from strands.tools import tool

from utils import format_pair, getLogger, setLevel

logger = getLogger(__name__)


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

    return res.encode().decode("unicode-escape")


def run_compile(
    release: bool = True,
    timeout: int = 300,
) -> tuple[dict[str, dict[str, dict[str, list[dict[str, any]]]]], str]:
    """
    Runs cargo build in the current directory, which needs to be a Rust project.

    Returns a tuple of a dictionary and an error message.
    The dictionary is of the format:
    {
        "rustc": {
            "level": {
                "code": [{}, ...],
            }
        },
    }
    """

    def collect_lints(out_channel: str) -> dict:
        rustc_msgs = {}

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

            # skip one-line errors/warnings
            if rendered.count("\n") == 0:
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

        return ret

    args = [
        "cargo",
        "build",
        "--message-format",
        "json",
        *(["--release"] if release else []),
    ]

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
        logger.warning(f"Cargo build terminated with return code: {e.returncode}")
        return collect_lints(e.stdout), str(e.stderr.strip())

    except Exception as e:
        logger.error("Exception occured during cargo build", exc_info=e)
        return {}, str(e)


def create_compile_tool(
    release: bool,
    timeout: int,
):
    @tool
    def compile_tool() -> tuple[str, str]:
        """
        Run cargo build on the current Rust project.

        Use this tool to check for remaining compilation errors.

        Returns:
            A tuple of two strings:
                1) A string with all the rustc error messages.
                The messages are numbered and tagged in the following format:
                    [rustc][level][code]
                They also contain the specific file and lines that you can
                use to focus on the specific code fragments.

                2) An optional error message indicating that the cargo build
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        dct, err = run_compile(release, timeout)
        return format(dct), err

    return compile_tool


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options] project_dir",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "project_dir",
        type=str,
        help="the directory of the Rust project",
    )

    parser.add_argument(
        "--mode",
        choices=("debug", "release"),
        default="release",
        help="use --release flag",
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

    release = args.mode == "release"
    if args.debug:
        setLevel(logger, "DEBUG")

    chdir(args.project_dir)

    dct, err = run_compile(release)

    pair = (format(dct), err)
    print(format_pair(pair))
