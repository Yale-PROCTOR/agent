import argparse
import json
import re
import subprocess

from strands.tools import tool

from representation import CargoResultBase
from utils import getLogger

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


class Compile:
    def __init__(self, release: bool, timeout: int):
        self.release = release
        self.timeout = timeout

    def _process_rendered_lints(self, msg: str) -> str:
        pats = [
            r"^\s* = help:.*?(\n|$)",
            r"^\s* = note:.*?(\n|$)",
        ]
        new_msg = msg

        for pat in pats:
            new_msg = re.sub(pat, "", new_msg, flags=re.MULTILINE)

        return new_msg

    def _collect_lints(self, out_channel: str) -> dict:
        rendered_filename_pattern = re.compile(r"--> (.*):\d+:\d+")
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

            filename = "unknown"
            match = rendered_filename_pattern.search(rendered)
            if match:
                filename = match.group(1)

            logger.debug(
                f"dictionary:\n{dct}\n"
                f"> rendered:\n{rendered}\n"
                f"> filename: {filename}\n"
                f"> level: {level}\n"
                f"> code_dct: {code_dct}\n"
                f"> kind: {kind}\n"
            )

            info_dct = {
                "rendered": self._process_rendered_lints(rendered),
                "filename": filename,
            }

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

    def run_compile(
        self,
        release: bool = None,
        timeout: int = None,
    ) -> tuple[CargoResultBase, str]:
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
        release = release or self.release
        timeout = timeout or self.timeout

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
            res_base = self._collect_lints(res.stdout)
            error = ""

        except subprocess.CalledProcessError as e:
            logger.warning(f"Cargo build terminated with return code: {e.returncode}")
            res_base = self._collect_lints(e.stdout)
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occured during cargo build", exc_info=e)
            res_base = {}
            error = str(e)

        return CargoResultBase(res_base), error


class CompileTools:
    def __init__(self, release: bool, timeout: int, filename: str):
        self.compile = Compile(release, timeout)
        self.filename = filename
        self.res_file_base = None

    refresh_compile_lints_prompt = """\
    >> refresh_compile_lints <<

    - Use the `refresh_compile_lints` tool to find the remaining rustc warnings
    and errors that need to be resolved. The goal is to resolve all of them.

    - Most times, the rustc issues are the same reported using the clippy tools,
    because they both use `rustc` internally. Thus, there is no need to use the
    `refresh_compile_lints` excessively.

    - However, it is important in the end always to invoke the `refresh_compile_lints`
    one last time to verify that there are no other errors left."""

    view_compile_lints_prompt = """\
    >> view_compile_lints <<

    - Use the `view_compile_lints` tool to focus on specific category and see the
    actual warnings and errors.

    - Use the `offset` and `count` parameters to explore as many as possible.

    - Pay attention to the possible rustc error messages that might arise due
    to the proposed changes. The final code should be compiled successfully.

    - Use these only for the elements in `refresh_compile_lints`, not for the
    ones in `refresh_clippy_lints`."""

    @tool
    def refresh_compile_lints(self) -> tuple[str, str]:
        """
        Run cargo build on the current Rust project.

        Use this tool to check for remaining compilation warnings and errors.

        Note: To view specific lints use the `view_compile_lints`.

        Returns:
            A tuple of two strings:
                1) The total counts of rustc error messages.

                2) An optional error message indicating that the compile
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        res_base, err_base = self.compile.run_compile()
        res_file_base, err_fbase = res_base.convert_to_file_base().filter(
            [self.filename]
        )
        res_file_count, err_fcount = res_base.convert_to_file_count().filter(
            [self.filename]
        )

        self.res_file_base = res_file_base

        err = err_base
        if err_fcount:
            err += f" {err_base}"

        return res_file_count.format_readable(), err

    @tool
    def view_compile_lints(
        self,
        k0: str,
        k1: str,
        k2: str,
        offset: int = 0,
        count: int = 10,
    ) -> tuple[str, str]:
        """
        Filter and view the underlying `k0::k1::k2` lints.
        The k0, k1, k2 parameters do not contain the primary `filename` key.

        Parameters for rustc:
            - k0 = rustc
            - k1 = level
            - k2 = code

        You can limit the result starting from `offset` up to `count` elements.
        Use this tool to render specific lints and compilation errors.

        Note: To refresh the lints use the `refresh_compile_lints`.

        Returns:
            A tuple of two strings:
                1) The corresponding rustc error messages.
                The messages are numbered and tagged in the following format:
                    [filename][rustc][level][code]
                They also contain the specific file and lines that you can
                use to focus on the specific code fragments.

                2) An optional error message indicating that the compile
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        if not self.res_file_base:
            return "", "Nothing to view"

        flt_res_file_base, err = self.res_file_base.filter(
            [self.filename, k0, k1, k2],
            offset,
            count,
        )
        return flt_res_file_base.format_readable(), err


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
        "--format",
        default="readable",
        choices=("base", "count", "file_base", "file_count"),
        help="the output format when no error occurs",
    )

    parser.add_argument(
        "--raw",
        action="store_true",
        help="print the raw version of the output format when no error occurs",
    )

    parser.add_argument(
        "--filter_keys",
        nargs="+",
        help="dict keys in the order to be filtered",
    )

    parser.add_argument(
        "--filter_offset",
        type=int,
        default=0,
        help="specify the starting offset of the filter",
    )

    parser.add_argument(
        "--filter_count",
        type=int,
        default=0,
        help="specify the number of innermost filtered value (0 means no filter)",
    )

    parser.add_argument(
        "--timeout",
        default=300,
        help="timeout (sec) of the cargo invocation",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


if __name__ == "__main__":
    from os import chdir

    from representation import print_exit_on_error
    from utils import setLevel

    parser = get_parser()
    args = parser.parse_args()

    release = args.mode == "release"
    if args.debug:
        setLevel(logger, "DEBUG")

    compile = Compile(release, args.timeout)
    chdir(args.project_dir)

    res_common, err = compile.run_compile()
    print_exit_on_error(res_common, err)

    if args.format == "count":
        res_common = res_common.convert_to_count()

    elif args.format == "file_base":
        res_common = res_common.convert_to_file_base()

    elif args.format == "file_count":
        res_common = res_common.convert_to_file_count()

    if args.filter_keys:
        res_common, err = res_common.filter(
            args.filter_keys,
            args.filter_offset,
            args.filter_count,
        )
        print_exit_on_error(res_common, err)

    if args.raw:
        print(res_common.format_raw())
    else:
        print(res_common.format_readable())
