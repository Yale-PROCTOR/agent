import argparse
import json
import re
import subprocess
from pathlib import Path

from strands.tools import tool

from agent.clippy_lint_map import ClippyLintMap
from agent.representation import CargoResultBase
from agent.utils import getLogger

logger = getLogger(__name__)


class Clippy:
    def __init__(self, lint_to_group_dct: dict, timeout: float):
        self.lint_to_group_dct = lint_to_group_dct
        self.timeout = timeout

    def rustup_add_clippy(self, timeout: float | None = None):
        """
        Runs the command to add clippy according to the current project if necessary.
        """
        timeout = timeout or self.timeout

        try:
            subprocess.run(
                ["rustup", "component", "add", "clippy"],
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
            )

        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.error("Exception occured during rustup add clippy", exc_info=e)
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")

    def _process_rendered_lints(self, msg: str) -> str:
        pats = [
            r"^\s*= help:.*?(\n|$)",
            r"^\s*= note:.*?(\n|$)",
        ]
        new_msg = msg

        for pat in pats:
            new_msg = re.sub(pat, "", new_msg, flags=re.MULTILINE)

        return new_msg.strip()

    def _collect_lints(
        self,
        out_channel: str,
        lint_to_group_dct: dict,
    ) -> dict:
        rendered_filename_pattern = re.compile(r"--> (.*):\d+:\d+")
        cog_comp_pattern = re.compile(
            r"^the function has a cognitive complexity of \((\d+)/0\)$"
        )
        cog_counts = {}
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
            rendered = (msg.get("rendered") or "nothing").strip()
            level = msg.get("level") or "unknown"
            code_dct = msg.get("code") or {}
            kind = code_dct.get("code") or "unknown"

            filename = "unknown"
            match = rendered_filename_pattern.search(rendered)
            if match:
                filename = match.group(1)

            logger.debug(
                f"dictionary:\n{json.dumps(dct, indent=2)}\n"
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

            if kind == "clippy::cognitive_complexity":
                printed_msg = msg.get("message") or ""
                match = cog_comp_pattern.match(printed_msg)
                if match:
                    cog_value = int(match.group(1))
                    cog_counts.setdefault(cog_value, 0)
                    cog_counts[cog_value] += 1

            elif kind.startswith("clippy::"):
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

        if cog_counts:
            ret["cyclomatic_complexity_counts"] = cog_counts

        return ret

    def run_clippy(
        self,
        lint_to_group_dct: dict | None = None,
        timeout: float | None = None,
        fix: bool = False,
        ccc_counts: bool = False,
        dump_cargo_logs: Path | None = None,
    ) -> tuple[CargoResultBase, str]:
        """
        Runs clippy in the current directory, which needs to be a Rust project.

        Returns a tuple of a ClippyResultBase and an error message.
        The internal dictionary is of the format:
        {
            "rustc": {
                "level": {
                    "code": [{}, ...],
                }
            },
            "clippy": {
                "group": {
                    "lint": [{}, ...],
                }
            },
            [optional] "cyclomatic_complexity_counts": {
                complexity: count
            }
        }
        """

        lint_to_group_dct = lint_to_group_dct or self.lint_to_group_dct
        timeout = timeout or self.timeout

        clippy_lint_args = [
            ("-D", "correctness"),
            ("-W", "suspicious"),
            ("-W", "complexity"),
            ("-W", "perf"),
            ("-W", "style"),
        ]

        if ccc_counts:
            clippy_lint_args.append(("-W", "cognitive_complexity"))

        args = [
            "cargo",
            "clippy",
            "--message-format",
            "json",
            "--workspace",
            "--all-targets",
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
            if dump_cargo_logs:
                logger.info(f"Dumping cargo logs to {dump_cargo_logs}")
                dump_cargo_logs.write_text(res.stdout)

            res_base = self._collect_lints(res.stdout, lint_to_group_dct)
            error = ""

        except subprocess.CalledProcessError as e:
            if dump_cargo_logs:
                logger.info(f"Dumping cargo logs to {dump_cargo_logs}")
                dump_cargo_logs.write_text(e.stdout)

            logger.warning(f"Clippy terminated with return code: {e.returncode}")
            res_base = self._collect_lints(e.stdout, lint_to_group_dct)
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occured during clippy", exc_info=e)
            res_base = {}
            error = str(e)

        return CargoResultBase(res_base), error


class ClippyTools:
    def __init__(self, lint_to_group_dct: dict, timeout: float, filename: str):
        self.clippy = Clippy(lint_to_group_dct, timeout)
        self.filename = filename
        self.res_file_base = None

    refresh_clippy_lints_prompt = """\
    >> refresh_clippy_lints <<

    - Use the `refresh_clippy_lints` tool in order to find the remaining lints that
    need to be resolved. The goal is to resolve all of them.

    - In the end, always invoke the `refresh_clippy_lints` one last time, in order
    to verify that there are no other errors or lints left to be resolved.
    This tool is **always right**, and you **must** follow its output. If it finds
    lints and errors, then these exist and should be resolved."""

    view_clippy_lints_prompt = """\
    >> view_clippy_lints <<

    - Use the `view_clippy_lints` tool to focus on specific category and see the
    actual lints.

    - Use the `offset` and `count` parameters to explore as many lints as possible.

    - Pay attention to the possible rustc error messages
    that might arise due to the proposed changes. The final code should
    be compiled successfully.

    - Use these only for the elements in `refresh_clippy_lints`, not for the
    ones in `refresh_compile_lints`."""

    @tool
    def refresh_clippy_lints(self) -> tuple[str, str]:
        """
        Run clippy on the current Rust project.

        Use this tool to check for remaining lints and compilation errors.

        By default, clippy uses the Rust compiler to compile the project,
        which means that rustc errors are included in the output as well.

        Note: To view specific lints use the `view_clippy_lints`.

        Returns:
            A tuple of two strings:
                1) The total counts of rustc error messages and clippy lints.

                2) An optional error message indicating that the clippy
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        res_base, err_base = self.clippy.run_clippy()

        flt_keys = [self.filename]
        res_file_base, _ = res_base.convert_to_file_base().filter(flt_keys)
        res_file_count, err_fcount = res_base.convert_to_file_count().filter(flt_keys)

        self.res_file_base = res_file_base

        err = err_base
        if err_fcount:
            err += f" {err_base}"

        return res_file_count.format_readable(), err

    @tool
    def view_clippy_lints(
        self,
        k0: str,
        k1: str,
        k2: str,
        offset: int = 0,
        count: int = 10,
    ) -> tuple[str, str]:
        """
        Filter and view the underlying `k0::k1:k2` lints.
        The k0, k1, k2 parameters do not contain the primary `filename` key.

        Parameters for rustc:
            - k0 = rustc
            - k1 = level
            - k2 = code

        Parameters for clippy:
            - k0 = clippy
            - k1 = group
            - k2 = lint

        You can limit the result starting from `offset` up to `count` elements.
        Use this tool to render specific lints and compilation errors.

        Note: To refresh the lints use the `refresh_clippy_lints`.

        Returns:
            A tuple of two strings:
                1) The corresponding rustc error messages and clippy lints.
                The messages are numbered and tagged in the following format:
                    - for rustc:  [filename][rustc][level][code]
                    - for clippy: [filename][clippy][group][lint]
                They also contain the specific file and lines that you can
                use to focus on the specific code fragments.

                2) An optional error message indicating that the clippy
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
        "--fix",
        action="store_true",
        help="use clippy fix",
    )

    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=Path,
        default=ClippyLintMap.LINT_TO_GROUP_FILE,
        help="the json file with lint to group mappings",
    )

    parser.add_argument(
        "--format",
        default="base",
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
        help="timeout (sec) of the clippy invocation",
    )

    parser.add_argument(
        "--include_ccc",
        action="store_true",
        help="include cyclomatic_complexity_counts",
    )

    parser.add_argument(
        "--dump_cargo_logs",
        type=Path,
        default=None,
        help="path to dump the raw cargo logs",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


def main():
    from os import chdir

    from agent.representation import print_exit_on_error
    from agent.utils import setLevel

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    dump_cargo_logs = args.dump_cargo_logs
    if dump_cargo_logs:
        dump_cargo_logs = dump_cargo_logs.resolve()

    clippy_lint_map = ClippyLintMap(lint_to_group_file=args.clippy_lint_to_group_json)
    lint_to_group_dct = clippy_lint_map.load_lint_to_group()

    clippy = Clippy(lint_to_group_dct, args.timeout)

    chdir(args.project_dir)
    clippy.rustup_add_clippy()

    res_common, err = clippy.run_clippy(
        fix=args.fix,
        ccc_counts=args.include_ccc,
        dump_cargo_logs=dump_cargo_logs,
    )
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


if __name__ == "__main__":
    main()
