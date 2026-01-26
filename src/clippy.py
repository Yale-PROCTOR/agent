import argparse
import json
import os
import re
import subprocess
from collections.abc import Iterable
from itertools import islice

from strands.tools import tool

from utils import format_pair, getLogger, setLevel

logger = getLogger(__name__)


def rustup_add_clippy(timeout: int = 300):
    """
    Runs the command to add clippy according to the current project if necessary.
    """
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


def format_readable(dct: dict) -> str:
    """
    Formats a dictionary to a readable format based only on lints and errors.
    """
    res = ""
    idx = 1

    for key_0, dict_0 in dct.items():
        if key_0 == "cyclomatic_complexity_counts":
            continue

        for key_1, dict_1 in dict_0.items():
            for key_2, list_2 in dict_1.items():
                for dict_3 in list_2:
                    content = dict_3["rendered"]
                    res += f"{idx}) [{key_0}][{key_1}][{key_2}]\n{content}\n\n"
                    idx += 1

    return res.encode().decode("unicode-escape")


def to_file_dict(dct: dict) -> dict:
    """
    Converts a dictionary from raw format to file format.
    The new dictionary groups lints by filename:
    {
        filename: {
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
        }
    }
    """
    res_dct = {}

    for key_0, dict_0 in dct.items():
        if key_0 == "cyclomatic_complexity_counts":
            continue

        for key_1, dict_1 in dict_0.items():
            for key_2, dict_list_2 in dict_1.items():
                for dct in dict_list_2:
                    filename = dct.get("filename", "unknown")
                    res_dct.setdefault(filename, {})
                    res_dct[filename].setdefault(key_0, {})
                    res_dct[filename][key_0].setdefault(key_1, {})
                    res_dct[filename][key_0][key_1].setdefault(key_2, [])

                    res_dct[filename][key_0][key_1][key_2].append(dct)

    return res_dct


def to_count_dict(dct: dict) -> dict:
    """
    Converts a dictionary from raw format to count format.
    The new dictionary contains number of lints encountered without details.
    """
    res_dct = {}

    for key_0, dict_0 in dct.items():
        if key_0 == "cyclomatic_complexity_counts":
            res_dct[key_0] = dict(dict_0)
            continue

        res_dct.setdefault(key_0, {})

        for key_1, dict_1 in dict_0.items():
            res_dct[key_0].setdefault(key_1, [0, {}])

            for key_2, list_2 in dict_1.items():
                cnt_2 = len(list_2)
                res_dct[key_0][key_1][0] += cnt_2
                res_dct[key_0][key_1][1].setdefault(key_2, cnt_2)

    return res_dct


def filter_dict(
    dct: dict,
    keys: list[str],
    offset: int = 0,
    count: int = 0,
) -> tuple[dict, str]:
    """
    Filters the raw dictionary based on the ordering of the provided keys.
    If `count > 0` then only `count` elements are returned from the innermost value
    starting from the element at `offset`.

    Returns the new dictionary and an optional error message.
    If the keys are incompatible, an empty dictionary is returned with the
    corresponding error message.
    """
    if not dct:
        return dct, ""

    out_dct = {}

    dct_ptr = dct
    out_dct_ptr = out_dct

    key_len = len(keys)
    for idx, key in enumerate(keys):
        if key not in dct_ptr:
            return {}, f"Incompatible key in the provided order: {key}"

        value = {}
        if idx == key_len - 1:
            value = dct_ptr[key]
            if isinstance(value, Iterable) and count > 0:
                start = min(len(value), max(0, offset))
                slice_len = max(0, count)
                value = list(islice(value, start, slice_len))

        out_dct_ptr[key] = value

        dct_ptr = dct_ptr[key]
        out_dct_ptr = out_dct_ptr[key]

    return out_dct, ""


def run_clippy(
    lint_to_group_dct: dict,
    timeout: int,
    fix: bool = False,
    ccc_counts: bool = False,
) -> tuple[dict, str]:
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
                "lint": [{}, ...],
            }
        },
        [optional] "cyclomatic_complexity_counts": {
            complexity: count
        }
    }
    """

    def process_rendered(msg: str) -> str:
        pats = [
            r"^\s* = help:.*?(\n|$)",
            r"^\s* = note:.*?(\n|$)",
        ]
        new_msg = msg

        for pat in pats:
            new_msg = re.sub(pat, "", new_msg, flags=re.MULTILINE)

        return new_msg

    def collect_lints(out_channel: str) -> dict:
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
            rendered = msg.get("rendered").strip() or "nothing"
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

            info_dct = {"rendered": process_rendered(rendered), "filename": filename}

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
        return {}, str(e)


class ClippyTools:
    def __init__(self, lint_to_group_dct: dict, timeout: int):
        self.lint_to_group_dct = lint_to_group_dct
        self.timeout = timeout
        self.dct = {}

    @tool
    def refresh_clippy_lints_tool(self) -> tuple[str, str]:
        """
        Run clippy on the current Rust project.

        Use this tool to check for remaining lints and compilation errors.

        By default, clippy uses the Rust compiler to compile the project,
        which means that rustc errors are included in the output as well.

        Note: To view specific lints use the `view_clippy_lints_tool`.

        Returns:
            A tuple of two strings:
                1) The total counts of rustc error messages and clippy lints.

                2) An optional error message indicating that the clippy
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        dct, err = run_clippy(self.lint_to_group_dct, self.timeout)
        if not err:
            self.dct = dct

        return json.dumps(to_count_dict(dct), indent=2), err

    @tool
    def view_clippy_lints_tool(
        self,
        k0: str,
        k1: str,
        k2: str,
        offset: int = 0,
        count: int = 10,
    ) -> tuple[str, str]:
        """
        Filter and view the underlying `k0::k1::k2` lints.

        You can limit the result starting from `offset` up to `count` elements.
        Use this tool to render specific lints and compilation errors.

        Note: To refresh the lints use the `refresh_clippy_lints_tool`.

        Returns:
            A tuple of two strings:
                1) The corresponding rustc error messages and clippy lints.
                The messages are numbered and tagged in the following format:
                    - for rustc:  [rustc][level][code]
                    - for clippy: [clippy][group][lint]
                They also contain the specific file and lines that you can
                use to focus on the specific code fragments.

                2) An optional error message indicating that the clippy
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        fdct, err = filter_dict(self.dct, [k0, k1, k2], offset, count)
        return format_readable(fdct), err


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

    json_dir = os.getenv("CLIPPY_CONF_DIR", ".")
    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=str,
        default=f"{json_dir}/clippy_lint_to_group.json",
        help="the json file with lint to group mappings",
    )

    parser.add_argument(
        "--format",
        default="readable",
        choices=("readable", "count", "file", "raw"),
        help="the output format when no error occurs",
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
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


if __name__ == "__main__":
    from os import chdir

    def handle_err(dct, err):
        if err:
            pair = (format_readable(dct), err)
            print(format_pair(pair))
            exit(1)

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    with open(args.clippy_lint_to_group_json) as fd:
        lint_to_group_dct = json.load(fd)

    chdir(args.project_dir)
    rustup_add_clippy()

    dct, err = run_clippy(lint_to_group_dct, args.timeout, args.fix, args.include_ccc)
    handle_err(dct, err)

    if args.filter_keys:
        dct, err = filter_dict(
            dct, args.filter_keys, args.filter_offset, args.filter_count
        )
        handle_err(dct, err)

    if args.format == "readable":
        print(format_readable(dct))

    elif args.format == "count":
        print(json.dumps(to_count_dict(dct), indent=2))

    elif args.format == "file":
        print(json.dumps(to_file_dict(dct), indent=2))

    elif args.format == "raw":
        print(json.dumps(dct, indent=2))

    else:
        print(f"Unknown format: {args.format}")
