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


class ClippyResultCommon:
    def __init__(self, res_dct: dict):
        self.res_dct = res_dct

    def is_empty(self) -> bool:
        return not self.res_dct

    def format_readable(self, prefix: str = "") -> str:
        raise NotImplementedError()

    def format_raw(self) -> str:
        return json.dumps(self.res_dct, indent=2)

    def filter(
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple["ClippyResultCommon", str]:
        raise NotImplementedError()

    def _filter_dct(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[dict, str]:
        """
        Filters the own dictionary based on the ordering of the provided keys.
        If `count > 0` then only `count` elements are returned from the innermost value
        starting from the element at `offset`.

        Returns the new dictionary and an optional error message.
        If the keys are incompatible, an empty dictionary is returned with the
        corresponding error message.
        """
        if not self.res_dct:
            return self.res_dct, ""

        out_dct = {}

        dct_ptr = self.res_dct
        out_dct_ptr = out_dct

        key_len = len(keys)
        for idx, key in enumerate(keys):
            if key not in dct_ptr:
                return {}, f"Incompatible key in the provided order: {key}"

            values = {}
            if idx == key_len - 1:
                values = dct_ptr[key]
                if isinstance(values, Iterable) and count > 0:
                    start = min(len(values), max(0, offset))
                    slice_len = max(0, count)

                    if isinstance(values, dict):
                        values = dict(islice(values.items(), start, slice_len))
                        logger.info("Values is dict")
                    elif isinstance(values, list):
                        values = list(islice(values, start, slice_len))
                        logger.info("Values is list")

            out_dct_ptr[key] = values

            dct_ptr = dct_ptr[key]
            out_dct_ptr = out_dct_ptr[key]

        return out_dct, ""


class ClippyResultBase(ClippyResultCommon):
    def __init__(self, base_dct: dict):
        super().__init__(base_dct)
        self.res_count = None
        self.res_file = None

    def convert_to_count(self) -> "ClippyResultCount":
        # use cached version
        if self.res_count is None:
            self.res_count = ClippyResultCount.from_res_base(self)

        return self.res_count

    def convert_to_file(self, format: str) -> "ClippyResultFile":
        # use cached version
        if self.res_file is None:
            self.res_file = ClippyResultFile.from_res_base(self, format)

        return self.res_file

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple["ClippyResultBase", str]:
        logger.info(f"Before filter: {json.dumps(self.res_dct, indent=2)}")
        new_res_dct, err = self._filter_dct(keys, offset, count)
        logger.info(f"After filter: {json.dumps(new_res_dct, indent=2)}")
        return ClippyResultBase(new_res_dct), err

    def format_readable(self, prefix: str = "") -> str:
        """
        Formats a dictionary to a readable format based only on lints and errors.
        """
        res = ""
        idx = 1

        for key_0, dict_0 in self.res_dct.items():
            if key_0 == "cyclomatic_complexity_counts":
                continue

            for key_1, dict_1 in dict_0.items():
                for key_2, list_2 in dict_1.items():
                    for dict_3 in list_2:
                        content = dict_3["rendered"]
                        res += (
                            f"{idx}) {prefix}[{key_0}][{key_1}][{key_2}]\n{content}\n\n"
                        )
                        idx += 1

        return res.encode().decode("unicode-escape")


class ClippyResultCount(ClippyResultCommon):
    def __init__(self, count_dct: dict):
        super().__init__(count_dct)

    @staticmethod
    def from_res_base(res_base: "ClippyResultBase") -> "ClippyResultCount":
        count_dct = ClippyResultCount._to_count_dct(res_base.res_dct)
        return ClippyResultCount(count_dct)

    @staticmethod
    def _to_count_dct(base_dct: dict) -> dict:
        """
        Converts the dictionary from base format to count format.
        The new dictionary contains number of lints encountered without details:
        {
            "rustc": {
                "level": {
                    "code": occurence_count,
                }
            },
            "clippy": {
                "group": {
                    "lint": occurence_count,
                }
            },
        }
        """
        res_dct = {}

        for key_0, dict_0 in base_dct.items():
            if key_0 == "cyclomatic_complexity_counts":
                res_dct[key_0] = dict(dict_0)
                continue

            res_dct.setdefault(key_0, {})

            for key_1, dict_1 in dict_0.items():
                res_dct[key_0].setdefault(key_1, {})

                for key_2, list_2 in dict_1.items():
                    cnt_2 = len(list_2)
                    res_dct[key_0][key_1].setdefault(key_2, cnt_2)

        return res_dct

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple["ClippyResultCount", str]:
        new_count_dct, err = self._filter_dct(keys, offset, count)
        return ClippyResultCount(new_count_dct), err

    def format_readable(self, prefix: str = "") -> str:
        dct = self.res_dct
        target_str = " : "

        if target_str in prefix:
            pre_key, pre_val = prefix.split(target_str)
            dct = {
                pre_key.strip(): pre_val.strip(),
                **self.res_dct,
            }

        return json.dumps(dct, indent=2)


class ClippyResultFile(ClippyResultCommon):
    def __init__(self, file_dct: dict, format: str):
        super().__init__(file_dct)
        self.format = format

        if format not in ["file_base", "file_count"]:
            raise ValueError(f"Invalid file format: {format}")

        self.proc_res_dct = {}
        for filename, base_dct in self.res_dct.items():
            prefix = f"[{filename}]"
            inner_res = ClippyResultBase(base_dct)

            if format == "file_count":
                prefix = f"filename : {filename}"
                inner_res = inner_res.convert_to_count()

            self.prefix = prefix
            self.proc_res_dct[filename] = inner_res.res_dct

    @staticmethod
    def from_res_base(res_base: "ClippyResultBase", format: str) -> "ClippyResultFile":
        file_dct = ClippyResultFile._to_file_dct(res_base.res_dct)
        return ClippyResultFile(file_dct, format)

    @staticmethod
    def _to_file_dct(base_dct: dict) -> dict:
        """
        Converts the dictionary from base format to file format.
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

        for key_0, dict_0 in base_dct.items():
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

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple["ClippyResultFile", str]:
        new_file_dct, err = self._filter_dct(keys, offset, count)
        return ClippyResultFile(new_file_dct, self.format), err

    def format_readable(self, prefix: str = "") -> str:
        if self.format == "file_base":
            res = ""
            for filename, inner_dct in self.proc_res_dct.items():
                res += ClippyResultBase(inner_dct).format_readable(self.prefix)
            return res

        elif self.format == "file_count":
            return json.dumps(self.proc_res_dct, indent=2)

        else:
            return "<None>"


class Clippy:
    def __init__(self, lint_to_group_dct: dict, timeout: int):
        self.lint_to_group_dct = lint_to_group_dct
        self.timeout = timeout

    def rustup_add_clippy(self, timeout: int = None):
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

        except Exception as e:
            logger.error("Exception occured during rustup add clippy", exc_info=e)
            logger.error(f"stdout: {e.stdout}")
            logger.error(f"stderr: {e.stderr}")

    def _process_rendered_lints(self, msg: str) -> str:
        pats = [
            r"^\s* = help:.*?(\n|$)",
            r"^\s* = note:.*?(\n|$)",
        ]
        new_msg = msg

        for pat in pats:
            new_msg = re.sub(pat, "", new_msg, flags=re.MULTILINE)

        return new_msg

    def _collect_lints(self, out_channel: str, lint_to_group_dct: dict) -> dict:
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
        lint_to_group_dct: dict = None,
        timeout: int = None,
        fix: bool = False,
        ccc_counts: bool = False,
    ) -> tuple["ClippyResultBase", str]:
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
            res_base = self._collect_lints(res.stdout, lint_to_group_dct)
            error = ""

        except subprocess.CalledProcessError as e:
            logger.warning(f"Clippy terminated with return code: {e.returncode}")
            res_base = self._collect_lints(e.stdout, lint_to_group_dct)
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occured during clippy", exc_info=e)
            res_base = {}
            error = str(e)

        return ClippyResultBase(res_base), error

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
        res_base, err = self.run_clippy()
        if not err:
            self.last_res_file = res_base.convert_to_file("file_count")

        return self.last_res_file.format_readable(), err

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
        if not self.last_res_base:
            return "", "No lints to view"

        f_res_base, err = self.last_res_base.filter([k0, k1, k2], offset, count)
        return f_res_base.format_readable(), err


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
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


if __name__ == "__main__":
    from os import chdir

    def handle_err(res: ClippyResultCommon, err: str):
        if err:
            pair = (res.format_readable(), err)
            print(format_pair(pair))
            exit(1)

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    with open(args.clippy_lint_to_group_json) as fd:
        lint_to_group_dct = json.load(fd)

    clippy = Clippy(lint_to_group_dct, args.timeout)

    chdir(args.project_dir)
    clippy.rustup_add_clippy()

    res_common, err = clippy.run_clippy(args.fix, args.include_ccc)
    handle_err(res_common, err)

    if args.format == "count":
        res_common = res_common.convert_to_count()

    elif args.format in ["file_base", "file_count"]:
        res_common = res_common.convert_to_file(args.format)

    if args.filter_keys:
        res_common, err = res_common.filter(
            args.filter_keys,
            args.filter_offset,
            args.filter_count,
        )
        handle_err(res_common, err)

    if args.raw:
        print(res_common.format_raw())

    else:
        print(res_common.format_readable())
