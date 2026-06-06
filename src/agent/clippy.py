from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from openhands.sdk import (
    Action,
    Observation,
    TextContent,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolExecutor
from pydantic import ConfigDict, Field

from agent.clippy_lint_map import ClippyLintMap
from agent.representation import (
    CargoResult,
    CargoResultItem,
    CargoResultItemCCC,
    CargoResultItemLint,
)
from agent.utils import getLogger

logger = getLogger(__name__)


class Clippy:
    def __init__(self, lint_to_group_dct: dict, timeout: float):
        self.lint_to_group_dct = lint_to_group_dct
        self.timeout = timeout

    def rustup_add_clippy(self, timeout: float | None = None, cwd: Path | None = None):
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
                cwd=cwd,
            )

        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
            logger.error("Exception occurred during rustup add clippy", exc_info=e)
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
    ) -> list[CargoResultItem]:
        rendered_filename_pattern = re.compile(r"--> (.*):\d+:\d+")
        cog_comp_pattern = re.compile(
            r"^the function has a cognitive complexity of \((\d+)/0\)$"
        )
        cog_counts: dict[int, int] = {}
        messages: list[CargoResultItem] = []
        seen_items: set[CargoResultItem] = set()

        for line in out_channel.split("\n"):
            if not line.startswith("{"):
                continue

            machine_applicable = (
                '"suggestion_applicability":"MachineApplicable"' in line
            )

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

            # skip one-line errors/warnings
            if rendered.count("\n") == 0:
                logger.debug(f"Skipping: {rendered}")
                continue

            processed_rendered = self._process_rendered_lints(rendered)

            if kind == "clippy::cognitive_complexity":
                printed_msg = msg.get("message") or ""
                match = cog_comp_pattern.match(printed_msg)
                if match:
                    cog_value = int(match.group(1))
                    cog_counts.setdefault(cog_value, 0)
                    cog_counts[cog_value] += 1
                continue

            if kind.startswith("clippy::"):
                lint = kind.removeprefix("clippy::")
                group = lint_to_group_dct.get(lint, "unknown")
                tag = f"clippy::{group}::{lint}"
            else:
                tag = f"rustc::{level}::{kind}"

            item = CargoResultItemLint(
                tag=tag,
                filename=filename,
                rendered=processed_rendered,
                machine_applicable=machine_applicable,
            )

            if item not in seen_items:
                seen_items.add(item)
                messages.append(item)

        # Add cognitive complexity counts
        for complexity, count in cog_counts.items():
            item = CargoResultItemCCC(
                tag="ccc::::",
                complexity=complexity,
                count=count,
            )
            messages.append(item)

        return messages

    def run_clippy(
        self,
        lint_to_group_dct: dict | None = None,
        timeout: float | None = None,
        fix: bool = False,
        ccc_counts: bool = False,
        dump_cargo_logs: Path | None = None,
        cwd: Path | None = None,
    ) -> tuple[CargoResult, str]:
        """
        Runs clippy in the given directory, which needs to be a Rust project.
        Note that due to certain limitations, enabling `fix` results in
          first running `cargo clippy --fix` and then `cargo clippy`.

        Returns a tuple of a CargoResult and an error message.
        """

        lint_to_group_dct = lint_to_group_dct or self.lint_to_group_dct
        timeout = timeout or self.timeout

        args_common = [
            "cargo",
            "clippy",
            "--manifest-path",
            "Cargo.toml",
            "--message-format",
            "json",
            "--workspace",
            "--all-targets",
        ]

        # fmt: off
        lint_args = [
            "-A", "clippy::all",
            "-D", "clippy::correctness",
            "-W", "clippy::suspicious",
            "-W", "clippy::complexity",
            "-W", "clippy::perf",
            "-W", "clippy::style",
        ]
        # fmt: on

        if ccc_counts:
            lint_args.extend(["-W", "clippy::cognitive_complexity"])

        # create clippy fix pass (if enabled)
        args_fix = [
            *args_common,
            "--fix",
            "--allow-no-vcs",
            "--allow-dirty",
            "--",
            *lint_args,
        ]

        # create clippy check pass (always)
        args_check = [
            *args_common,
            "--",
            *lint_args,
        ]

        try:
            if fix:
                logger.info("Using clippy --fix")

                res_fix = subprocess.run(
                    args_fix,
                    timeout=timeout,
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=cwd,
                )
                if dump_cargo_logs:
                    logger.info(f"Dumping clippy fix logs to {dump_cargo_logs}")
                    with dump_cargo_logs.open("a") as fp:
                        fp.write(res_fix.stdout)

            res_check = subprocess.run(
                args_check,
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
                cwd=cwd,
            )
            if dump_cargo_logs:
                logger.info(f"Dumping clippy logs to {dump_cargo_logs}")
                with dump_cargo_logs.open("a") as fp:
                    fp.write(res_check.stdout)

            res_base = self._collect_lints(res_check.stdout, lint_to_group_dct)
            error = ""

        except subprocess.CalledProcessError as e:
            if dump_cargo_logs:
                logger.info(f"Dumping cargo logs to {dump_cargo_logs}")
                dump_cargo_logs.write_text(e.stdout)

            logger.warning(f"Clippy terminated with return code: {e.returncode}")
            res_base = self._collect_lints(e.stdout, lint_to_group_dct)
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occurred during clippy", exc_info=e)
            res_base: list[CargoResultItem] = []
            error = str(e)

        return CargoResult.from_merged(res_base), error


_REFRESH_DESCRIPTION = """\
Run clippy on the current Rust project to find remaining lints and errors.

Use this tool to check for remaining lints and compilation errors. By default,
clippy uses the Rust compiler to compile the project, which means rustc errors
are included in the output as well.

Note: To view any item from this output - including rustc errors - always use
`view_clippy_lints`, never `view_compile_lints`. `view_compile_lints` only shows
state from `refresh_compile_lints`.

Returns a tuple (counts_summary, error_message) where:
  - counts_summary: total counts of rustc errors and clippy lints grouped by file.
  - error_message: non-empty string if the clippy invocation itself failed.
"""


class RefreshClippyLintsAction(Action):
    """Input schema for the refresh_clippy_lints tool. No parameters needed."""


class RefreshClippyLintsObservation(Observation):
    """Output schema for the refresh_clippy_lints tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    result: CargoResult = Field(
        description="class containing rustc warnings/errors and clippy lints",
        default_factory=lambda: CargoResult.from_merged([]),
    )
    error: str = Field(
        description="optional error messages during clippy execution",
        default="",
    )

    hint: str = Field(
        description="hint to display for further actions",
        default="If there are lints, view their details using `view_clippy_lints`",
    )

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(text=self.result.format_readable(format="file_count") + "\n"),
            TextContent(text=self.error + "\n"),
            TextContent(text=self.hint + "\n"),
        ]


class RefreshClippyLintsTool(
    ToolDefinition[RefreshClippyLintsAction, RefreshClippyLintsObservation]
):
    @classmethod
    def create(
        cls,
        executor: ClippyExecutor,
    ) -> Sequence[RefreshClippyLintsTool]:
        return [
            cls(
                description=_REFRESH_DESCRIPTION,
                action_type=RefreshClippyLintsAction,
                observation_type=RefreshClippyLintsObservation,
                executor=executor,
            )
        ]


_VIEW_DESCRIPTION = """\
View the lints captured by the last `refresh_clippy_lints` call.

You can paginate with `offset` and `count`. To see updated lints after editing
code, call `refresh_clippy_lints` first.

Returns a tuple (lints_text, error_message) where:
  - lints_text: numbered, tagged lint messages in the format
      [filename][rustc][level][code]  or  [filename][clippy][group][lint]
    with the file path and line numbers for easy navigation.
  - error_message: non-empty string if there is nothing to view.
"""


class ViewClippyLintsAction(Action):
    """Input schema for the view_clippy_lints tool."""

    offset: int = Field(default=0, description="Offset of starting element")
    count: int = Field(default=10, description="Number of elements after offset")


class ViewClippyLintsObservation(Observation):
    """Output schema for the view_clippy_lints tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    result: CargoResult = Field(
        description="class containing rustc warnings/errors and clippy lints",
        default_factory=lambda: CargoResult.from_merged([]),
    )
    error: str = Field(
        description="optional error messages",
        default="",
    )

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(text=self.result.format_readable(format="file_base") + "\n"),
            TextContent(text=self.error + "\n"),
        ]


class ViewClippyLintsTool(
    ToolDefinition[ViewClippyLintsAction, ViewClippyLintsObservation]
):
    @classmethod
    def create(
        cls,
        executor: ClippyExecutor,
    ) -> Sequence[ViewClippyLintsTool]:
        return [
            cls(
                description=_VIEW_DESCRIPTION,
                action_type=ViewClippyLintsAction,
                observation_type=ViewClippyLintsObservation,
                executor=executor,
            )
        ]


class ClippyExecutor(ToolExecutor):
    """Stateful executor shared by RefreshClippyLintsTool and ViewClippyLintsTool."""

    def __init__(
        self,
        lint_to_group_dct: dict,
        timeout: float,
        filter_keys: list[str] | None = None,
    ):
        self.clippy = Clippy(lint_to_group_dct, timeout)
        self.filter_keys: list[str] = filter_keys or []
        self.filtered_result: CargoResult | None = None

    def __call__(
        self,
        action: RefreshClippyLintsAction | ViewClippyLintsAction,
        conversation: Any = None,
    ) -> RefreshClippyLintsObservation | ViewClippyLintsObservation:

        if isinstance(action, RefreshClippyLintsAction):
            return self._refresh()

        if isinstance(action, ViewClippyLintsAction):
            return self._view(action.offset, action.count)

        msg = f"Unexpected action type: {type(action)}"
        raise TypeError(msg)

    def _refresh(self) -> RefreshClippyLintsObservation:
        result, error = self.clippy.run_clippy()
        self.filtered_result = result.filter(self.filter_keys)

        return RefreshClippyLintsObservation(
            result=self.filtered_result,
            error=error,
            is_error=bool(error),
        )

    def _view(self, offset: int, count: int) -> ViewClippyLintsObservation:
        if not self.filtered_result:
            return ViewClippyLintsObservation(
                error="Nothing to view",
                is_error=True,
            )

        result = self.filtered_result.filter([], offset, count)
        return ViewClippyLintsObservation(result=result)


def _make_clippy_tools(
    conv_state,
    lint_to_group_dct: dict,
    timeout: float,
    filter_keys: list[str] | None = None,
) -> Sequence[ToolDefinition]:
    executor = ClippyExecutor(lint_to_group_dct, timeout, filter_keys)
    return [
        *RefreshClippyLintsTool.create(executor),
        *ViewClippyLintsTool.create(executor),
    ]


CLIPPY_TOOLS = "clippy_tools"
register_tool(CLIPPY_TOOLS, _make_clippy_tools)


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

    clippy.rustup_add_clippy(cwd=args.project_dir)

    res_common, err = clippy.run_clippy(
        fix=args.fix,
        ccc_counts=args.include_ccc,
        dump_cargo_logs=dump_cargo_logs,
        cwd=args.project_dir,
    )
    print_exit_on_error(res_common, err)

    if args.filter_keys:
        res_common = res_common.filter(
            args.filter_keys,
            args.filter_offset,
            args.filter_count,
        )

    if args.raw:
        print(res_common.format_raw())
    else:
        print(res_common.format_readable(format=args.format))


if __name__ == "__main__":
    main()
