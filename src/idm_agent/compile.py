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

from idm_agent.representation import CargoResult, CargoResultItem, CargoResultItemLint
from idm_agent.utils import getLogger

logger = getLogger(__name__)


class Compile:
    def __init__(self, release: bool, timeout: float):
        self.release = release
        self.timeout = timeout

    def _process_rendered_lints(self, msg: str) -> str:
        pats = [
            r"^\s*= help:.*?(\n|$)",
            r"^\s*= note:.*?(\n|$)",
        ]
        new_msg = msg

        for pat in pats:
            new_msg = re.sub(pat, "", new_msg, flags=re.MULTILINE)

        return new_msg.strip()

    def _collect_lints(self, out_channel: str) -> list[CargoResultItem]:
        rendered_filename_pattern = re.compile(r"--> (.*):\d+:\d+")
        items: list[CargoResultItem] = []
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
                f"dictionary:\n{dct}\n"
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
            tag = f"rustc::{level}::{kind}"
            item = CargoResultItemLint(
                tag=tag,
                filename=filename,
                rendered=processed_rendered,
                machine_applicable=machine_applicable,
            )

            if item not in seen_items:
                seen_items.add(item)
                items.append(item)

        return items

    def run_compile(
        self,
        release: bool | None = None,
        timeout: float | None = None,
        fix: bool = False,
        dump_cargo_logs: Path | None = None,
        cwd: Path | None = None,
    ) -> tuple[CargoResult, str]:
        """
        Runs cargo build in the given directory, which needs to be a Rust project.

        Note that enabling `fix` results in
          first running `cargo fix` and then `cargo build`.

        Returns a tuple of a CargoResult and an error message.
        """
        release = release or self.release
        timeout = timeout or self.timeout

        params_commmon = [
            "--manifest-path",
            "Cargo.toml",
            "--workspace",
            "--all-targets",
            "--message-format",
            "json",
        ]
        if release:
            params_commmon.append("--release")

        args_fix = [
            "cargo",
            "fix",
            "--allow-no-vcs",
            "--allow-dirty",
            *params_commmon,
        ]

        args_build = [
            "cargo",
            "build",
            *params_commmon,
        ]

        try:
            if fix:
                logger.info("Using cargo fix")

                res_fix = subprocess.run(
                    args_fix,
                    timeout=timeout,
                    check=True,
                    capture_output=True,
                    text=True,
                    cwd=cwd,
                )
                if dump_cargo_logs:
                    logger.info(f"Dumping cargo fix logs to {dump_cargo_logs}")
                    with dump_cargo_logs.open("a") as fp:
                        fp.write(res_fix.stdout)

            res = subprocess.run(
                args_build,
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
                cwd=cwd,
            )
            if dump_cargo_logs:
                logger.info(f"Dumping cargo logs to {dump_cargo_logs}")
                dump_cargo_logs.write_text(res.stdout)

            res_base = self._collect_lints(res.stdout)
            error = ""

        except subprocess.CalledProcessError as e:
            if dump_cargo_logs:
                logger.info(f"Dumping cargo logs to {dump_cargo_logs}")
                dump_cargo_logs.write_text(e.stdout)

            logger.warning(f"Cargo build terminated with return code: {e.returncode}")
            res_base = self._collect_lints(e.stdout)
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occurred during cargo build", exc_info=e)
            res_base: list[CargoResultItem] = []
            error = str(e)

        return CargoResult.from_merged(res_base), error


_REFRESH_DESCRIPTION = """\
Run cargo build on the current Rust project to find remaining compilation errors.

Use this tool to check for remaining compilation warnings and errors. Clippy
also runs rustc internally, so you rarely need this unless it shows something
that clippy does not.

Note: To view specific lints use `view_compile_lints`.

Returns a tuple (counts_summary, error_message) where:
  - counts_summary: total counts of rustc errors and warnings grouped by file.
  - error_message: non-empty string if the cargo build invocation itself failed.
"""


class RefreshCompileLintsAction(Action):
    """Input schema for the refresh_compile_lints tool. No parameters needed."""


class RefreshCompileLintsObservation(Observation):
    """Output schema for the refresh_compile_lints tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    result: CargoResult = Field(
        description="class containing rustc warnings and errors",
        default_factory=lambda: CargoResult.from_merged([]),
    )
    error: str = Field(
        description="optional error messages during cargo build execution",
        default="",
    )

    hint: str = Field(
        description="hint to display for further actions",
        default="If there are lints, view their details using `view_compile_lints`",
    )

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(text=self.result.format_readable(format="file_count") + "\n"),
            TextContent(text=self.error + "\n"),
            TextContent(text=self.hint + "\n"),
        ]


class RefreshCompileLintsTool(
    ToolDefinition[RefreshCompileLintsAction, RefreshCompileLintsObservation]
):
    @classmethod
    def create(
        cls,
        executor: CompileExecutor,
    ) -> Sequence[RefreshCompileLintsTool]:
        return [
            cls(
                description=_REFRESH_DESCRIPTION,
                action_type=RefreshCompileLintsAction,
                observation_type=RefreshCompileLintsObservation,
                executor=executor,
            )
        ]


_VIEW_DESCRIPTION = """\
View the lints captured by the last `refresh_compile_lints` call.

You can paginate with `offset` and `count`. To see updated lints after editing
code, call `refresh_compile_lints` first.

Returns a tuple (lints_text, error_message) where:
  - lints_text: numbered, tagged lint messages in the format
      [filename][rustc][level][code]
    with the file path and line numbers for easy navigation.
  - error_message: non-empty string if there is nothing to view.
"""


class ViewCompileLintsAction(Action):
    """Input schema for the view_compile_lints tool."""

    offset: int = Field(default=0, description="Offset of starting element")
    count: int = Field(default=10, description="Number of elements after offset")


class ViewCompileLintsObservation(Observation):
    """Output schema for the view_compile_lints tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    result: CargoResult = Field(
        description="class containing rustc warnings and errors",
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


class ViewCompileLintsTool(
    ToolDefinition[ViewCompileLintsAction, ViewCompileLintsObservation]
):
    @classmethod
    def create(
        cls,
        executor: CompileExecutor,
    ) -> Sequence[ViewCompileLintsTool]:
        return [
            cls(
                description=_VIEW_DESCRIPTION,
                action_type=ViewCompileLintsAction,
                observation_type=ViewCompileLintsObservation,
                executor=executor,
            )
        ]


class CompileExecutor(ToolExecutor):
    """Stateful executor shared by RefreshCompileLintsTool and ViewCompileLintsTool."""

    def __init__(
        self,
        release: bool,
        timeout: float,
        filter_keys: list[str] | None = None,
    ):
        self.compile = Compile(release, timeout)
        self.filter_keys: list[str] = filter_keys or []
        self.filtered_result: CargoResult | None = None

    def __call__(
        self,
        action: RefreshCompileLintsAction | ViewCompileLintsAction,
        conversation: Any = None,
    ) -> RefreshCompileLintsObservation | ViewCompileLintsObservation:

        if isinstance(action, RefreshCompileLintsAction):
            return self._refresh()

        if isinstance(action, ViewCompileLintsAction):
            return self._view(action.offset, action.count)

        msg = f"Unexpected action type: {type(action)}"
        raise TypeError(msg)

    def _refresh(self) -> RefreshCompileLintsObservation:
        result, error = self.compile.run_compile()
        self.filtered_result = result.filter(self.filter_keys)

        return RefreshCompileLintsObservation(
            result=self.filtered_result,
            error=error,
            is_error=bool(error),
        )

    def _view(self, offset: int, count: int) -> ViewCompileLintsObservation:
        if not self.filtered_result:
            return ViewCompileLintsObservation(
                error="Nothing to view",
                is_error=True,
            )

        result = self.filtered_result.filter([], offset, count)
        return ViewCompileLintsObservation(result=result)


def _make_compile_tools(
    conv_state,
    release: bool,
    timeout: float,
    filter_keys: list[str] | None = None,
) -> Sequence[ToolDefinition]:
    executor = CompileExecutor(release, timeout, filter_keys)
    return [
        *RefreshCompileLintsTool.create(executor),
        *ViewCompileLintsTool.create(executor),
    ]


COMPILE_TOOLS = "compile_tools"
register_tool(COMPILE_TOOLS, _make_compile_tools)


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
        help="use cargo fix",
    )

    parser.add_argument(
        "--cargo_debug",
        action="store_true",
        help="use --debug flag instead of --release",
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
        help="timeout (sec) of the cargo invocation",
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
    from idm_agent.representation import print_exit_on_error
    from idm_agent.utils import setLevel

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    dump_cargo_logs = args.dump_cargo_logs
    if dump_cargo_logs:
        dump_cargo_logs = dump_cargo_logs.resolve()

    compile = Compile(not args.cargo_debug, args.timeout)

    res_common, err = compile.run_compile(
        fix=args.fix,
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
