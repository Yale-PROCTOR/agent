from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, Literal, cast

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from agent.clippy import CLIPPY_TOOLS, Clippy
from agent.compile import COMPILE_TOOLS, Compile
from agent.representation import CargoResult, ToolResult
from agent.task_pool import TASK_MODE
from agent.tests import TESTS_TOOLS, Tests
from agent.utils import getLogger

logger = getLogger(__name__)


class StageParticipant(PydanticBaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    name: str
    schedulable: bool
    enqueue_modes: tuple[TASK_MODE, ...]
    result_key: str
    result_type: Literal["cargo", "tests"] = "cargo"
    tool_name: str = ""
    tool_spec_fn: Callable[[list[str]], dict] | None = None
    setup_fn: Callable[[], tuple[ToolResult, str]]
    refresh_fn: Callable[[bool], tuple[ToolResult, str]]
    check_fn: Callable[[bool], tuple[ToolResult, str]]
    post_process_fn: Callable[[ToolResult], None] | None = None
    exit_early_fn: Callable[[ToolResult], bool] | None = None

    def get_tool_spec(self, filter_keys: list[str]) -> dict | None:
        if self.tool_spec_fn:
            return self.tool_spec_fn(filter_keys)
        return None

    def setup(self) -> tuple[ToolResult, str]:
        return self.setup_fn()

    def refresh(self, fix: bool = False) -> tuple[ToolResult, str]:
        return self.refresh_fn(fix)

    def check(self, use_fix: bool = False) -> tuple[ToolResult, str]:
        return self.check_fn(use_fix)

    def post_process(self, result: ToolResult) -> None:
        if self.post_process_fn:
            self.post_process_fn(result)

    def should_exit_early(self, result: ToolResult) -> bool:
        if self.exit_early_fn:
            return self.exit_early_fn(result)
        return False


def create_compile_participant(
    compile_instance: Compile,
    release: bool = False,
    timeout: float = 60.0,
) -> StageParticipant:
    def tool_spec_fn(filter_keys: list[str]) -> dict:
        return {
            "release": release,
            "timeout": timeout,
            "filter_keys": filter_keys,
        }

    def post_process_fn(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    return StageParticipant(
        name="compile",
        schedulable=True,
        enqueue_modes=("auto_mappl", "agent"),
        result_key="compile_lints_success",
        result_type="cargo",
        tool_name=COMPILE_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: compile_instance.run_compile(fix=True),
        refresh_fn=lambda fix: compile_instance.run_compile(fix=fix),
        check_fn=lambda use_fix: compile_instance.run_compile(fix=use_fix),
        post_process_fn=post_process_fn,
        exit_early_fn=None,
    )


def create_clippy_participant(
    clippy_instance: Clippy,
    lint_to_group_dct: dict | None = None,
    timeout: float = 60.0,
) -> StageParticipant:
    def tool_spec_fn(filter_keys: list[str]) -> dict:
        return {
            "lint_to_group_dct": lint_to_group_dct or {},
            "timeout": timeout,
            "filter_keys": filter_keys,
        }

    def setup_fn() -> tuple[ToolResult, str]:
        clippy_instance.rustup_add_clippy()
        return clippy_instance.run_clippy(fix=True)

    def post_process_fn(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    def exit_early_fn(result: ToolResult) -> bool:
        return result.is_successful()

    return StageParticipant(
        name="clippy",
        schedulable=True,
        enqueue_modes=("auto_mappl", "agent"),
        result_key="clippy_lints_success",
        result_type="cargo",
        tool_name=CLIPPY_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=setup_fn,
        refresh_fn=lambda fix: clippy_instance.run_clippy(fix=fix),
        check_fn=lambda use_fix: clippy_instance.run_clippy(fix=use_fix),
        post_process_fn=post_process_fn,
        exit_early_fn=exit_early_fn,
    )


def create_tests_participant(
    tests_instance: Any,
    timeout: float = 60.0,
) -> StageParticipant:
    def tool_spec_fn(_filter_keys: list[str]) -> dict:
        return {"timeout": timeout}

    return StageParticipant(
        name="tests",
        schedulable=False,
        enqueue_modes=(),
        result_key="tests_success",
        result_type="tests",
        tool_name=TESTS_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: tests_instance.run_tests(),
        refresh_fn=lambda _: tests_instance.run_tests(),
        check_fn=lambda _: tests_instance.run_tests(),
        post_process_fn=None,
        exit_early_fn=None,
    )


def init_stage_participants(
    release: bool,
    lint_to_group_dct: dict,
    tool_timeout: float,
    disable_participants: list[str] | None = None,
) -> dict[str, StageParticipant]:
    disabled_set = set(disable_participants or [])

    participants: dict[str, StageParticipant] = {}

    if "compile" not in disabled_set:
        compile = Compile(release, tool_timeout)
        participants["compile"] = create_compile_participant(
            compile,
            release=release,
            timeout=tool_timeout,
        )

    if "clippy" not in disabled_set:
        clippy = Clippy(lint_to_group_dct, tool_timeout)
        participants["clippy"] = create_clippy_participant(
            clippy,
            lint_to_group_dct=lint_to_group_dct,
            timeout=tool_timeout,
        )

    if "tests" not in disabled_set:
        tests = Tests(tool_timeout)
        participants["tests"] = create_tests_participant(
            tests,
            timeout=tool_timeout,
        )

    enabled_names = list(participants.keys())
    disabled_names = list(disabled_set.intersection(("compile", "clippy", "tests")))

    logger.info(f"enabled_participants={enabled_names}")
    logger.info(f"disabled_participants={disabled_names}")

    return participants
