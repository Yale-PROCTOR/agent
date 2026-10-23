from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import ClassVar, Literal, cast

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from idm_agent.cando2_local import CANDO2_LOCAL_TOOLS, Cando2Local
from idm_agent.clippy import CLIPPY_TOOLS, Clippy
from idm_agent.compile import COMPILE_TOOLS, Compile
from idm_agent.representation import CargoResult, ToolResult
from idm_agent.run_tests_script import RUN_TESTS_SCRIPT_TOOLS, RunTestsScript
from idm_agent.task import TASK_MODE
from idm_agent.testinfra import TESTINFRA_TOOLS, Testinfra
from idm_agent.utils import getLogger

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
    release: bool,
    timeout: float,
) -> StageParticipant:
    def tool_spec_fn(filter_keys: list[str]) -> dict:
        return {
            "release": release,
            "timeout": timeout,
            "filter_keys": filter_keys,
        }

    def post_process_fn(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    compile = Compile(release, timeout)
    return StageParticipant(
        name="compile",
        schedulable=True,
        enqueue_modes=("mappl", "agent"),
        result_key="compile_lints_success",
        result_type="cargo",
        tool_name=COMPILE_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: compile.run_compile(fix=True),
        refresh_fn=lambda fix: compile.run_compile(fix=fix),
        check_fn=lambda fix: compile.run_compile(fix=fix),
        post_process_fn=post_process_fn,
        exit_early_fn=None,
    )


def create_clippy_participant(
    lint_to_group_dct: dict,
    timeout: float,
) -> StageParticipant:
    def tool_spec_fn(filter_keys: list[str]) -> dict:
        return {
            "lint_to_group_dct": lint_to_group_dct,
            "timeout": timeout,
            "filter_keys": filter_keys,
        }

    clippy = Clippy(lint_to_group_dct, timeout)

    def setup_fn() -> tuple[ToolResult, str]:
        clippy.rustup_add_clippy()
        return clippy.run_clippy(fix=True)

    def post_process_fn(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    def exit_early_fn(result: ToolResult) -> bool:
        return result.is_successful()

    return StageParticipant(
        name="clippy",
        schedulable=True,
        enqueue_modes=("mappl", "agent"),
        result_key="clippy_lints_success",
        result_type="cargo",
        tool_name=CLIPPY_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=setup_fn,
        refresh_fn=lambda fix: clippy.run_clippy(fix=fix),
        check_fn=lambda fix: clippy.run_clippy(fix=fix),
        post_process_fn=post_process_fn,
        exit_early_fn=exit_early_fn,
    )


def create_run_tests_script_participant(
    timeout: float,
) -> StageParticipant:
    def tool_spec_fn(_filter_keys: list[str]) -> dict:
        return {"timeout": timeout}

    tests = RunTestsScript(timeout)
    return StageParticipant(
        name="run_tests_script",
        schedulable=False,
        enqueue_modes=(),
        result_key="tests_success",
        result_type="tests",
        tool_name=RUN_TESTS_SCRIPT_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: tests.run_tests(),
        refresh_fn=lambda _: tests.run_tests(),
        check_fn=lambda _: tests.run_tests(),
        post_process_fn=None,
        exit_early_fn=None,
    )


def create_cando2_local_participant(
    timeout: float,
) -> StageParticipant:
    def tool_spec_fn(_filter_keys: list[str]) -> dict:
        return {"timeout": timeout}

    tests = Cando2Local(timeout)
    return StageParticipant(
        name="cando2_local",
        schedulable=False,
        enqueue_modes=(),
        result_key="tests_success",
        result_type="tests",
        tool_name=CANDO2_LOCAL_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: tests.run_tests(),
        refresh_fn=lambda _: tests.run_tests(),
        check_fn=lambda _: tests.run_tests(),
        post_process_fn=None,
        exit_early_fn=None,
    )


def create_testinfra_participant(
    timeout: float,
    test_package: Path | None = None,
    root: Path | None = None,
) -> StageParticipant:
    def tool_spec_fn(_filter_keys: list[str]) -> dict:
        return {"timeout": timeout, "test_package": test_package, "root": root}

    tests = Testinfra(timeout, test_package, root)
    return StageParticipant(
        name="testinfra",
        schedulable=False,
        enqueue_modes=(),
        result_key="tests_success",
        result_type="tests",
        tool_name=TESTINFRA_TOOLS,
        tool_spec_fn=tool_spec_fn,
        setup_fn=lambda: tests.run_tests(),
        refresh_fn=lambda _: tests.run_tests(),
        check_fn=lambda _: tests.run_tests(),
        post_process_fn=None,
        exit_early_fn=None,
    )


def init_stage_participants(
    release: bool,
    lint_to_group_dct: dict,
    tool_timeout: float,
    disable_participants: list[str],
    test_package: Path | None = None,
    testinfra_root: Path | None = None,
) -> dict[str, StageParticipant]:
    disabled_set = set(disable_participants)

    participants = {
        "compile": create_compile_participant(
            release=release,
            timeout=tool_timeout,
        ),
        "clippy": create_clippy_participant(
            lint_to_group_dct=lint_to_group_dct,
            timeout=tool_timeout,
        ),
    }

    if test_package is not None:
        participants["testinfra"] = create_testinfra_participant(
            timeout=tool_timeout,
            test_package=test_package,
            root=testinfra_root,
        )

    for name in disabled_set:
        participants.pop(name, None)

    logger.info(f"enabled_participants={list(participants)}")
    logger.info(f"disabled_participants={list(disabled_set)}")

    return participants
