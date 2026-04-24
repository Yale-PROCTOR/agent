from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar, cast

from pydantic import BaseModel as PydanticBaseModel
from pydantic import ConfigDict

from agent.representation import CargoResult, ToolResult
from agent.task_pool import TASK_MODE
from agent.utils import getLogger

logger = getLogger(__name__)


class StageParticipant(PydanticBaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    name: str
    enabled: bool = True
    schedulable: bool
    enqueue_modes: tuple[TASK_MODE, ...]
    result_key: str
    filter_keys: list[str] = []
    setup_fn: Callable[[], tuple[ToolResult, str]]
    refresh_fn: Callable[[bool], tuple[ToolResult, str]]
    check_fn: Callable[[bool], tuple[ToolResult, str]]
    post_process_fn: Callable[[ToolResult], None] | None = None
    exit_early_fn: Callable[[ToolResult], bool] | None = None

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
    compile_instance: Any,
) -> StageParticipant:
    def sort_result(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    return StageParticipant(
        name="compile",
        enabled=True,
        schedulable=True,
        enqueue_modes=("auto_mappl", "agent"),
        result_key="compile_lints_success",
        filter_keys=["tool", "group", "lint", "filename"],
        setup_fn=lambda: compile_instance.run_compile(fix=True),
        refresh_fn=lambda fix: compile_instance.run_compile(fix=fix),
        check_fn=lambda use_fix: compile_instance.run_compile(fix=use_fix),
        post_process_fn=sort_result,
        exit_early_fn=None,
    )


def create_clippy_participant(
    clippy_instance: Any,
) -> StageParticipant:
    def setup_wrapper() -> tuple[ToolResult, str]:
        clippy_instance.rustup_add_clippy()
        return clippy_instance.run_clippy(fix=True)

    def sort_result(result: ToolResult) -> None:
        cast(CargoResult, result).sort_by_file()

    def check_success(result: ToolResult) -> bool:
        return result.is_successful()

    return StageParticipant(
        name="clippy",
        enabled=True,
        schedulable=True,
        enqueue_modes=("auto_mappl", "agent"),
        result_key="clippy_lints_success",
        filter_keys=["tool", "group", "lint", "filename"],
        setup_fn=setup_wrapper,
        refresh_fn=lambda fix: clippy_instance.run_clippy(fix=fix),
        check_fn=lambda use_fix: clippy_instance.run_clippy(fix=use_fix),
        post_process_fn=sort_result,
        exit_early_fn=check_success,
    )


def create_tests_participant(
    tests_instance: Any,
) -> StageParticipant:
    return StageParticipant(
        name="tests",
        enabled=True,
        schedulable=False,
        enqueue_modes=(),
        result_key="tests_success",
        filter_keys=[],
        setup_fn=lambda: tests_instance.run_tests(),
        refresh_fn=lambda _: tests_instance.run_tests(),
        check_fn=lambda _: tests_instance.run_tests(),
        post_process_fn=None,
        exit_early_fn=None,
    )


def init_stage_participants(
    compile_instance: Any,
    clippy_instance: Any,
    tests_instance: Any,
    disabled_names: list[str] | None = None,
) -> dict[str, StageParticipant]:
    disabled_set = set(disabled_names or [])

    compile_p = create_compile_participant(compile_instance)
    clippy_p = create_clippy_participant(clippy_instance)
    tests_p = create_tests_participant(tests_instance)

    participants: dict[str, StageParticipant] = {
        compile_p.name: compile_p.model_copy(
            update={"enabled": compile_p.name not in disabled_set}
        ),
        clippy_p.name: clippy_p.model_copy(
            update={"enabled": clippy_p.name not in disabled_set}
        ),
        tests_p.name: tests_p.model_copy(
            update={"enabled": tests_p.name not in disabled_set}
        ),
    }

    enabled_names = [p.name for p in participants.values() if p.enabled]
    disabled_names_list = [p.name for p in participants.values() if not p.enabled]

    logger.info(f"enabled_participants={enabled_names}")
    logger.info(f"disabled_participants={disabled_names_list}")

    return participants
