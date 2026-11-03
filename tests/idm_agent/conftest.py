from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from openhands.sdk import ConversationStats

from idm_agent.base_agent import AgentResponse, BaseAgent
from idm_agent.participants import StageParticipant
from idm_agent.representation import CargoResult, CargoResultItemLint
from idm_agent.task import TASK_MODE


def make_content(file_idx: int) -> str:
    return f"--> file_{file_idx}:17:42\ncontent_{file_idx}"


def get_compiler_log(
    file_idx: int,
    has_mesage_dct: bool,
    has_code_dct: bool,
    has_content: bool = True,
    level_content: str | None = "level|group",
    kind_content: str | None = "lint|clippy::lint",
    reason: str = "compiler-message",
):
    """
    for rustc:
        - level: warning, error
        - kind: lint

    for clippy:
        - level: group
        - kind: clippy::lint
    """

    def check_and_add(dct, enable, key, val):
        if enable:
            dct[key] = val

    clog = {"reason": reason}

    message_dct = {}
    rendered_content = make_content(file_idx) if has_content else ""
    check_and_add(message_dct, has_content, "rendered", rendered_content)
    check_and_add(message_dct, level_content, "level", level_content)

    code_dct = {}
    check_and_add(code_dct, kind_content, "code", kind_content)

    check_and_add(message_dct, has_code_dct, "code", code_dct)
    check_and_add(clog, has_mesage_dct, "message", message_dct)

    return json.dumps(clog)


@pytest.fixture
def get_parsed_row():
    def _get_parsed_row(tag: str, filename: str) -> CargoResultItemLint:
        return CargoResultItemLint(
            tag=tag,
            filename=filename,
            rendered=f"--> {filename}:17:42\ncontent",
            machine_applicable=False,
        )

    return _get_parsed_row


def make_rustc_warning(
    file_idx: int,
    warning_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"rustc::warning::warning_{warning_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
        machine_applicable=False,
    )


def make_rustc_error(
    file_idx: int,
    error_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"rustc::error::error_{error_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
        machine_applicable=False,
    )


def make_clippy_lint(
    file_idx: int,
    group_idx: int,
    lint_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"clippy::group_{group_idx}::lint_g{group_idx}_{lint_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
        machine_applicable=False,
    )


class DummyAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            model_id="dummy-model",
            base_url="http://localhost",
            api_key="dummy-key",
            name="DummyAgent",
        )

    def query(
        self,
        prompt: str,
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        workspace: str | Path | None = None,
        **kwargs,
    ) -> AgentResponse:
        return AgentResponse(events=[], stats=ConversationStats(), agent_name=self.name)


class FakeAgent(BaseAgent):
    """A fake agent that can simulate edits and responses without an LLM."""

    def __init__(
        self,
        handler: Callable[[str, Path | None], None] | None = None,
        response_text: str = "Fake agent fix applied",
        name: str = "FakeAgent",
    ):
        super().__init__(
            model_id="fake-model",
            base_url="http://localhost",
            api_key="fake-key",
            name=name,
        )
        self.handler = handler
        self.response_text = response_text

    def query(
        self,
        prompt: str,
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        workspace: str | Path | None = None,
        **kwargs,
    ) -> AgentResponse:
        ws = Path(workspace) if workspace else None
        if self.handler:
            self.handler(prompt, ws)

        resp = AgentResponse(
            events=[],
            stats=ConversationStats(),
            stop_reason="finished",
            agent_name=self.name,
        )
        resp.trace = self.response_text
        return resp


def make_dummy_main_git(
    calls: list[str] | None = None,
    *,
    fail_on: str | None = None,
    fail_exception: Exception | None = None,
) -> Any:
    calls_list = calls if calls is not None else []

    class DummyMainGit:
        def git_worktree_add(self, branch: str, path: Path) -> str:
            if fail_on == "git_worktree_add":
                raise fail_exception or RuntimeError("worktree add failed")
            calls_list.append(f"add:{branch}")
            path.mkdir(parents=True, exist_ok=True)
            return "ok"

        def git_rebase_worktree_onto_main(self, path: Path, branch: str) -> str:
            if fail_on == "git_rebase_worktree_onto_main":
                raise fail_exception or RuntimeError("rebase failed")
            calls_list.append(f"rebase:{branch}")
            return "ok"

        def git_merge_branch_to_main_ff(self, branch: str) -> str:
            if fail_on == "git_merge_branch_to_main_ff":
                raise fail_exception or RuntimeError("merge failed")
            calls_list.append(f"merge:{branch}")
            return "ok"

        def git_worktree_remove(self, path: Path) -> str:
            if fail_on == "git_worktree_remove":
                raise fail_exception or RuntimeError("remove failed")
            calls_list.append("rm")
            return "ok"

        def git_branch_delete(self, branch: str) -> str:
            if fail_on == "git_branch_delete":
                raise fail_exception or RuntimeError("branch delete failed")
            calls_list.append("del")
            return "ok"

    return DummyMainGit()


class DummyLock:
    def __init__(self, calls: list[str] | None = None):
        self._calls = calls if calls is not None else []

    def __enter__(self):
        self._calls.append("lock-enter")
        return self

    def __exit__(self, exc_type, exc, tb):
        self._calls.append("lock-exit")
        return False


def make_dummy_lock(calls: list[str] | None = None) -> DummyLock:
    return DummyLock(calls)


def make_participant_pair(
    compile_refresh_fn: Callable[[bool], tuple[CargoResult, str]],
    clippy_refresh_fn: Callable[[bool], tuple[CargoResult, str]],
    compile_modes: tuple[TASK_MODE, ...] = ("agent",),
    clippy_modes: tuple[TASK_MODE, ...] = ("mappl", "agent"),
) -> dict[str, StageParticipant]:
    return {
        "compile": StageParticipant(
            name="compile",
            schedulable=True,
            enqueue_modes=compile_modes,
            result_key="compile_lints_success",
            result_type="cargo",
            setup_fn=lambda: (CargoResult(), ""),
            refresh_fn=compile_refresh_fn,
            check_fn=lambda _: (CargoResult(), ""),
            post_process_fn=None,
            exit_early_fn=None,
        ),
        "clippy": StageParticipant(
            name="clippy",
            schedulable=True,
            enqueue_modes=clippy_modes,
            result_key="clippy_lints_success",
            result_type="cargo",
            setup_fn=lambda: (CargoResult(), ""),
            refresh_fn=clippy_refresh_fn,
            check_fn=lambda _: (CargoResult(), ""),
            post_process_fn=None,
            exit_early_fn=None,
        ),
    }
