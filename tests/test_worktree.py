from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from tempfile import gettempdir
from threading import Lock
from types import SimpleNamespace
from typing import Any

from agent.worktree import (
    WorktreeTaskRunner,
    build_branch_name,
    build_worktree_path,
    safe_ref_part,
)


class TestSafeRefPart:
    def test_replaces_slashes_with_dots(self):
        assert safe_ref_part("a/b/c") == "a.b.c"

    def test_strips_non_alphanumeric_except_hyphen_underscore_dot(self):
        result = safe_ref_part("clippy::style::lint(src/lib.rs)")
        assert result == "clippy--style--lint-src.lib.rs"

    def test_removes_consecutive_invalid_chars(self):
        assert safe_ref_part("a++b--c") == "a--b--c"

    def test_strips_leading_and_trailing_dashes_and_dots(self):
        assert safe_ref_part("-hello.") == "hello"
        assert safe_ref_part("...a..b...") == "a..b"

    def test_empty_string_returns_task(self):
        assert safe_ref_part("") == "task"
        assert safe_ref_part("   ") == "task"

    def test_preserves_underscores_and_hyphens(self):
        assert safe_ref_part("foo_bar-baz") == "foo_bar-baz"


class TestBuildBranchName:
    def test_prefixes_with_orch(self):
        branch = build_branch_name("some-proc-id")
        assert branch.startswith("orch-")

    def test_sanitizes_proc_id(self):
        branch = build_branch_name("clippy-style-lint(src/lib.rs)-a2")
        assert "/" not in branch
        assert "(" not in branch
        assert ")" not in branch
        assert " " not in branch

    def test_branch_name_is_consistent_for_same_proc_id(self):
        b1 = build_branch_name("proc-123")
        b2 = build_branch_name("proc-123")
        assert b1 == b2


class TestBuildWorktreePath:
    def test_uses_temp_dir(self):
        path = build_worktree_path("proc-abc")
        assert str(path).startswith(gettempdir())

    def test_includes_agent_prefix(self):
        path = build_worktree_path("my-proc-id")
        assert "agent-" in path.name

    def test_includes_proc_id_in_name(self):
        path = build_worktree_path("clippy-style-needless-return-a1")
        assert "clippy-style-needless-return-a1" in path.name


class TestIntegrateBranch:
    def test_uses_merge_lock(self, tmp_path: Path):
        calls: list[str] = []
        main_git = SimpleNamespace(
            git_rebase_worktree_onto_main=lambda path, branch: calls.append(
                f"rebase:{branch}"
            ),
            git_merge_branch_to_main_ff=lambda branch: calls.append(f"merge:{branch}"),
        )
        lock_calls: list[str] = []

        class DummyLock:
            def __enter__(self):
                lock_calls.append("enter")
                return self

            def __exit__(self, exc_type, exc, tb):
                lock_calls.append("exit")
                return False

        runner = WorktreeTaskRunner(
            main_git=main_git,  # type: ignore[arg-type]
            merge_lock=DummyLock(),  # type: ignore[arg-type]
            refresh_state_from_main=lambda: None,
        )
        worktree_path = tmp_path / "wt"
        runner.integrate_branch("orch-proc-1", worktree_path)

        assert lock_calls == ["enter", "exit"]
        assert "rebase:orch-proc-1" in calls
        assert "merge:orch-proc-1" in calls


class TestCleanupWorktree:
    def test_removes_worktree_and_deletes_branch(self, tmp_path: Path):
        calls: list[str] = []
        main_git = SimpleNamespace(
            git_worktree_remove=lambda path: calls.append("remove"),
            git_branch_delete=lambda branch: calls.append("delete"),
        )
        runner = WorktreeTaskRunner(
            main_git=main_git,  # type: ignore[arg-type]
            merge_lock=Lock(),
            refresh_state_from_main=lambda: None,
        )
        runner.cleanup_worktree("orch-proc-1", tmp_path / "wt")

        assert "remove" in calls
        assert "delete" in calls

    def test_removes_worktree_first_then_deletes_branch(self, tmp_path: Path):
        order: list[str] = []
        main_git = SimpleNamespace(
            git_worktree_remove=lambda path: order.append("remove"),
            git_branch_delete=lambda branch: order.append("delete"),
        )
        runner = WorktreeTaskRunner(
            main_git=main_git,  # type: ignore[arg-type]
            merge_lock=Lock(),
            refresh_state_from_main=lambda: None,
        )
        runner.cleanup_worktree("orch-proc-1", tmp_path / "wt")

        assert order == ["remove", "delete"]

    def test_continues_on_remove_error(self, tmp_path: Path):
        order: list[str] = []
        main_git = SimpleNamespace(
            git_worktree_remove=lambda path: (_ for _ in ()).throw(
                RuntimeError("remove failed")
            ),
            git_branch_delete=lambda branch: order.append("delete"),
        )
        runner = WorktreeTaskRunner(
            main_git=main_git,  # type: ignore[arg-type]
            merge_lock=Lock(),
            refresh_state_from_main=lambda: None,
        )
        runner.cleanup_worktree("orch-proc-1", tmp_path / "wt")

        assert "delete" in order

    def test_continues_on_delete_error(self, tmp_path: Path):
        order: list[str] = []
        main_git = SimpleNamespace(
            git_worktree_remove=lambda path: order.append("remove"),
            git_branch_delete=lambda branch: (_ for _ in ()).throw(
                RuntimeError("delete failed")
            ),
        )
        runner = WorktreeTaskRunner(
            main_git=main_git,  # type: ignore[arg-type]
            merge_lock=Lock(),
            refresh_state_from_main=lambda: None,
        )
        runner.cleanup_worktree("orch-proc-1", tmp_path / "wt")

        assert "remove" in order


def _make_main_git(
    *,
    git_worktree_add_fn: Any = None,
    git_rebase_fn: Any = None,
    git_merge_fn: Any = None,
    git_remove_fn: Any = None,
    git_delete_fn: Any = None,
) -> Any:
    class M:
        def git_worktree_add(self, branch: str, path: Path) -> str:
            if git_worktree_add_fn:
                return git_worktree_add_fn(branch, path)
            path.mkdir(parents=True, exist_ok=True)
            return "ok"

        def git_rebase_worktree_onto_main(self, path: Path, branch: str) -> str:
            if git_rebase_fn:
                return git_rebase_fn(path, branch)
            return "ok"

        def git_merge_branch_to_main_ff(self, branch: str) -> str:
            if git_merge_fn:
                return git_merge_fn(branch)
            return "ok"

        def git_worktree_remove(self, path: Path) -> str:
            if git_remove_fn:
                return git_remove_fn(path)
            return "ok"

        def git_branch_delete(self, branch: str) -> str:
            if git_delete_fn:
                return git_delete_fn(branch)
            return "ok"

    return M()


def _failing_main_git(
    fail_on: str,
    exc: Exception,
    git_remove_fn: Any = None,
    git_delete_fn: Any = None,
    git_merge_fn: Any = None,
) -> Any:
    def _make(method_name: str, fallback: Any) -> Any:
        def fn(*args: object, **kwargs: object) -> Any:
            if method_name == fail_on:
                raise exc
            return fallback(*args, **kwargs)

        return fn

    return SimpleNamespace(
        git_worktree_add=_make(
            "git_worktree_add",
            lambda b, p: p.mkdir(parents=True, exist_ok=True) or "ok",
        ),
        git_rebase_worktree_onto_main=_make(
            "git_rebase_worktree_onto_main", lambda p, b: None
        ),
        git_merge_branch_to_main_ff=_make(
            "git_merge_branch_to_main_ff", git_merge_fn or (lambda b: None)
        ),
        git_worktree_remove=_make(
            "git_worktree_remove", git_remove_fn or (lambda p: None)
        ),
        git_branch_delete=_make("git_branch_delete", git_delete_fn or (lambda b: None)),
    )


@contextmanager
def _null_scope() -> Generator[None]:
    yield


def _make_runner(main_git: Any, refresh: Any = None) -> WorktreeTaskRunner:
    return WorktreeTaskRunner(
        main_git=main_git,
        merge_lock=Lock(),
        refresh_state_from_main=refresh or (lambda: None),
    )


class TestRunTaskSuccess:
    def test_returns_success_outcome_on_task_success(self):
        runner = _make_runner(_make_main_git())
        outcome = runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert outcome.success is True
        assert outcome.reason == "success"
        assert outcome.proc_id == "sig-a1"
        assert outcome.branch == "orch-sig-a1"

    def test_refresh_state_from_main_called_on_success(self):
        calls: list[str] = []
        runner = _make_runner(_make_main_git(), lambda: calls.append("refreshed"))
        runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert calls == ["refreshed"]

    def test_cleanup_called_on_success(self):
        calls: list[str] = []
        main_git = _make_main_git(
            git_remove_fn=lambda p: calls.append("remove") or "ok",
            git_delete_fn=lambda b: calls.append("delete") or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert "remove" in calls
        assert "delete" in calls

    def test_worktree_path_created_before_task_runs(self):
        created_order: list[str] = []
        main_git = _make_main_git(
            git_worktree_add_fn=lambda b, p: (
                created_order.append("worktree"),
                p.mkdir(parents=True, exist_ok=True),
                "ok",
            ),
        )
        runner = _make_runner(main_git)

        def task_fn() -> bool:
            created_order.append("task")
            return True

        runner.run_task("sig-a1", task_fn, lambda path: _null_scope())
        assert created_order == ["worktree", "task"]


class TestRunTaskFailure:
    def test_returns_worktree_create_failed_when_add_raises(self):
        main_git = _failing_main_git("git_worktree_add", RuntimeError("cannot create"))
        runner = _make_runner(main_git)
        outcome = runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert outcome.success is False
        assert outcome.reason == "worktree_create_failed"
        assert "sig-a1" in outcome.proc_id

    def test_no_cleanup_when_worktree_create_fails(self):
        calls: list[str] = []
        main_git = _failing_main_git(
            "git_worktree_add",
            RuntimeError("cannot create"),
            git_remove_fn=lambda p: calls.append("remove") or "ok",
            git_delete_fn=lambda b: calls.append("delete") or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert calls == []

    def test_returns_task_exception_when_task_fn_raises(self):
        runner = _make_runner(_make_main_git())

        def boom() -> bool:
            raise RuntimeError("boom")

        outcome = runner.run_task("sig-a1", boom, lambda path: _null_scope())
        assert outcome.success is False
        assert outcome.reason == "task_exception"

    def test_cleanup_called_when_task_fn_raises(self):
        calls: list[str] = []
        main_git = _make_main_git(
            git_remove_fn=lambda p: calls.append("remove") or "ok",
            git_delete_fn=lambda b: calls.append("delete") or "ok",
        )
        runner = _make_runner(main_git)

        def boom() -> bool:
            raise RuntimeError("boom")

        runner.run_task("sig-a1", boom, lambda path: _null_scope())
        assert "remove" in calls
        assert "delete" in calls

    def test_returns_task_failed_when_task_returns_false(self):
        runner = _make_runner(_make_main_git())
        outcome = runner.run_task("sig-a1", lambda: False, lambda path: _null_scope())
        assert outcome.success is False
        assert outcome.reason == "task_failed"

    def test_no_integration_when_task_returns_false(self):
        calls: list[str] = []
        main_git = _make_main_git(
            git_rebase_fn=lambda p, b: calls.append("rebase") or "ok",
            git_merge_fn=lambda b: calls.append("merge") or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("sig-a1", lambda: False, lambda path: _null_scope())
        assert "rebase" not in calls
        assert "merge" not in calls

    def test_returns_integrate_failed_when_rebase_raises(self):
        main_git = _failing_main_git(
            "git_rebase_worktree_onto_main", RuntimeError("rebase conflict")
        )
        runner = _make_runner(main_git)
        outcome = runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert outcome.success is False
        assert outcome.reason == "integrate_failed"

    def test_no_merge_when_rebase_raises(self):
        calls: list[str] = []
        main_git = _failing_main_git(
            "git_rebase_worktree_onto_main",
            RuntimeError("rebase conflict"),
            git_merge_fn=lambda b: calls.append("merge") or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert "merge" not in calls

    def test_cleanup_called_when_integration_fails(self):
        calls: list[str] = []
        main_git = _failing_main_git(
            "git_rebase_worktree_onto_main",
            RuntimeError("rebase conflict"),
            git_remove_fn=lambda p: calls.append("remove") or "ok",
            git_delete_fn=lambda b: calls.append("delete") or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("sig-a1", lambda: True, lambda path: _null_scope())
        assert "remove" in calls
        assert "delete" in calls


class TestGitOpsIntegration:
    def test_worktree_add_called_with_orch_branch(self):
        received: dict[str, Any] = {}
        main_git = _make_main_git(
            git_worktree_add_fn=lambda b, p: (
                received.__setitem__("branch", b),
                received.__setitem__("path", p),
                p.mkdir(parents=True, exist_ok=True),
                "ok",
            ),
        )
        runner = _make_runner(main_git)
        runner.run_task("my-proc-id", lambda: True, lambda path: _null_scope())
        assert received["branch"] == "orch-my-proc-id"
        assert "agent-" in received["path"].name

    def test_integration_rebase_receives_worktree_path_and_branch(self):
        received: dict[str, Any] = {}
        main_git = _make_main_git(
            git_rebase_fn=lambda p, b: (
                received.update({"path": p, "branch": b}) or "ok"
            ),
        )
        runner = _make_runner(main_git)
        runner.run_task("proc-abc", lambda: True, lambda path: _null_scope())
        assert received["branch"] == "orch-proc-abc"
        assert "agent-" in received["path"].name

    def test_integration_merge_receives_orch_branch(self):
        received_branch: list[str] = []
        main_git = _make_main_git(
            git_merge_fn=lambda b: received_branch.append(b) or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("proc-x", lambda: True, lambda path: _null_scope())
        assert received_branch == ["orch-proc-x"]

    def test_cleanup_remove_receives_worktree_path(self):
        received_path: list[Path] = []
        main_git = _make_main_git(
            git_remove_fn=lambda p: received_path.append(p) or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("proc-y", lambda: True, lambda path: _null_scope())
        assert len(received_path) == 1

    def test_cleanup_delete_receives_orch_branch(self):
        received_branch: list[str] = []
        main_git = _make_main_git(
            git_delete_fn=lambda b: received_branch.append(b) or "ok",
        )
        runner = _make_runner(main_git)
        runner.run_task("proc-z", lambda: True, lambda path: _null_scope())
        assert received_branch == ["orch-proc-z"]
