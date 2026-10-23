from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from pathlib import Path
from tempfile import gettempdir
from time import time_ns
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict

from idm_agent.git_ops import Git
from idm_agent.utils import getLogger

logger = getLogger(__name__)

TaskFailureReason = Literal[
    "success",
    "worktree_create_failed",
    "task_exception",
    "task_failed",
    "integrate_failed",
]


class TaskOutcome(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    proc_id: str
    branch: str
    success: bool
    reason: TaskFailureReason


def safe_ref_part(raw: str) -> str:
    raw = raw.replace("/", ".")
    allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
    safe = "".join(ch if ch in allowed else "-" for ch in raw)
    safe = safe.strip("-.")
    return safe or "task"


def build_branch_name(proc_id: str) -> str:
    return f"br-{safe_ref_part(proc_id)}"


def build_worktree_path(
    proc_id: str,
    parent: Path | None = None,
    hidden: bool = False,
) -> Path:
    safe = safe_ref_part(proc_id)
    parent = parent or Path(gettempdir())
    prefix = "." if hidden else ""
    return parent / f"{prefix}wt-{safe}-{time_ns()}"


class WorktreeTaskRunner:
    def __init__(
        self,
        main_git: Git,
        merge_lock: Any,
        worktree_parent: Path | None = None,
    ):
        self.main_git: Git = main_git
        self.merge_lock: Any = merge_lock
        self.worktree_parent: Path | None = worktree_parent

    def integrate_branch(
        self,
        branch: str,
        worktree_path: Path,
        conflict_resolution_fn: Callable[[Path], bool] | None = None,
        check_fn: Callable[[], bool] | None = None,
    ):
        with self.merge_lock:
            try:
                msg = self.main_git.git_rebase_worktree_onto_main(worktree_path, branch)
                logger.info(msg)
            except Exception as e:
                logger.warning(f"Rebase conflict detected for {branch}: {e}")
                if conflict_resolution_fn:
                    success = conflict_resolution_fn(worktree_path)
                    if not success:
                        self.main_git.git_rebase_abort(worktree_path)
                        raise RuntimeError(
                            f"Conflict resolution failed for {branch}"
                        ) from e
                    logger.info(f"Conflict resolution succeeded for {branch}")
                else:
                    self.main_git.git_rebase_abort(worktree_path)
                    raise e

            if check_fn:
                logger.info(f"Running post-rebase check for {branch}")
                if not check_fn():
                    raise RuntimeError(f"Post-rebase check failed for {branch}")

            msg = self.main_git.git_merge_branch_to_main_ff(branch)
            logger.info(msg)

    def cleanup_worktree(self, branch: str, worktree_path: Path):
        errors = []
        try:
            msg = self.main_git.git_worktree_remove(worktree_path)
            logger.info(msg)
        except Exception as e:
            errors.append(e)

        try:
            msg = self.main_git.git_branch_delete(branch)
            logger.info(msg)
        except Exception as e:
            errors.append(e)

        if errors:
            logger.warning(f"Cleanup encountered errors for {branch}: {errors}")

    def run_task(
        self,
        proc_id: str,
        task_fn: Callable[[], bool],
        worktree_scope_factory: Callable[[Path], AbstractContextManager[None]],
        conflict_resolution_fn: Callable[[Path], bool] | None = None,
        post_rebase_check_fn: Callable[[], bool] | None = None,
    ) -> TaskOutcome:
        branch = build_branch_name(proc_id)
        worktree_path = build_worktree_path(
            proc_id,
            parent=self.worktree_parent or self.main_git.project_dir.parent,
            hidden=True,
        )
        created = False

        try:
            msg = self.main_git.git_worktree_add(branch, worktree_path)
            logger.info(msg)
            created = True

        except Exception as e:
            reason = "worktree_create_failed"
            logger.error(f"Worktree task failed: {proc_id=}, {reason=}", exc_info=e)
            return TaskOutcome(
                proc_id=proc_id,
                branch=branch,
                success=False,
                reason=reason,
            )

        try:
            with worktree_scope_factory(worktree_path):
                try:
                    success = task_fn()
                except Exception as e:
                    reason = "task_exception"
                    logger.error(
                        f"Worktree task failed: {proc_id=}, {reason=}", exc_info=e
                    )
                    return TaskOutcome(
                        proc_id=proc_id,
                        branch=branch,
                        success=False,
                        reason=reason,
                    )

                if not success:
                    reason = "task_failed"
                    logger.warning(f"Worktree task failed: {proc_id=}, {reason=}")
                    return TaskOutcome(
                        proc_id=proc_id,
                        branch=branch,
                        success=False,
                        reason=reason,
                    )

                try:
                    self.integrate_branch(
                        branch,
                        worktree_path,
                        conflict_resolution_fn=conflict_resolution_fn,
                        check_fn=post_rebase_check_fn,
                    )
                except Exception as e:
                    reason = "integrate_failed"
                    logger.error(
                        f"Worktree task failed: {proc_id=}, {reason=}", exc_info=e
                    )
                    return TaskOutcome(
                        proc_id=proc_id,
                        branch=branch,
                        success=False,
                        reason=reason,
                    )

            return TaskOutcome(
                proc_id=proc_id,
                branch=branch,
                success=True,
                reason="success",
            )

        finally:
            if created:
                self.cleanup_worktree(branch, worktree_path)
