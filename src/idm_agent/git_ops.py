from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, override

from git import Repo
from git.exc import InvalidGitRepositoryError
from openhands.sdk import (
    Action,
    LocalConversation,
    Observation,
    TextContent,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolExecutor
from pydantic import ConfigDict, Field

from idm_agent.utils import getLogger

logger = getLogger(__name__)


class Git:
    def __init__(self, project_dir: Path):
        self.project_dir: Path = project_dir

        try:
            self.repo = Repo(project_dir)

        except InvalidGitRepositoryError:
            self.repo = Repo.init(project_dir)

            ignore_list = [
                "target",
                "llm",
                "results",
                "*.bak",
                "*.d",
                "*.o",
                "*.tmp",
            ]
            gitignore = project_dir / ".gitignore"
            gitignore.write_text("\n".join(ignore_list), encoding="utf-8")

            self.repo.git.add(".")
            self.repo.git.commit(["-m", "Initial Commit"])
            logger.info(f"Created new repo in {project_dir}")

        if self.repo.head.is_detached:
            self.main_branch = ""
            logger.debug(f"Git repo in {project_dir} has detached HEAD")
        else:
            self.main_branch = self.repo.active_branch.name

        logger.debug(f"Git repo found in {project_dir}")

    def _comma_join(self, files: list[str]) -> str:
        return ", ".join(files)

    def git_status(self) -> str:
        return self.repo.git.status(["--porcelain", "--untracked-files=no"])

    def git_log(self) -> str:
        return self.repo.git.log(["--graph", "--oneline"])

    def git_add(self, files: list[str]) -> str:
        self.repo.git.add(files)
        return f"Files staged: {self._comma_join(files)}"

    def git_diff_unstaged(self) -> str:
        return self.repo.git.diff(["--no-color"])

    def git_restore_staged(self, files: list[str]) -> str:
        self.repo.git.restore(["--staged", *files])
        return f"Staged files restored: {self._comma_join(files)}"

    def git_restore_unstaged(self, files: list[str]) -> str:
        self.repo.git.restore(files)
        return f"Unstaged files restored: {self._comma_join(files)}"

    def commit_all(self, message: str) -> bool:
        """Commit everything that is not ignored; False if there was nothing to do.

        Worktrees start from HEAD, so state that only lives in the working tree
        would be missing from them.
        """
        self.repo.git.add("-A")
        if not self.repo.index.diff("HEAD"):
            return False

        self.repo.git.commit(["--no-verify", "-m", message])
        logger.info(f"Committed the working tree: {message}")
        return True

    def git_commit(self, message: str) -> str:
        staged_changes = self.repo.index.diff("HEAD")

        if staged_changes:
            commit = self.repo.index.commit(message)
            return f"Staged files committed with hash: {commit.hexsha[:7]}"
        return "Nothing to commit"

    def git_worktree_add(self, branch: str, path: Path) -> str:
        self.repo.git.worktree(["add", "-b", branch, path.as_posix(), self.main_branch])
        return f"Worktree created: branch={branch}, path={path}"

    def git_worktree_remove(self, path: Path) -> str:
        self.repo.git.worktree(["remove", "--force", path.as_posix()])
        return f"Worktree removed: {path}"

    def git_branch_delete(self, branch: str) -> str:
        self.repo.git.branch(["-D", branch])
        return f"Branch deleted: {branch}"

    def git_rebase_worktree_onto_main(self, worktree_path: Path, branch: str) -> str:
        worktree_repo = Repo(worktree_path)
        worktree_repo.git.rebase([self.main_branch])
        return f"Worktree rebased onto main: branch={branch}, path={worktree_path}"

    def git_rebase_branch_onto_main(self, branch: str) -> str:
        previous_branch = None
        if not self.repo.head.is_detached:
            previous_branch = self.repo.active_branch.name
        try:
            self.repo.git.checkout([branch])
            self.repo.git.rebase([self.main_branch])
            return f"Branch rebased: {branch} onto main"
        finally:
            if previous_branch and previous_branch != branch:
                self.repo.git.checkout([previous_branch])

    def git_merge_branch_to_main_ff(self, branch: str) -> str:
        previous_branch = None
        if not self.repo.head.is_detached:
            previous_branch = self.repo.active_branch.name
        try:
            self.repo.git.checkout([self.main_branch])
            self.repo.git.merge(["--ff-only", branch])
            return f"Branch merged fast-forward into main: {branch}"
        finally:
            if previous_branch and previous_branch != self.main_branch:
                self.repo.git.checkout([previous_branch])

    def git_rebase_continue(self, worktree_path: Path | None = None) -> str:
        repo = Repo(worktree_path) if worktree_path else self.repo
        repo.git.rebase(["--continue"], env={"GIT_EDITOR": "true"})
        return "Rebase continued successfully"

    def git_rebase_abort(self, worktree_path: Path | None = None) -> str:
        repo = Repo(worktree_path) if worktree_path else self.repo
        repo.git.rebase(["--abort"])
        return "Rebase aborted"

    def git_get_unmerged_files(self) -> list[str]:
        output = self.repo.git.diff(["--name-only", "--diff-filter=U"])
        return output.splitlines() if output else []


class GitAction(Action):
    """Base action class"""


class GitObservation(Observation):
    """Shared output schema"""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    message: str = Field(description="output of the git operation", default="")

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [TextContent(text=self.message)]


class GitExecutor[GitActionT](ToolExecutor[GitActionT, GitObservation]):
    """Base executor"""

    def __init__(self, project_dir: Path):
        self.git = Git(project_dir)

    @abstractmethod
    def get_message(self, action: GitActionT):
        raise NotImplementedError()

    def __call__(
        self,
        action: GitActionT,
        conversation: LocalConversation | None = None,
    ) -> GitObservation:
        try:
            message = self.get_message(action)
            return GitObservation(message=message)

        except Exception as e:
            logger.error("Exception occurred during git operation", exc_info=e)
            return GitObservation(message=str(e), is_error=True)


class GitTool(ToolDefinition[GitAction, GitObservation]):
    """Base tool"""

    @classmethod
    def create(
        cls,
        description: str,
        action_type: type[GitAction],
        executor: GitExecutor,
    ) -> Sequence[ToolDefinition[GitAction, GitObservation]]:
        return [
            cls(
                description=description,
                action_type=action_type,
                executor=executor,
            )
        ]


# git status
class GitStatusAction(GitAction):
    pass


class GitStatusExecutor(GitExecutor[GitStatusAction]):
    @override
    def get_message(self, action: GitStatusAction):
        return self.git.git_status()


class GitStatusTool(GitTool):
    pass


# git log
class GitLogAction(GitAction):
    pass


class GitLogExecutor(GitExecutor):
    @override
    def get_message(self, action: GitAction):
        return self.git.git_log()


class GitLogTool(GitTool):
    pass


# git add
class GitAddAction(GitAction):
    files: list[str] = Field(description="file paths to stage")


class GitAddExecutor(GitExecutor[GitAddAction]):
    @override
    def get_message(self, action: GitAddAction):
        return self.git.git_add(action.files)


class GitAddTool(GitTool):
    pass


# git diff unstaged
class GitDiffUnstagedAction(GitAction):
    pass


class GitDiffUnstagedExecutor(GitExecutor[GitDiffUnstagedAction]):
    @override
    def get_message(self, action: GitDiffUnstagedAction):
        return self.git.git_diff_unstaged()


class GitDiffUnstagedTool(GitTool):
    pass


# git restore staged
class GitRestoreStagedAction(GitAction):
    files: list[str] = Field(description="file paths to unstage")


class GitRestoreStagedExecutor(GitExecutor[GitRestoreStagedAction]):
    @override
    def get_message(self, action: GitRestoreStagedAction):
        return self.git.git_restore_staged(action.files)


class GitRestoreStagedTool(GitTool):
    pass


# git restore unstaged
class GitRestoreUnstagedAction(GitAction):
    files: list[str] = Field(description="file paths to restore")


class GitRestoreUnstagedExecutor(GitExecutor[GitRestoreUnstagedAction]):
    @override
    def get_message(self, action: GitRestoreUnstagedAction):
        return self.git.git_restore_unstaged(action.files)


class GitRestoreUnstagedTool(GitTool):
    pass


# git commit
class GitCommitAction(GitAction):
    message: str = Field(description="commit message")


class GitCommitExecutor(GitExecutor[GitCommitAction]):
    @override
    def get_message(self, action: GitCommitAction):
        return self.git.git_commit(action.message)


class GitCommitTool(GitTool):
    pass


# git rebase --continue
class GitRebaseContinueAction(GitAction):
    pass


class GitRebaseContinueExecutor(GitExecutor[GitRebaseContinueAction]):
    @override
    def get_message(self, action: GitRebaseContinueAction):
        return self.git.git_rebase_continue()


class GitRebaseContinueTool(GitTool):
    pass


# git rebase --abort
class GitRebaseAbortAction(GitAction):
    pass


class GitRebaseAbortExecutor(GitExecutor[GitRebaseAbortAction]):
    @override
    def get_message(self, action: GitRebaseAbortAction):
        return self.git.git_rebase_abort()


class GitRebaseAbortTool(GitTool):
    pass


_TOOL_INFO: dict[type[GitTool], tuple[type[GitAction], type[GitExecutor], str]] = {
    GitStatusTool: (
        GitStatusAction,
        GitStatusExecutor,
        "Shows the working tree status.",
    ),
    GitLogTool: (
        GitLogAction,
        GitLogExecutor,
        "Shows a concise graph of the commit log.",
    ),
    GitDiffUnstagedTool: (
        GitDiffUnstagedAction,
        GitDiffUnstagedExecutor,
        "Shows the exact diff of unstaged changes. Use this after editing files "
        "to verify your changes are correct before deciding you are finished.",
    ),
    GitAddTool: (
        GitAddAction,
        GitAddExecutor,
        "Adds the provided files to the staging area.",
    ),
    GitRestoreStagedTool: (
        GitRestoreStagedAction,
        GitRestoreStagedExecutor,
        "Restores the provided files from staged back to unstaged.",
    ),
    GitRestoreUnstagedTool: (
        GitRestoreUnstagedAction,
        GitRestoreUnstagedExecutor,
        "Restores the provided unstaged files to their last committed state. "
        "Be careful: this discards all unstaged changes in those files.",
    ),
    GitCommitTool: (
        GitCommitAction,
        GitCommitExecutor,
        "Commits the current staged changes with the given message.",
    ),
    GitRebaseContinueTool: (
        GitRebaseContinueAction,
        GitRebaseContinueExecutor,
        "Continues a rebase after conflicts have been resolved and added to the index.",
    ),
    GitRebaseAbortTool: (
        GitRebaseAbortAction,
        GitRebaseAbortExecutor,
        "Aborts an in-progress rebase.",
    ),
}

GIT_TOOLS_PROMPT = """\
## git tools

- You must use `git_diff_unstaged` to inspect the exact changes you have made
after editing files. This is much faster and cleaner than reloading the file
with the editor tools. Rely on this diff to verify your changes are correct
before deciding you are finished with an item.
"""

_DEFAULT_ENABLED: tuple[type[GitTool], ...] = (
    GitStatusTool,
    GitDiffUnstagedTool,
    GitRestoreUnstagedTool,
)


def _make_git_tools(
    conv_state,
    project_dir: Path,
    tool_classes: tuple[type[GitTool], ...] = _DEFAULT_ENABLED,
) -> Sequence[ToolDefinition]:
    tools = []

    for tool_cls in tool_classes:
        if tool_cls not in _TOOL_INFO:
            logger.error(f"Tool class not found: {tool_cls}")
            continue

        action_type, executor_cls, description = _TOOL_INFO[tool_cls]
        tools.extend(
            tool_cls.create(description, action_type, executor_cls(project_dir))
        )

    return tools


GIT_TOOLS = "git_tools"
register_tool(GIT_TOOLS, _make_git_tools)
