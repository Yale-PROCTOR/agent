from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from git import Repo
from git.exc import InvalidGitRepositoryError
from openhands.sdk import (
    Action,
    Observation,
    TextContent,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolExecutor
from pydantic import ConfigDict, Field

from agent.utils import getLogger

if TYPE_CHECKING:
    from openhands.sdk.conversation.state import ConversationState

logger = getLogger(__name__)


class Git:
    def __init__(self, project_dir: Path):
        self.project_dir = project_dir

        try:
            self.repo = Repo(project_dir)

        except InvalidGitRepositoryError:
            self.repo = Repo.init(project_dir)

            ignore_list = ["target", "llm", "results", "*.bak"]
            gitignore = project_dir / ".gitignore"
            gitignore.write_text("\n".join(ignore_list), encoding="utf-8")

            self.repo.git.add(".")
            self.repo.git.commit(["-m", "Initial Commit"])
            logger.info(f"Created new repo in {project_dir}")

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

    def git_commit(self, message: str) -> str:
        staged_changes = self.repo.index.diff("HEAD")

        if staged_changes:
            commit = self.repo.index.commit(message)
            return f"Staged files committed with hash: {commit.hexsha[:7]}"
        return "Nothing to commit"


class GitObservation(Observation):
    """Shared output schema for all git tools."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    message: str = Field(description="output of the git operation", default="")

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [TextContent(text=self.message)]


class GitStatusAction(Action):
    """Show the working tree status."""


class GitLogAction(Action):
    """Show a concise graph of the commit log."""


class GitDiffUnstagedAction(Action):
    """Show changes between working tree and index (unstaged changes)."""


class GitAddAction(Action):
    """Add files to the staging area."""

    files: list[str] = Field(description="file paths to stage")


class GitRestoreStagedAction(Action):
    """Restore staged files back to unstaged."""

    files: list[str] = Field(description="file paths to unstage")


class GitRestoreUnstagedAction(Action):
    """Restore unstaged files to their last committed state."""

    files: list[str] = Field(description="file paths to restore")


class GitCommitAction(Action):
    """Commit currently staged changes."""

    message: str = Field(description="commit message")


_GIT_ACTIONS = (
    GitStatusAction
    | GitLogAction
    | GitDiffUnstagedAction
    | GitAddAction
    | GitRestoreStagedAction
    | GitRestoreUnstagedAction
    | GitCommitAction
)

_DESCRIPTIONS: dict[type[Action], str] = {
    GitStatusAction: "Shows the working tree status.",
    GitLogAction: "Shows a concise graph of the commit log.",
    GitDiffUnstagedAction: (
        "Shows the exact diff of unstaged changes. Use this after editing files "
        "to verify your changes are correct before deciding you are finished."
    ),
    GitAddAction: "Adds the provided files to the staging area.",
    GitRestoreStagedAction: "Restores the provided files from staged back to unstaged.",
    GitRestoreUnstagedAction: (
        "Restores the provided unstaged files to their last committed state. "
        "Be careful: this discards all unstaged changes in those files."
    ),
    GitCommitAction: "Commits the current staged changes with the given message.",
}

_DEFAULT_ENABLED: tuple[type[Action], ...] = (
    GitStatusAction,
    GitDiffUnstagedAction,
    GitRestoreUnstagedAction,
)

_GIT_TOOLS_PROMPT = """\
## git tools

- You must use `git_diff_unstaged` to inspect the exact changes you have made
after editing files. This is much faster and cleaner than reloading the file
with the editor tools. Rely on this diff to verify your changes are correct
before deciding you are finished with an item.

- In case you need to revert your changes, use the `git_restore_unstaged`.
Be careful, however, that this will revert all your unstaged changes and you
will have to redo them.
"""


class GitExecutor(ToolExecutor):
    """Stateful executor shared by all git tools."""

    def __init__(self, project_dir: Path):
        self.git = Git(project_dir)

    def __call__(
        self,
        action: object,
        conversation: object = None,
    ) -> GitObservation:
        try:
            if isinstance(action, GitStatusAction):
                message = self.git.git_status()

            elif isinstance(action, GitLogAction):
                message = self.git.git_log()

            elif isinstance(action, GitDiffUnstagedAction):
                message = self.git.git_diff_unstaged()

            elif isinstance(action, GitAddAction):
                message = self.git.git_add(action.files)

            elif isinstance(action, GitRestoreStagedAction):
                message = self.git.git_restore_staged(action.files)

            elif isinstance(action, GitRestoreUnstagedAction):
                message = self.git.git_restore_unstaged(action.files)

            elif isinstance(action, GitCommitAction):
                message = self.git.git_commit(action.message)

            else:
                msg = f"Unexpected action type: {type(action)}"
                raise TypeError(msg)

            return GitObservation(message=message)

        except Exception as e:
            logger.error("Exception occurred during git operation", exc_info=e)
            return GitObservation(message=str(e), is_error=True)


class GitTool(ToolDefinition[Action, GitObservation]):
    @classmethod
    def create(  # type: ignore[override]
        cls,
        action_type: type[Action],
        executor: GitExecutor,
    ) -> GitTool:
        return cls(
            description=_DESCRIPTIONS[action_type],
            action_type=action_type,
            observation_type=GitObservation,
            executor=executor,
        )


class GitToolSet(ToolDefinition):
    @classmethod
    def create(
        cls,
        conv_state: ConversationState | None = None,
        *,
        project_dir: Path,
        enabled: tuple[type[Action], ...] = _DEFAULT_ENABLED,
    ) -> Sequence[ToolDefinition]:
        executor = GitExecutor(project_dir)
        return [GitTool.create(action_type, executor) for action_type in enabled]


register_tool(GitToolSet.name, GitToolSet)
