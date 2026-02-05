from pathlib import Path
from typing import Any

from git import Repo
from git.exc import InvalidGitRepositoryError
from strands.tools import tool

from agent.utils import getLogger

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
            self.repo.git.commit(["-m", "initial commit"])
            logger.info(f"Created new repo in {project_dir}")

        logger.info(f"Git initialized successfully in {project_dir}")

    def _comma_join(self, files: list[str]) -> str:
        return ", ".join(files)

    def git_status(self) -> str:
        return self.repo.git.status(["--porcelain", "--untracked-files=no"])

    def git_log(self) -> str:
        return self.repo.git.log(["--graph", "--oneline"])

    def git_add(self, files: list[str]) -> str:
        self.repo.git.add(files)
        return f"Files staged: {self._comma_join(files)}"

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


class GitTools:
    def __init__(self, project_dir: Path, filename: str):
        self.gitc = Git(project_dir)
        self.filename = filename

    git_tools_prompt = """\
    >> git tools <<

    - The goal of the git tools is to incrementally commit positive changes, so that
      the current project state is incrementally improved and required rollbacks are
      limited to the current uncommitted changes.

    - After **every positive change** that resolves a lint and does not introduce any
      error, you **must** use `git_add` and `git_commit` to record that change.

    - If you need to revert any changes, you **should** use the `git_restore_staged`
      `git_restore_unstaged` to revert staged (after `git_add`) or unstaged changes."""

    def get_tools(self) -> list[Any]:
        return [
            self.git_status,
            self.git_log,
            self.git_add,
            self.git_restore_staged,
            self.git_restore_unstaged,
            self.git_commit,
        ]

    @tool
    def git_status(self) -> str:
        """Shows the working tree status"""
        return self.gitc.git_status()

    @tool
    def git_log(self) -> str:
        """Shows a concise graph of the commit logs"""
        return self.gitc.git_log()

    @tool
    def git_add(self) -> str:
        """Adds the current file to the staging area"""
        return self.gitc.git_add([self.filename])

    @tool
    def git_restore_staged(self) -> str:
        """Restores the current file only if it is staged"""
        return self.gitc.git_restore_staged([self.filename])

    @tool
    def git_restore_unstaged(self) -> str:
        """Restores the current file only if it is not staged yet"""
        return self.gitc.git_restore_unstaged([self.filename])

    @tool
    def git_commit(self, message: str) -> str:
        """Commits the current staged changes"""
        return self.gitc.git_commit(message)
