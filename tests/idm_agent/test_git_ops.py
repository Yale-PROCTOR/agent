from __future__ import annotations

import re
from os import chdir
from pathlib import Path

import pytest
from git.exc import GitCommandError

from idm_agent.git_ops import (
    _DEFAULT_ENABLED,
    Git,
    GitAddAction,
    GitAddExecutor,
    GitCommitAction,
    GitCommitExecutor,
    GitDiffUnstagedAction,
    GitDiffUnstagedExecutor,
    GitObservation,
    GitRestoreStagedAction,
    GitRestoreStagedExecutor,
    GitRestoreUnstagedAction,
    GitRestoreUnstagedExecutor,
    GitStatusAction,
    GitStatusExecutor,
    GitTool,
    _make_git_tools,
)


def write_to_tmpfile(idx: int, msg: str) -> Path:
    tmp = Path(f"tmp_{idx}")
    with tmp.open("wt") as fp:
        fp.write(msg)

    return tmp


def get_initial_commit_msg() -> str:
    return "Initial Commit"


def match_log_line(commit_msg: str, line_msg: str) -> bool:
    exp_pat = r"\* \w{7} " + commit_msg
    match = re.match(exp_pat, line_msg)
    return match is not None


def test_Git_init(tmpdir):
    git = Git(tmpdir)
    assert git.repo is not None


def test_Git_init_detached_head(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    # Commit something to have a hash to checkout
    tmp = write_to_tmpfile(1, "content")
    git.git_add([tmp.as_posix()])
    git.git_commit("Initial Commit")

    # Detach HEAD
    commit_hash = git.repo.head.commit.hexsha
    git.repo.git.checkout(commit_hash)
    assert git.repo.head.is_detached

    # Re-initialize Git class in detached HEAD state
    git_detached = Git(Path(tmpdir))
    assert git_detached.repo is not None
    assert git_detached.main_branch == ""


def test_Git_detached_head_operations(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    # Setup repo with some history
    tmp = write_to_tmpfile(1, "initial")
    git.git_add([tmp.as_posix()])
    git.git_commit("Initial Commit")

    # Detach HEAD
    commit_hash = git.repo.head.commit.hexsha
    git.repo.git.checkout(commit_hash)
    assert git.repo.head.is_detached

    # 1. Test git_status
    tmp.write_text("modified")
    status = git.git_status()
    assert f"M {tmp}" in status

    # 2. Test git_add
    add_msg = git.git_add([tmp.as_posix()])
    assert f"Files staged: {tmp}" in add_msg
    assert f"M  {tmp}" in git.repo.git.status("--porcelain")

    # 3. Test git_log
    log = git.git_log()
    assert "Initial Commit" in log

    # 4. Test git_diff_unstaged
    tmp.write_text("modified again")
    diff = git.git_diff_unstaged()
    assert "+modified again" in diff


def test_Git_rebase_continue_detached(tmpdir):
    git_wrapper = Git(tmpdir)
    chdir(tmpdir)

    # 1. Setup base commit
    tmp = write_to_tmpfile(1, "base content\n")
    git_wrapper.git_add([tmp.as_posix()])
    git_wrapper.git_commit("Base Commit")

    # 2. Setup main change
    tmp.write_text("main change\n")
    git_wrapper.git_add([tmp.as_posix()])
    git_wrapper.git_commit("Main Commit")

    # 3. Setup feature change from base
    git_wrapper.repo.git.checkout("HEAD~1", b="feature")
    tmp.write_text("feature change\n")
    git_wrapper.git_add([tmp.as_posix()])
    git_wrapper.git_commit("Feature Commit")

    # 4. Attempt rebase main onto feature -> Conflict
    with pytest.raises(GitCommandError):
        git_wrapper.repo.git.rebase(git_wrapper.main_branch)

    assert git_wrapper.repo.head.is_detached
    assert "<<<<<<< HEAD" in tmp.read_text()

    # 5. Resolve conflict and continue
    tmp.write_text("resolved content\n")
    git_wrapper.git_add([tmp.as_posix()])

    msg = git_wrapper.git_rebase_continue()
    assert "continued successfully" in msg
    assert not git_wrapper.repo.head.is_detached
    assert git_wrapper.repo.active_branch.name == "feature"
    assert tmp.read_text() == "resolved content\n"


def test_Git_get_unmerged_files(tmpdir):
    git_wrapper = Git(tmpdir)
    chdir(tmpdir)

    # Setup base commit
    tmp1 = write_to_tmpfile(1, "base 1\n")
    tmp2 = write_to_tmpfile(2, "base 2\n")
    git_wrapper.git_add([tmp1.as_posix(), tmp2.as_posix()])
    git_wrapper.git_commit("Base Commit")

    # Change in main
    tmp1.write_text("main 1\n")
    git_wrapper.git_add([tmp1.as_posix()])
    git_wrapper.git_commit("Main Commit")

    # Change in feature
    git_wrapper.repo.git.checkout("HEAD~1", b="feature")
    tmp1.write_text("feature 1\n")
    git_wrapper.git_add([tmp1.as_posix()])
    git_wrapper.git_commit("Feature Commit")

    # Rebase main onto feature -> Conflict in tmp1
    with pytest.raises(GitCommandError):
        git_wrapper.repo.git.rebase(git_wrapper.main_branch)

    unmerged = git_wrapper.git_get_unmerged_files()
    assert unmerged == ["tmp_1"]


def test_Git_status(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)
    msg = git.git_status()
    assert msg == ""


def test_Git_log(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)
    msg = git.git_log()
    commit_msg = get_initial_commit_msg()
    assert match_log_line(commit_msg, msg)


def test_Git_add(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")
    tmp2 = write_to_tmpfile(2, "content")
    files = [tmp.as_posix(), tmp2.as_posix()]
    exp_msg = f"Files staged: {tmp}, {tmp2}"

    msg = git.git_add(files)
    assert msg == exp_msg


def test_Git_add_restore_staged_with_files(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")

    staged = [tmp.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp}"
    assert msg == exp_msg

    msg = git.git_restore_staged(staged)
    exp_msg = f"Staged files restored: {tmp}"
    assert msg == exp_msg

    msg = git.git_status()
    exp_msg = ""
    assert msg == exp_msg


def test_Git_add_restore_staged_all(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp1 = write_to_tmpfile(1, "content")
    tmp2 = write_to_tmpfile(2, "content")

    staged = [tmp1.as_posix(), tmp2.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp1}, {tmp2}"
    assert msg == exp_msg

    msg = git.git_restore_staged(["."])
    exp_msg = "Staged files restored: ."
    assert msg == exp_msg

    msg = git.git_status()
    exp_msg = ""
    assert msg == exp_msg


def test_Git_add_commit(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")

    staged = [tmp.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp}"
    assert msg == exp_msg

    commit_msg = f"Commit {tmp.name}"
    msg = git.git_commit(commit_msg)
    exp_starting_msg = "Staged files committed with hash: "
    assert msg.startswith(exp_starting_msg)

    commit_msg = f"Commit {tmp.name}"
    msg = git.git_commit(commit_msg)
    exp_msg = "Nothing to commit"
    assert msg == exp_msg


def test_Git_diff(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")

    staged = [tmp.as_posix()]
    git.git_add(staged)

    commit_msg = f"Commit {tmp.name}"
    git.git_commit(commit_msg)

    write_to_tmpfile(1, "new content")

    msg = git.git_diff_unstaged()
    assert f"diff --git a/{tmp} b/{tmp}" in msg
    assert "-content" in msg
    assert "+new content" in msg


def test_Git_add_commit_status_restore_unstaged_with_files_status(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")

    staged = [tmp.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp}"
    assert msg == exp_msg

    commit_msg = f"Commit {tmp.name}"
    msg = git.git_commit(commit_msg)
    exp_starting_msg = "Staged files committed with hash: "
    assert msg.startswith(exp_starting_msg)

    tmp.write_text("modify content")

    msg = git.git_status()
    exp_msg = f" M {tmp}"
    assert msg == exp_msg

    unstaged = [tmp.as_posix()]
    msg = git.git_restore_unstaged(unstaged)
    exp_msg = f"Unstaged files restored: {tmp}"
    assert msg == exp_msg

    msg = git.git_status()
    exp_msg = ""
    assert msg == exp_msg


def test_Git_add_commit_status_restore_unstaged_all_status(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp1 = write_to_tmpfile(1, "content")
    tmp2 = write_to_tmpfile(2, "content")

    staged = [tmp1.as_posix(), tmp2.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp1}, {tmp2}"
    assert msg == exp_msg

    commit_msg = f"Commit {tmp1.name}"
    msg = git.git_commit(commit_msg)
    exp_starting_msg = "Staged files committed with hash: "
    assert msg.startswith(exp_starting_msg)

    tmp1.write_text("modify content")
    tmp2.write_text("modify content")

    msg = git.git_status()
    exp_msg = f" M {tmp1}\n M {tmp2}"
    assert msg == exp_msg

    msg = git.git_restore_unstaged(["."])
    exp_msg = "Unstaged files restored: ."
    assert msg == exp_msg

    msg = git.git_status()
    exp_msg = ""
    assert msg == exp_msg


def test_Git_add_commit_log(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    tmp = write_to_tmpfile(1, "content")

    staged = [tmp.as_posix()]
    msg = git.git_add(staged)
    exp_msg = f"Files staged: {tmp}"
    assert msg == exp_msg

    tmp_commit_msg = f"Commit {tmp.name}"
    msg = git.git_commit(tmp_commit_msg)
    exp_starting_msg = "Staged files committed with hash: "
    assert msg.startswith(exp_starting_msg)

    msg = git.git_log()

    commit_msgs = [tmp_commit_msg, get_initial_commit_msg()]
    line_msgs = msg.splitlines()

    assert len(commit_msgs) == len(line_msgs)
    for commit_msg, line_msg in zip(commit_msgs, line_msgs, strict=True):
        assert match_log_line(commit_msg, line_msg)


def test_GitTools_create_default(tmpdir):
    tools = _make_git_tools(None, project_dir=Path(tmpdir))
    assert len(tools) == len(_DEFAULT_ENABLED)
    for tool, tool_ty in zip(tools, _DEFAULT_ENABLED, strict=True):
        assert isinstance(tool, GitTool)
        assert type(tool) is tool_ty


def test_GitTools_create_detached_head(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    # Setup detached HEAD
    tmp = write_to_tmpfile(1, "content")
    git.git_add([tmp.as_posix()])
    git.git_commit("Initial Commit")
    commit_hash = git.repo.head.commit.hexsha
    git.repo.git.checkout(commit_hash)
    assert git.repo.head.is_detached

    # This should not raise TypeError anymore
    tools = _make_git_tools(None, project_dir=Path(tmpdir))
    assert len(tools) > 0
    # Verify that the executor was initialized correctly
    # The first tool in _DEFAULT_ENABLED is GitStatusTool
    status_tool = tools[0]
    # We can check if the executor's git object is initialized
    # OpenHands tools wrap the executor, we need to get it back
    executor = status_tool.executor
    assert executor is not None and isinstance(executor, GitStatusExecutor)
    assert executor.git.repo is not None
    assert executor.git.main_branch == ""


def test_GitObservation_to_llm_content(tmpdir):
    chdir(tmpdir)
    executor = GitStatusExecutor(project_dir=Path(tmpdir))
    obs: GitObservation = executor(GitStatusAction())

    llm_content = obs.to_llm_content
    assert len(llm_content) == 1
    assert llm_content[0].text == ""


def test_GitStatusExecutor(tmpdir):
    chdir(tmpdir)
    executor = GitStatusExecutor(project_dir=Path(tmpdir))
    obs: GitObservation = executor(GitStatusAction())
    assert not obs.is_error
    assert obs.message == ""


def test_GitDiffUnstagedExecutor(tmpdir):
    chdir(tmpdir)
    executor = GitDiffUnstagedExecutor(project_dir=Path(tmpdir))

    tmp = write_to_tmpfile(1, "content")
    executor.git.git_add([tmp.as_posix()])
    executor.git.git_commit(f"Commit {tmp.name}")
    write_to_tmpfile(1, "new content")

    obs: GitObservation = executor(GitDiffUnstagedAction())
    assert not obs.is_error
    assert f"diff --git a/{tmp} b/{tmp}" in obs.message
    assert "-content" in obs.message
    assert "+new content" in obs.message


def test_GitRestoreUnstagedExecutor(tmpdir):
    chdir(tmpdir)
    executor = GitRestoreUnstagedExecutor(project_dir=Path(tmpdir))

    tmp = write_to_tmpfile(1, "content")
    executor.git.git_add([tmp.as_posix()])
    executor.git.git_commit(f"Commit {tmp.name}")
    write_to_tmpfile(1, "modified content")

    obs: GitObservation = executor(GitRestoreUnstagedAction(files=[tmp.as_posix()]))
    assert not obs.is_error
    assert obs.message == f"Unstaged files restored: {tmp}"


def test_GitExecutor_git_add_and_restore_staged(tmpdir):
    chdir(tmpdir)
    executor = GitAddExecutor(project_dir=Path(tmpdir))

    tmp = write_to_tmpfile(1, "content")

    obs: GitObservation = executor(GitAddAction(files=[tmp.as_posix()]))
    assert not obs.is_error
    assert obs.message == f"Files staged: {tmp}"

    executor = GitRestoreStagedExecutor(project_dir=Path(tmpdir))
    obs = executor(GitRestoreStagedAction(files=[tmp.as_posix()]))
    assert not obs.is_error
    assert obs.message == f"Staged files restored: {tmp}"


def test_GitCommitExecutor(tmpdir):
    chdir(tmpdir)
    executor = GitCommitExecutor(project_dir=Path(tmpdir))

    tmp = write_to_tmpfile(1, "content")
    executor.git.git_add([tmp.as_posix()])

    obs: GitObservation = executor(GitCommitAction(message="test commit"))
    assert not obs.is_error
    assert obs.message.startswith("Staged files committed with hash: ")

    obs = executor(GitCommitAction(message="nothing"))
    assert not obs.is_error
    assert obs.message == "Nothing to commit"


def test_Git_worktree_add_and_remove(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    worktree_path = Path(tmpdir) / "wt-feature"
    branch = "feature-wt"

    msg = git.git_worktree_add(branch, worktree_path)
    assert msg == f"Worktree created: branch={branch}, path={worktree_path}"
    assert worktree_path.exists()

    msg = git.git_worktree_remove(worktree_path)
    assert msg == f"Worktree removed: {worktree_path}"
    assert not worktree_path.exists()

    msg = git.git_branch_delete(branch)
    assert msg == f"Branch deleted: {branch}"
    assert branch not in [head.name for head in git.repo.heads]


def test_Git_rebase_and_merge_ff(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    worktree_path = Path(tmpdir) / "wt-rebase"
    branch = "feature-rebase"
    git.git_worktree_add(branch, worktree_path)

    worktree_git = Git(worktree_path)
    work_file = worktree_path / "feature.txt"
    work_file.write_text("feature content")
    worktree_git.git_add([work_file.as_posix()])
    worktree_git.git_commit("feature commit")

    msg = git.git_rebase_worktree_onto_main(worktree_path, branch)
    assert msg == f"Worktree rebased onto main: branch={branch}, path={worktree_path}"

    msg = git.git_merge_branch_to_main_ff(branch)
    assert msg == f"Branch merged fast-forward into main: {branch}"

    assert (Path(tmpdir) / "feature.txt").exists()

    git.git_worktree_remove(worktree_path)
    git.git_branch_delete(branch)


def test_Git_rebase_branch_onto_main_detached(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    # Initial setup
    tmp = write_to_tmpfile(1, "initial")
    git.git_add([tmp.as_posix()])
    git.git_commit("Initial Commit")

    # Create a branch
    branch = "feature"
    git.repo.git.checkout("-b", branch)
    tmp.write_text("feature change")
    git.git_add([tmp.as_posix()])
    git.git_commit("Feature Commit")

    # Detach HEAD on main repo
    git.repo.git.checkout("HEAD~1")
    assert git.repo.head.is_detached

    # Re-init Git wrapper
    git_detached = Git(Path(tmpdir))

    # Calling git_rebase_branch_onto_main should not raise TypeError
    # It might fail with GitCommandError because main_branch is "", but not TypeError
    with pytest.raises((GitCommandError, ValueError)):
        git_detached.git_rebase_branch_onto_main(branch)


def test_Git_merge_branch_to_main_ff_detached(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)

    # Initial setup
    tmp = write_to_tmpfile(1, "initial")
    git.git_add([tmp.as_posix()])
    git.git_commit("Initial Commit")

    # Create a branch
    branch = "feature"
    git.repo.git.checkout("-b", branch)
    tmp.write_text("feature change")
    git.git_add([tmp.as_posix()])
    git.git_commit("Feature Commit")

    # Detach HEAD
    git.repo.git.checkout("HEAD~1")
    assert git.repo.head.is_detached

    # Re-init Git wrapper
    git_detached = Git(Path(tmpdir))

    # Calling git_merge_branch_to_main_ff should not raise TypeError
    with pytest.raises((GitCommandError, ValueError)):
        git_detached.git_merge_branch_to_main_ff(branch)


@pytest.fixture
def git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "tester")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "tester@example.com")


def test_Git_commit_all_commits_a_dirty_tree(tmp_path: Path, git_identity: None):
    git = Git(tmp_path)
    (tmp_path / "tracked.rs").write_text("fn main() {}")
    git.git_add(["tracked.rs"])
    git.git_commit("add tracked")

    (tmp_path / "tracked.rs").write_text("fn main() { 1; }")
    (tmp_path / "new.rs").write_text("pub fn f() {}")

    assert git.commit_all("baseline") is True

    assert git.git_status() == ""
    assert not git.repo.untracked_files
    assert git.repo.head.commit.message.strip() == "baseline"


def test_Git_commit_all_is_a_noop_on_a_clean_tree(tmp_path: Path, git_identity: None):
    git = Git(tmp_path)
    head = git.repo.head.commit.hexsha

    assert git.commit_all("baseline") is False

    assert git.repo.head.commit.hexsha == head


def test_Git_commit_all_respects_gitignore(tmp_path: Path, git_identity: None):
    git = Git(tmp_path)
    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "artifact").write_text("x")
    (tmp_path / "dep.d").write_text("x")
    (tmp_path / "obj.o").write_text("x")
    (tmp_path / "scratch.tmp").write_text("x")
    (tmp_path / "keep.rs").write_text("pub fn f() {}")

    assert git.commit_all("baseline") is True

    tracked = git.repo.git.ls_files().splitlines()
    assert "keep.rs" in tracked
    assert not any(name.startswith("target/") for name in tracked)
    assert "dep.d" not in tracked
    assert "obj.o" not in tracked
    assert "scratch.tmp" not in tracked


def test_Git_commit_all_on_an_existing_repo_with_history(
    tmp_path: Path, git_identity: None
):
    first = Git(tmp_path)
    (tmp_path / "a.rs").write_text("1")
    first.git_add(["a.rs"])
    first.git_commit("add a")
    (tmp_path / "a.rs").write_text("2")

    reopened = Git(tmp_path)

    assert reopened.commit_all("baseline") is True
    assert reopened.repo.head.commit.parents[0].message.strip() == "add a"
