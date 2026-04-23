from __future__ import annotations

import re
from os import chdir
from pathlib import Path

from agent.git_ops import (
    _DEFAULT_ENABLED,
    Git,
    GitAddAction,
    GitAddExecutor,
    GitAddTool,
    GitCommitAction,
    GitCommitExecutor,
    GitCommitTool,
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


def test_GitTools_create_custom_enabled(tmpdir):
    enabled_tools = (GitAddTool, GitCommitTool)
    tools = _make_git_tools(None, project_dir=Path(tmpdir), tool_classes=enabled_tools)
    assert len(tools) == 2
    assert tools[0].action_type is GitAddAction
    assert tools[1].action_type is GitCommitAction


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


def ensure_main_branch(git: Git):
    try:
        branch_name = git.repo.active_branch.name
    except Exception:
        branch_name = ""

    if branch_name != "main":
        git.repo.git.branch(["-M", "main"])


def test_Git_worktree_add_and_remove(tmpdir):
    git = Git(tmpdir)
    chdir(tmpdir)
    ensure_main_branch(git)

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
    ensure_main_branch(git)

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
