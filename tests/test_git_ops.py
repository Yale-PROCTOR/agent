import re
from os import chdir
from pathlib import Path

from agent.git_ops import Git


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
