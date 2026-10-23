from pathlib import Path

import pytest
from openhands.sdk.llm import TextContent
from openhands.tools.glob.definition import GlobAction, GlobObservation

from idm_agent.glob import CustomGlobExecutor


@pytest.mark.parametrize("use_ripgrep", [True, False])
def test_glob_relative_paths(tmp_path, use_ripgrep):
    file1 = tmp_path / "file1.txt"
    file1.write_text("content1", encoding="utf-8")

    subdir = tmp_path / "subdir"
    subdir.mkdir()
    file2 = subdir / "file2.txt"
    file2.write_text("content2", encoding="utf-8")

    executor = CustomGlobExecutor(working_dir=str(tmp_path))
    executor._ripgrep_available = use_ripgrep

    action = GlobAction(pattern="**/*.txt")
    observation = executor(action)

    assert isinstance(observation, GlobObservation)

    assert "file1.txt" in observation.files
    assert "subdir/file2.txt" in observation.files

    for file_path in observation.files:
        assert not Path(file_path).is_absolute()

    content = observation.content[0]
    assert isinstance(content, TextContent)
    content_text = content.text

    assert "file1.txt" in content_text
    assert "subdir/file2.txt" in content_text

    # The entire content text should not contain the absolute path
    # This covers both the file list and the header message
    assert str(tmp_path) not in content_text

    lines = content_text.strip().split("\n")
    file_lines = [line.lstrip() for line in lines if line.endswith(".txt")]
    for line in file_lines:
        assert not line.startswith("/")
        assert str(tmp_path) not in line
