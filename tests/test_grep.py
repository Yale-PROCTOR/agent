import pytest
from openhands.sdk.llm import TextContent
from openhands.tools.grep.definition import GrepAction

from agent.grep import CustomGrepExecutor


@pytest.mark.parametrize("use_ripgrep", [True, False])
def test_grep_content_format(tmp_path, use_ripgrep):
    file1 = tmp_path / "file1.txt"
    file1.write_text("hello world\nline 2\nhello again", encoding="utf-8")

    subdir = tmp_path / "subdir"
    subdir.mkdir()
    file2 = subdir / "file2.txt"
    file2.write_text("hello inside subdir", encoding="utf-8")

    executor = CustomGrepExecutor(working_dir=str(tmp_path))
    # Force the executor to use the specific implementation
    executor._ripgrep_available = use_ripgrep

    action = GrepAction(pattern="hello")
    observation = executor(action)

    content = observation.content[0]
    assert isinstance(content, TextContent)
    output_text = content.text

    # Assert relative paths
    assert "file1.txt:1:hello world" in output_text
    assert "file1.txt:3:hello again" in output_text
    assert "subdir/file2.txt:1:hello inside subdir" in output_text
    # Ensure absolute paths are NOT present
    assert str(file1) not in output_text


@pytest.mark.parametrize("use_ripgrep", [True, False])
def test_grep_include_filter(tmp_path, use_ripgrep):
    file1 = tmp_path / "file1.py"
    file1.write_text("def hello(): pass", encoding="utf-8")

    file2 = tmp_path / "file2.txt"
    file2.write_text("hello world", encoding="utf-8")

    executor = CustomGrepExecutor(working_dir=str(tmp_path))
    # Force the executor to use the specific implementation
    executor._ripgrep_available = use_ripgrep

    action = GrepAction(pattern="hello", include="*.py")
    observation = executor(action)

    content = observation.content[0]
    assert isinstance(content, TextContent)
    output_text = content.text

    # Assert relative paths
    assert "file1.py:1:def hello(): pass" in output_text
    assert "file2.txt" not in output_text
