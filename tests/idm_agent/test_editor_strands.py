import os
import shutil
from pathlib import Path

import pytest

from idm_agent.editor_strands import (
    Editor,
    StrandsEditorFindLineAction,
    StrandsEditorFindLineExecutor,
    StrandsEditorInsertAction,
    StrandsEditorInsertExecutor,
    StrandsEditorInsertFunDocAction,
    StrandsEditorInsertFunDocExecutor,
    StrandsEditorObservation,
    StrandsEditorPatternReplaceAction,
    StrandsEditorPatternReplaceExecutor,
    StrandsEditorStrReplaceAction,
    StrandsEditorStrReplaceExecutor,
    StrandsEditorUndoEditAction,
    StrandsEditorUndoEditExecutor,
    StrandsEditorViewAction,
    StrandsEditorViewExecutor,
)


@pytest.fixture
def temp_file(tmp_path):
    file_path: Path = tmp_path / "test_file.txt"

    file_path.write_text("Line 1\nLine 2\nLine 3\nTest Pattern\nLine 5\n")
    yield file_path

    backup_path = Path(f"{file_path}.bak")
    backup_path.unlink(missing_ok=True)


@pytest.fixture
def temp_dir(tmp_path):
    file: Path = tmp_path / "file_0.txt"
    file.write_text("Content 0")

    subdir: Path = tmp_path / "subdir"
    subdir.mkdir()
    subfile = subdir / "file_1.txt"
    subfile.write_text("Content 1")

    yield tmp_path

    file.unlink(missing_ok=True)
    subfile.unlink(missing_ok=True)
    subdir.rmdir()


@pytest.fixture
def editor():
    return Editor()


def check(obs: StrandsEditorObservation) -> tuple[bool, str]:
    return obs.is_error, obs.text


class TestEditorUtilFunctions:
    def test__get_path_id(self, editor, temp_file):
        pathid = editor._get_path_id(temp_file)
        name, mtime_ns, size_st = pathid.split("::")
        assert Path(name) == temp_file
        assert int(mtime_ns)
        assert int(size_st)

        non_existent_file = temp_file / "non-existent"
        pathid = editor._get_path_id(non_existent_file)
        name, mtime_ns, size_st = pathid.split("::")
        assert Path(name) == non_existent_file
        assert int(mtime_ns) == 0
        assert int(size_st) == 0

    def test__save_content(self, editor):
        path = Path("/test/path.txt")
        content = "Test content"

        assert editor._get_last_content(path) is None
        editor._save_content(path, content)
        assert editor._get_last_content(path) == content

    def test__get_content(self, editor, temp_file):
        assert editor._get_last_content(temp_file) is None
        content = editor._get_content(temp_file)
        exp = "Line 1\nLine 2\nLine 3\nTest Pattern\nLine 5\n"
        assert content == exp

    def test__get_content_when_externally_modified(self, editor, temp_file):
        assert editor._get_last_content(temp_file) is None
        content = editor._get_content(temp_file)
        exp = "Line 1\nLine 2\nLine 3\nTest Pattern\nLine 5\n"
        assert content == exp

        new_content = "new content"
        temp_file.write_text(new_content)
        new_ed_content = editor._get_content(temp_file)
        assert new_ed_content == new_content

    def test__find_context_line_exact_match(self, editor):
        content = "Line 1\nLine 2\nSpecial Line\nLine 4\n"
        line_num = editor._find_context_line(content, "Special Line")
        assert line_num == 2

    def test__find_context_line_fuzzy_match(self, editor):
        content = "Line 1\nLine 2\nSpecial Test Line\nLine 4\n"
        # Should match "Special Test Line"
        line_num = editor._find_context_line(content, "Special Line", fuzzy=True)
        assert line_num == 2

    def test__find_context_line_no_match(self, editor):
        content = "Line 1\nLine 2\nLine 3\n"
        line_num = editor._find_context_line(content, "Not Present")
        assert line_num == -1

    def test__validate_pattern(self, editor):
        assert editor._validate_pattern(r"test\d+") is True
        assert editor._validate_pattern(r"test[") is False

    def test__validate_args_valid_commands(self, editor):
        for command in editor.valid_commands:
            assert editor._validate_args(command, Path("/tmp/file.txt")) is None

    def test__validate_args_invalid_command(self, editor):
        path = Path("/tmp/file.txt")

        empty_command_msg = "Command is required"
        with pytest.raises(ValueError, match=empty_command_msg):
            editor._validate_args("", path)

        invalid_command = "invalid"
        invalid_command_msg = (
            f"Unknown command: {invalid_command}. "
            f"Valid commands: {', '.join(editor.valid_commands)}"
        )
        with pytest.raises(ValueError, match=invalid_command_msg):
            editor._validate_args(invalid_command, path)

    def test__validate_args_allowed_path(self, temp_dir):
        target_dir = temp_dir
        other_dir = temp_dir.parent / "other_dir"
        target_file = temp_dir / "target.txt"
        other_file = temp_dir / "other.txt"

        cmd = "view"

        editor = Editor()
        assert editor._validate_args(cmd, target_file) is None

        editor = Editor(allowed_files=[target_file])
        assert editor._validate_args(cmd, target_file) is None

        editor = Editor(allowed_files=[other_file])
        with pytest.raises(ValueError, match=f"Access is denied to {target_file}"):
            editor._validate_args(cmd, target_file)

        editor = Editor(allowed_dirs=[target_dir])
        assert editor._validate_args(cmd, target_file) is None

        editor = Editor(allowed_dirs=[other_dir])
        with pytest.raises(ValueError, match=f"Access is denied to {target_file}"):
            editor._validate_args(cmd, target_file)


class TestEditorDirectCalls:
    def test_view_file(self, editor, temp_file):
        temp_file_content = "Line 1\nLine 2\nLine 3\nTest Pattern\nLine 5\n"
        is_error, text = check(editor.view(path=temp_file))

        assert not is_error, text
        assert text == f"File content:\n{temp_file_content}"

    def test_view_file_with_range(self, editor, temp_file):
        is_error, text = check(
            editor.view(
                path=temp_file,
                view_range=[1, 3],
            )
        )

        assert not is_error, text
        assert "File content:" in text

    def test_view_directory(self, editor, temp_dir):
        is_error, text = check(
            editor.view(
                path=temp_dir,
            )
        )
        temp_dir_str = "file_0.txt\nsubdir/file_1.txt"

        assert not is_error, text
        assert text == f"Directory content:\n{temp_dir_str}"

    def test_backup_created_by_default(self, editor, temp_file):
        # Ensure env var is not set
        if "EDITOR_DISABLE_BACKUP" in os.environ:
            del os.environ["EDITOR_DISABLE_BACKUP"]

        is_error, text = check(
            editor.str_replace(
                path=temp_file,
                old_str="Line 3",
                new_str="REPLACED LINE",
            )
        )

        assert not is_error, text
        backup_path = Path(f"{temp_file}.bak")
        assert backup_path.exists()

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    def test_str_replace(self, editor, temp_file, disable_backup):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        is_error, text = check(
            editor.str_replace(
                path=temp_file,
                old_str="Line 3",
                new_str="REPLACED LINE",
            )
        )

        assert not is_error, text
        assert text == f"Replaced 1 occurrences in {temp_file}"

        content = temp_file.read_text()
        assert "REPLACED LINE" in content, content
        assert "Line 3" not in content, content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    def test_pattern_replace(self, editor, temp_file, disable_backup):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        is_error, text = check(
            editor.pattern_replace(
                path=temp_file,
                pattern=r"Test\s+Pattern",
                new_str="PATTERN REPLACED",
            )
        )

        assert not is_error, text
        assert text == f"Replaced 1 pattern matches in {temp_file}"

        content = temp_file.read_text()
        assert "PATTERN REPLACED" in content, content
        assert "Test Pattern" not in content, content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    def test_insert_with_line_num(self, editor, temp_file, disable_backup):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        is_error, text = check(
            editor.insert(
                path=temp_file,
                insert_line=2,
                new_str="INSERTED BEFORE LINE",
            )
        )

        assert not is_error, text
        assert text == f"Text inserted at line 2 in {temp_file}"

        content = temp_file.read_text()
        # editor inserts the line at position 3,
        # changing the original file structure
        assert "Line 1\nINSERTED BEFORE LINE\nLine 2" in content, content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    def test_insert_with_line_num_as_string(self, editor, temp_file, disable_backup):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        is_error, text = check(
            editor.insert(
                path=temp_file,
                insert_line="2",
                new_str="INSERTED BEFORE LINE",
            )
        )

        assert not is_error, text
        assert text == f"Text inserted at line 2 in {temp_file}"

        content = temp_file.read_text()
        # editor inserts the line at position 3,
        # changing the original file structure
        assert "Line 1\nINSERTED BEFORE LINE\nLine 2" in content, content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    def test_insert_with_search_str(self, editor, temp_file, disable_backup):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        is_error, text = check(
            editor.insert(
                path=temp_file,
                insert_line="Line 2",
                new_str="INSERTED BEFORE SEARCH",
            )
        )

        line = 2
        assert not is_error, text
        assert text == (
            f"Provided insert_line found at line {line}\n"
            f"Text inserted at line {line} in {temp_file}"
        )

        content = temp_file.read_text()
        assert "Line 1\nINSERTED BEFORE SEARCH\nLine 2" in content, content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    @pytest.mark.parametrize("disable_backup", ["true", "false"])
    @pytest.mark.parametrize("fun_sig_structure", ["single-line", "multi-line"])
    @pytest.mark.parametrize(
        [
            "fun_sig_line",
            "file_fun_fmt",
            "provided_doc_str_fmt",
            "exp_doc_str_line",
            "exp_content_fmt",
        ],
        [
            (
                6,
                "{fun_sig}\n{fun_body}",
                "{doc_str}",
                6,
                "{doc_str}\n{fun_sig}\n{fun_body}",
            ),
            (
                6,
                "{fun_sig}\n{fun_body}",
                "\n{doc_str}\n",
                6,
                "{doc_str}\n{fun_sig}\n{fun_body}",
            ),
            (
                7,
                "}}\n{fun_sig}\n{fun_body}\n",
                "  {doc_str} \n {attribute} \n {fun_sig}  ",
                7,
                "}}\n{doc_str}\n{fun_sig}\n{fun_body}\n",
            ),
            (
                7,
                "}}\n{fun_sig}\n{fun_body}\n",
                "  {doc_str} \n {attribute} \n {fun_sig}  ",
                7,
                "}}\n{doc_str}\n{fun_sig}\n{fun_body}\n",
            ),
            (
                8,
                "}}\n{attribute}\n{fun_sig}\n{fun_body}\n",
                "{doc_str}",
                7,
                "}}\n{doc_str}\n{attribute}\n{fun_sig}\n{fun_body}\n",
            ),
            (
                8,
                "}}\n{attribute}\n{fun_sig}\n{fun_body}\n",
                "  {doc_str} \n {attribute} \n {fun_sig}  ",
                7,
                "}}\n{doc_str}\n{attribute}\n{fun_sig}\n{fun_body}\n",
            ),
        ],
    )
    def test_insert_fun_doc(
        self,
        editor,
        temp_file,
        disable_backup,
        fun_sig_structure,
        file_fun_fmt,
        fun_sig_line,
        provided_doc_str_fmt,
        exp_doc_str_line,
        exp_content_fmt,
    ):
        os.environ["EDITOR_DISABLE_BACKUP"] = disable_backup

        fun_sig_structure_to_fun_sig = {
            "single-line": "pub(crate) fn good(){",
            "multi-line": "pub(crate) fn good(\nn1: i32,\nn2: i32,\n) -> u32:",
        }

        doc_str = "/// # Safety\n/// comment 1\n/// comment 2"
        attribute = "#[derive(debug)]"
        fun_sig = fun_sig_structure_to_fun_sig[fun_sig_structure]
        fun_body = "FUN BODY"

        with temp_file.open("at") as fp:
            content = file_fun_fmt.format(
                attribute=attribute,
                fun_sig=fun_sig,
                fun_body=fun_body,
            )
            fp.write(content)

        provided_doc_str = provided_doc_str_fmt.format(
            doc_str=doc_str,
            attribute=attribute,
            fun_sig=fun_sig,
        )

        is_error, text = check(
            editor.insert_fun_doc(
                path=temp_file,
                fun_sig=fun_sig,
                doc_str=provided_doc_str,
            )
        )

        assert not is_error, text
        assert text == (
            f"Provided fun_sig found at line {fun_sig_line}\n"
            f"Doc comment inserted at line {exp_doc_str_line} in {temp_file}"
        )

        content = temp_file.read_text()
        exp_content = exp_content_fmt.format(
            doc_str=doc_str,
            attribute=attribute,
            fun_sig=fun_sig,
            fun_body=fun_body,
        )
        assert exp_content in content

        backup_path = Path(f"{temp_file}.bak")
        backup_exists = disable_backup == "false"
        assert backup_path.exists() == backup_exists

    def test_insert_fun_doc_no_match(self, editor, temp_file):
        doc_str = "/// # Safety\n/// comment 1\n/// comment 2"
        fun_sig = "pub(crate) fn good(){"
        fun_body = "FUN BODY"
        fun_content = f"}}\n{fun_sig}\n{fun_body}\n"

        fun_sig_bad = fun_sig.replace("good", "bad")

        with temp_file.open("at") as fp:
            fp.write(fun_content)

        is_error, text = check(
            editor.insert_fun_doc(
                path=temp_file,
                fun_sig=fun_sig_bad,
                doc_str=doc_str,
            )
        )

        assert not is_error, text
        assert text == (f"Could not find `{fun_sig_bad}` in {temp_file}")

        content = temp_file.read_text()
        assert fun_content in content
        assert doc_str not in content

        backup_path = Path(f"{temp_file}.bak")
        assert not backup_path.exists()

    def test_find_line(self, editor, temp_file):
        is_error, text = check(
            editor.find_line(
                path=temp_file,
                search_str="Test Pattern",
            )
        )

        assert not is_error, text
        assert f"Text found starting at line 3 in {temp_file}" == text

    def test_find_line_fuzzy(self, editor, temp_file):
        is_error, text = check(
            editor.find_line(
                path=temp_file,
                search_str="Test Patt",
                fuzzy=True,
            )
        )

        assert not is_error, text
        assert text == f"Text found starting at line 3 in {temp_file}"

    def test_undo_edit(self, editor, temp_file):
        # create a backup file to revert
        backup_file = f"{temp_file}.bak"
        shutil.copy2(temp_file, backup_file)

        is_error, text = check(
            editor.undo_edit(
                path=temp_file,
            )
        )

        assert not is_error, text
        assert text == f"Reverted last changes of {temp_file}"


class TestEditorErrors:
    @pytest.fixture
    def inv_path(self, tmp_path):
        return tmp_path / "non-existent.txt"

    def test_view_with_invalid_params(self, editor, inv_path):
        is_error, text = check(
            editor.view(
                path=inv_path,
            )
        )

        assert is_error, text
        assert text == f"Error: Path `{inv_path}` does not exist"

    @pytest.mark.parametrize("old_str", [None, ""])
    def test_str_replace_with_invalid_params(self, editor, old_str, inv_path):
        is_error, text = check(
            editor.str_replace(
                path=inv_path,
                old_str=old_str,
                new_str="new_str",
            )
        )

        assert is_error, text
        assert text == "Error: `old_str` cannot be empty for str_replace"

    @pytest.mark.parametrize("pattern", [None, ""])
    def test_pattern_replace_with_invalid_params(self, editor, pattern, inv_path):
        is_error, text = check(
            editor.pattern_replace(
                path=inv_path,
                pattern=pattern,
                new_str="new_str",
            )
        )

        assert is_error, text
        assert text == "Error: `pattern` cannot be empty for pattern_replace"

    @pytest.mark.parametrize(
        "pattern",
        [
            r"(abc",
            r"+abc",
            r"[z-a]",
            r"abc\\",
            r"abc{5,2}",
            r"abc{}",
            r"[abc",
            r"\q",
            r"(?=abc",
            r"a**",
        ],
    )
    def test_pattern_replace_invalid_pattern(self, editor, pattern, inv_path):
        is_error, text = check(
            editor.pattern_replace(
                path=inv_path,
                pattern=pattern,
                new_str="new_str",
            )
        )

        assert is_error, text
        assert f"Error: Invalid regex pattern: {pattern}"

    @pytest.mark.parametrize("new_str", [None, ""])
    def test_insert_with_invalid_params(self, editor, new_str, inv_path):
        is_error, text = check(
            editor.insert(
                path=inv_path,
                new_str=new_str,
                insert_line=1,
            )
        )

        assert is_error, text
        assert text == "Error: `new_str` cannot be empty for insert"

    @pytest.mark.parametrize(
        ["fun_sig", "doc_str"],
        [
            (None, "good"),
            ("", "good"),
            ("good", None),
            ("good", ""),
        ],
    )
    def test_insert_fun_doc_with_invalid_params(
        self,
        editor,
        fun_sig,
        doc_str,
        inv_path,
    ):
        is_error, text = check(
            editor.insert_fun_doc(
                path=inv_path,
                fun_sig=fun_sig,
                doc_str=doc_str,
            )
        )

        assert is_error, text
        assert (
            text == "Error: `doc_str` and `fun_sig` cannot be empty for insert_fun_doc"
        )

    @pytest.mark.parametrize("search_str", [None, ""])
    def test_find_line_with_invalid_params(self, editor, search_str, inv_path):
        is_error, text = check(
            editor.find_line(
                path=inv_path,
                search_str=search_str,
            )
        )

        assert is_error, text
        assert text == "Error: `search_str` cannot be empty for find_line"


class TestStrandsEditor:
    def test_view_file(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorViewExecutor(editor)
        obs = executor(StrandsEditorViewAction(path=str(temp_file)))
        is_err, text = check(obs)
        assert not is_err
        assert "Line 1" in text
        assert "Line 2" in text
        assert "Line 3" in text
        assert "Test Pattern" in text
        assert "Line 5" in text

    def test_view_file_with_range(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorViewExecutor(editor)
        obs = executor(StrandsEditorViewAction(path=str(temp_file), view_range=[1, 3]))
        is_err, text = check(obs)
        assert not is_err
        assert text

    def test_view_directory(self, editor: Editor, temp_dir: Path) -> None:
        executor = StrandsEditorViewExecutor(editor)
        obs = executor(StrandsEditorViewAction(path=str(temp_dir)))
        is_err, text = check(obs)
        assert not is_err
        assert "file_0.txt" in text
        assert "file_1.txt" in text

    def test_str_replace(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorStrReplaceExecutor(editor)
        obs = executor(
            StrandsEditorStrReplaceAction(
                path=str(temp_file), old_str="Line 3", new_str="REPLACED"
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = temp_file.read_text()
        assert "REPLACED" in content
        assert "Line 3" not in content

    def test_pattern_replace(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorPatternReplaceExecutor(editor)
        obs = executor(
            StrandsEditorPatternReplaceAction(
                path=str(temp_file),
                pattern=r"Test\s+Pattern",
                new_str="PATTERN REPLACED",
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = temp_file.read_text()
        assert "PATTERN REPLACED" in content
        assert "Test Pattern" not in content

    def test_insert_with_line_num(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorInsertExecutor(editor)
        obs = executor(
            StrandsEditorInsertAction(
                path=str(temp_file), insert_line=2, new_str="INSERTED"
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        assert "Line 1\nINSERTED\nLine 2" in temp_file.read_text()

    def test_insert_with_search_str(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorInsertExecutor(editor)
        obs = executor(
            StrandsEditorInsertAction(
                path=str(temp_file), insert_line="Line 2", new_str="INSERTED"
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        assert "Line 1\nINSERTED\nLine 2" in temp_file.read_text()

    def test_insert_fun_doc(self, editor: Editor, tmp_path: Path) -> None:
        rust_file = tmp_path / "foo.rs"
        rust_file.write_text(
            "// module doc\n"
            "use std::fmt;\n"
            "\n"
            "struct Foo;\n"
            "\n"
            "pub(crate) fn good(){\n"
            "    // body\n"
            "}\n"
        )
        executor = StrandsEditorInsertFunDocExecutor(editor)
        obs = executor(
            StrandsEditorInsertFunDocAction(
                path=str(rust_file),
                fun_sig="pub(crate) fn good(){",
                doc_str="/// # Safety\n/// comment 1",
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = rust_file.read_text()
        fn_pos = content.index("pub(crate) fn good(){")
        doc_pos = content.index("///")
        assert doc_pos < fn_pos

    def test_find_line(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorFindLineExecutor(editor)
        obs = executor(
            StrandsEditorFindLineAction(path=str(temp_file), search_str="Test Pattern")
        )
        is_err, text = check(obs)
        assert not is_err
        assert "3" in text

    def test_find_line_fuzzy(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorFindLineExecutor(editor)
        obs = executor(
            StrandsEditorFindLineAction(
                path=str(temp_file), search_str="Test Patt", fuzzy=True
            )
        )
        is_err, text = check(obs)
        assert not is_err
        assert "3" in text

    def test_undo_edit(self, editor: Editor, temp_file: Path) -> None:
        original = temp_file.read_text()
        # perform an edit to produce a .bak file
        str_replace_exec = StrandsEditorStrReplaceExecutor(editor)
        str_replace_exec(
            StrandsEditorStrReplaceAction(
                path=str(temp_file), old_str="Line 3", new_str="CHANGED"
            )
        )
        assert "CHANGED" in temp_file.read_text()
        # undo it
        undo_exec = StrandsEditorUndoEditExecutor(editor)
        obs = undo_exec(StrandsEditorUndoEditAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert not is_err
        assert temp_file.read_text() == original


class TestStrandsEditorErrors:
    def test_view_nonexistent(self, editor: Editor, tmp_path: Path) -> None:
        executor = StrandsEditorViewExecutor(editor)
        obs = executor(StrandsEditorViewAction(path=str(tmp_path / "ghost.txt")))
        is_err, _ = check(obs)
        assert is_err

    def test_str_replace_not_found(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorStrReplaceExecutor(editor)
        obs = executor(
            StrandsEditorStrReplaceAction(
                path=str(temp_file),
                old_str="this string does not exist",
                new_str="x",
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_str_replace_empty_old_str(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorStrReplaceExecutor(editor)
        obs = executor(
            StrandsEditorStrReplaceAction(path=str(temp_file), old_str="", new_str="x")
        )
        is_err, _ = check(obs)
        assert is_err

    def test_pattern_replace_invalid_pattern(
        self, editor: Editor, temp_file: Path
    ) -> None:
        executor = StrandsEditorPatternReplaceExecutor(editor)
        obs = executor(
            StrandsEditorPatternReplaceAction(
                path=str(temp_file), pattern="(abc", new_str="x"
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_insert_out_of_range(self, editor: Editor, temp_file: Path) -> None:
        executor = StrandsEditorInsertExecutor(editor)
        obs = executor(
            StrandsEditorInsertAction(
                path=str(temp_file), insert_line=999, new_str="extra"
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_undo_no_backup(self, editor: Editor, temp_file: Path) -> None:
        # ensure no .bak exists
        backup = Path(f"{temp_file}.bak")
        backup.unlink(missing_ok=True)
        executor = StrandsEditorUndoEditExecutor(editor)
        obs = executor(StrandsEditorUndoEditAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert is_err


class TestStrandsEditorAllowedEditsFiles:
    def test_write_blocked(
        self, editor: Editor, temp_file: Path, tmp_path: Path
    ) -> None:
        other_file = tmp_path / "other.txt"
        other_file.write_text("other content")
        executor = StrandsEditorStrReplaceExecutor(
            editor, allowed_edits_files=[str(other_file)]
        )
        obs = executor(
            StrandsEditorStrReplaceAction(
                path=str(temp_file), old_str="Line 1", new_str="blocked"
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_view_bypasses_restriction(
        self, editor: Editor, temp_file: Path, tmp_path: Path
    ) -> None:
        other_file = tmp_path / "other.txt"
        other_file.write_text("other content")
        # view should not be blocked by allowed_edits_files
        executor = StrandsEditorViewExecutor(
            editor, allowed_edits_files=[str(other_file)]
        )
        obs = executor(StrandsEditorViewAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert not is_err


def test_strands_shared_editor_across_executors(tmp_path: Path) -> None:
    """StrandsEditorStrReplaceExecutor and StrandsEditorUndoEditExecutor
    share the same Editor instance; undo sees the edit made by replace."""
    shared_file = tmp_path / "shared.txt"
    shared_file.write_text("original content\n")

    shared_editor = Editor()

    replace_exec = StrandsEditorStrReplaceExecutor(shared_editor)
    replace_obs = replace_exec(
        StrandsEditorStrReplaceAction(
            path=str(shared_file),
            old_str="original content",
            new_str="modified content",
        )
    )
    assert not replace_obs.is_error
    assert "modified content" in shared_file.read_text()

    undo_exec = StrandsEditorUndoEditExecutor(shared_editor)
    undo_obs = undo_exec(StrandsEditorUndoEditAction(path=str(shared_file)))
    assert not undo_obs.is_error
    assert shared_file.read_text() == "original content\n"
