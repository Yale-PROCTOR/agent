from pathlib import Path

import pytest

from agent.editor import (
    CustomFileEditor,
    EditorCreateAction,
    EditorCreateExecutor,
    EditorInsertAction,
    EditorInsertExecutor,
    EditorInsertFunDocsAction,
    EditorInsertFunDocsExecutor,
    EditorObservation,
    EditorStrReplaceAction,
    EditorStrReplaceExecutor,
    EditorUndoEditAction,
    EditorUndoEditExecutor,
    EditorViewAction,
    EditorViewExecutor,
)


def check(obs: EditorObservation) -> tuple[bool, str]:
    """Return (is_error, message_text) from an EditorObservation."""
    return obs.is_error, obs.text


@pytest.fixture
def temp_file(tmp_path: Path) -> Path:
    file_path = tmp_path / "test_file.txt"
    file_path.write_text("Line 1\nLine 2\nLine 3\nTest Pattern\nLine 5\n")
    return file_path


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    (tmp_path / "file_0.txt").write_text("Content 0")
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    (subdir / "file_1.txt").write_text("Content 1")
    return tmp_path


@pytest.fixture
def editor(tmp_path: Path) -> CustomFileEditor:
    return CustomFileEditor(workspace_root=str(tmp_path))


class TestCustomFileEditor:
    def test_view_file(self, editor: CustomFileEditor, temp_file: Path) -> None:
        executor = EditorViewExecutor(editor)
        obs = executor(EditorViewAction(path=str(temp_file)))
        is_err, text = check(obs)
        assert not is_err
        assert "Line 1" in text
        assert "Line 2" in text
        assert "Line 3" in text
        assert "Test Pattern" in text
        assert "Line 5" in text

    def test_view_file_with_range(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        executor = EditorViewExecutor(editor)
        obs = executor(EditorViewAction(path=str(temp_file), view_range=[1, 3]))
        is_err, text = check(obs)
        assert not is_err
        assert text

    def test_view_directory(self, editor: CustomFileEditor, temp_dir: Path) -> None:
        executor = EditorViewExecutor(editor)
        obs = executor(EditorViewAction(path=str(temp_dir)))
        is_err, text = check(obs)
        assert not is_err
        assert "file_0.txt" in text
        assert "subdir" in text

    def test_create(self, editor: CustomFileEditor, tmp_path: Path) -> None:
        new_file = tmp_path / "new_file.txt"
        executor = EditorCreateExecutor(editor)
        obs = executor(
            EditorCreateAction(path=str(new_file), file_text="Hello, world!\n")
        )
        is_err, text = check(obs)
        assert not is_err
        assert new_file.exists()
        assert new_file.read_text() == "Hello, world!\n"

    def test_str_replace(self, editor: CustomFileEditor, temp_file: Path) -> None:
        executor = EditorStrReplaceExecutor(editor)
        obs = executor(
            EditorStrReplaceAction(
                path=str(temp_file), old_str="Line 3", new_str="REPLACED"
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = temp_file.read_text()
        assert "REPLACED" in content
        assert "Line 3" not in content

    def test_insert(self, editor: CustomFileEditor, temp_file: Path) -> None:
        executor = EditorInsertExecutor(editor)
        obs = executor(
            EditorInsertAction(path=str(temp_file), insert_line=1, new_str="INSERTED")
        )
        is_err, _ = check(obs)
        assert not is_err
        content = temp_file.read_text()
        assert "Line 1\nINSERTED\nLine 2" in content

    def test_insert_fun_doc(self, editor: CustomFileEditor, tmp_path: Path) -> None:
        file_path = tmp_path / "foo.rs"

        original_content = """\
// module doc
use std::fmt;

struct Foo;

pub fn foo() {
    // body
}
"""
        file_path.write_text(original_content)
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(file_path),
                fun_sigs=["pub fn foo()"],
                doc_strs=["/// Does foo things."],
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = file_path.read_text()

        expected_content = """\
// module doc
use std::fmt;

struct Foo;

/// Does foo things.
pub fn foo() {
    // body
}
"""
        assert content.strip() == expected_content.strip()

    def test_insert_fun_docs_indentation(
        self, editor: CustomFileEditor, tmp_path: Path
    ) -> None:
        # Create a file with an indented function
        file_path = tmp_path / "src" / "lib.rs"
        file_path.parent.mkdir(parents=True)

        original_content = """
struct MyStruct;

impl MyStruct {
    fn my_method(&self) {
        println!("Hello");
    }
}
"""
        file_path.write_text(original_content)

        doc_str = "/// This is a method doc.\n/// It has multiple lines."
        fun_sig = "fn my_method("

        # Call insert_fun_docs
        executor = EditorInsertFunDocsExecutor(editor)
        executor(
            EditorInsertFunDocsAction(
                path=str(file_path), fun_sigs=[fun_sig], doc_strs=[doc_str]
            )
        )

        # Check the content
        new_content = file_path.read_text()

        expected_content = """
struct MyStruct;

impl MyStruct {
    /// This is a method doc.
    /// It has multiple lines.
    fn my_method(&self) {
        println!("Hello");
    }
}
"""
        assert new_content.strip() == expected_content.strip()

    def test_insert_fun_docs_indentation_with_attributes(
        self, editor: CustomFileEditor, tmp_path: Path
    ) -> None:
        # Create a file with an indented function and attributes
        file_path = tmp_path / "src" / "lib.rs"
        file_path.parent.mkdir(parents=True)

        original_content = """
struct MyStruct;

impl MyStruct {
    #[inline]
    fn my_method(&self) {
        println!("Hello");
    }
}
"""
        file_path.write_text(original_content)

        doc_str = "/// This is a method doc."
        fun_sig = "fn my_method("

        # Call insert_fun_docs
        executor = EditorInsertFunDocsExecutor(editor)
        executor(
            EditorInsertFunDocsAction(
                path=str(file_path), fun_sigs=[fun_sig], doc_strs=[doc_str]
            )
        )

        # Check the content
        new_content = file_path.read_text()

        expected_content = """
struct MyStruct;

impl MyStruct {
    /// This is a method doc.
    #[inline]
    fn my_method(&self) {
        println!("Hello");
    }
}
"""
        assert new_content.strip() == expected_content.strip()

    def test_insert_preserves_trailing_newline(
        self, editor: CustomFileEditor, tmp_path: Path
    ) -> None:
        f = tmp_path / "trail.txt"
        f.write_text("alpha\nbeta\ngamma\n")
        executor = EditorInsertExecutor(editor)
        obs = executor(EditorInsertAction(path=str(f), insert_line=1, new_str="middle"))
        is_err, _ = check(obs)
        assert not is_err
        assert f.read_text().endswith("\n")

    def test_insert_fun_doc_preserves_trailing_newline(
        self, editor: CustomFileEditor, tmp_path: Path
    ) -> None:
        rust_file = tmp_path / "trail.rs"
        rust_file.write_text("pub fn trail() {\n}\n")
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["pub fn trail()"],
                doc_strs=["/// Trail doc."],
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        assert rust_file.read_text().endswith("\n")

    def test_undo_edit(self, editor: CustomFileEditor, temp_file: Path) -> None:
        original = temp_file.read_text()
        # Perform an edit
        str_replace_exec = EditorStrReplaceExecutor(editor)
        str_replace_exec(
            EditorStrReplaceAction(
                path=str(temp_file), old_str="Line 3", new_str="CHANGED"
            )
        )
        assert "CHANGED" in temp_file.read_text()
        # Undo it
        undo_exec = EditorUndoEditExecutor(editor)
        obs = undo_exec(EditorUndoEditAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert not is_err
        assert temp_file.read_text() == original


class TestCustomFileEditorErrors:
    def test_view_nonexistent(self, editor: CustomFileEditor, tmp_path: Path) -> None:
        executor = EditorViewExecutor(editor)
        obs = executor(EditorViewAction(path=str(tmp_path / "ghost.txt")))
        is_err, _ = check(obs)
        assert is_err

    def test_create_already_exists(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        executor = EditorCreateExecutor(editor)
        obs = executor(
            EditorCreateAction(path=str(temp_file), file_text="overwrite attempt")
        )
        is_err, _ = check(obs)
        assert is_err

    def test_str_replace_not_found(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        executor = EditorStrReplaceExecutor(editor)
        obs = executor(
            EditorStrReplaceAction(
                path=str(temp_file),
                old_str="this string does not exist",
                new_str="x",
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_str_replace_not_unique(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        # "Line" appears in multiple lines
        executor = EditorStrReplaceExecutor(editor)
        obs = executor(
            EditorStrReplaceAction(path=str(temp_file), old_str="Line", new_str="Row")
        )
        is_err, _ = check(obs)
        assert is_err

    def test_str_replace_same_str(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        executor = EditorStrReplaceExecutor(editor)
        obs = executor(
            EditorStrReplaceAction(
                path=str(temp_file), old_str="Line 1", new_str="Line 1"
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_insert_out_of_range(
        self, editor: CustomFileEditor, temp_file: Path
    ) -> None:
        executor = EditorInsertExecutor(editor)
        obs = executor(
            EditorInsertAction(path=str(temp_file), insert_line=999, new_str="extra")
        )
        is_err, _ = check(obs)
        assert is_err

    def test_insert_line_zero(self, editor: CustomFileEditor, temp_file: Path) -> None:
        # insert_line=0 is valid — inserts before line 1
        executor = EditorInsertExecutor(editor)
        obs = executor(
            EditorInsertAction(path=str(temp_file), insert_line=0, new_str="PREPENDED")
        )
        is_err, _ = check(obs)
        assert not is_err
        content = temp_file.read_text()
        assert content.startswith("PREPENDED\n")

    def test_undo_no_history(self, editor: CustomFileEditor, temp_file: Path) -> None:
        executor = EditorUndoEditExecutor(editor)
        obs = executor(EditorUndoEditAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert is_err

    def test_path_outside_cwd(self, editor: CustomFileEditor, tmp_path: Path) -> None:
        outside = tmp_path.parent / "outside.txt"
        executor = EditorViewExecutor(editor)
        obs = executor(EditorViewAction(path=str(outside)))
        is_err, _ = check(obs)
        assert is_err


# A shared Rust-like file template used by most validation tests.
# Each line has a unique identifiable substring for fun_sig matching.
_RUST_VALIDATION_FILE = """\
// top comment unique_comment_marker
let x = 1; // unique_let_marker
}  // unique_brace_marker
#[derive(Debug)]  // unique_attr_marker
pub fn foo() {
    // body
}
"""


class TestInsertFunDocValidation:
    @pytest.fixture
    def rust_file(self, tmp_path: Path) -> Path:
        f = tmp_path / "validation.rs"
        f.write_text(_RUST_VALIDATION_FILE)
        return f

    def test_valid_fun_sig(self, editor: CustomFileEditor, rust_file: Path) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["pub fn foo()"],
                doc_strs=["/// Valid doc."],
            )
        )
        is_err, _ = check(obs)
        assert not is_err

    def test_fn_with_attribute(self, editor: CustomFileEditor, tmp_path: Path) -> None:
        # fn preceded by a #[...] attribute; doc should be inserted before the attribute
        rust_file = tmp_path / "attr.rs"
        rust_file.write_text("#[inline]\npub fn bar() {\n    // body\n}\n")
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["pub fn bar()"],
                doc_strs=["/// Bar doc."],
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = rust_file.read_text()
        # Doc comment must appear before the attribute
        doc_pos = content.index("/// Bar doc.")
        attr_pos = content.index("#[inline]")
        assert doc_pos < attr_pos

    def test_fn_with_existing_doc(
        self, editor: CustomFileEditor, tmp_path: Path
    ) -> None:
        # fn already has a /// doc; new doc should replace it
        rust_file = tmp_path / "existing_doc.rs"
        rust_file.write_text("/// Old doc.\npub fn baz() {\n    // body\n}\n")
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["pub fn baz()"],
                doc_strs=["/// New doc."],
            )
        )
        is_err, _ = check(obs)
        assert not is_err
        content = rust_file.read_text()
        assert "/// New doc." in content
        assert "/// Old doc." not in content

    def test_fun_sig_matches_comment(
        self, editor: CustomFileEditor, rust_file: Path
    ) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["unique_comment_marker"],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_fun_sig_matches_let(
        self, editor: CustomFileEditor, rust_file: Path
    ) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["unique_let_marker"],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_fun_sig_matches_closing_brace(
        self, editor: CustomFileEditor, rust_file: Path
    ) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["unique_brace_marker"],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_fun_sig_matches_attribute(
        self, editor: CustomFileEditor, rust_file: Path
    ) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["unique_attr_marker"],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_fun_sig_not_found(self, editor: CustomFileEditor, rust_file: Path) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=["this_string_is_not_in_the_file"],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_empty_fun_sig(self, editor: CustomFileEditor, rust_file: Path) -> None:
        executor = EditorInsertFunDocsExecutor(editor)
        obs = executor(
            EditorInsertFunDocsAction(
                path=str(rust_file),
                fun_sigs=[""],
                doc_strs=["/// x"],
            )
        )
        is_err, _ = check(obs)
        assert is_err


class TestAllowedEditsFiles:
    def test_write_blocked(
        self, editor: CustomFileEditor, temp_file: Path, tmp_path: Path
    ) -> None:
        other_file = tmp_path / "other.txt"
        other_file.write_text("other content")
        executor = EditorStrReplaceExecutor(
            editor, allowed_edits_files=[str(other_file)]
        )
        obs = executor(
            EditorStrReplaceAction(
                path=str(temp_file), old_str="Line 1", new_str="blocked"
            )
        )
        is_err, _ = check(obs)
        assert is_err

    def test_view_permitted(
        self, editor: CustomFileEditor, temp_file: Path, tmp_path: Path
    ) -> None:
        other_file = tmp_path / "other.txt"
        other_file.write_text("other content")
        # View should bypass allowed_edits_files restriction (read-only)
        executor = EditorViewExecutor(editor, allowed_edits_files=[str(other_file)])
        obs = executor(EditorViewAction(path=str(temp_file)))
        is_err, _ = check(obs)
        assert not is_err


def test_shared_history_across_executors(tmp_path: Path) -> None:
    """EditorStrReplaceExecutor and EditorUndoEditExecutor share the same
    _history_manager when built from the same CustomFileEditor instance."""
    shared_file = tmp_path / "shared.txt"
    shared_file.write_text("original content\n")

    shared_editor = CustomFileEditor(workspace_root=str(tmp_path))

    replace_exec = EditorStrReplaceExecutor(shared_editor)
    replace_obs = replace_exec(
        EditorStrReplaceAction(
            path=str(shared_file),
            old_str="original content",
            new_str="modified content",
        )
    )
    assert not replace_obs.is_error
    assert "modified content" in shared_file.read_text()

    undo_exec = EditorUndoEditExecutor(shared_editor)
    undo_obs = undo_exec(EditorUndoEditAction(path=str(shared_file)))
    assert not undo_obs.is_error
    assert shared_file.read_text() == "original content\n"
