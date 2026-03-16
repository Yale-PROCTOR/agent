from __future__ import annotations

import functools
import os
import re
import shutil
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, ClassVar, override

from openhands.sdk import (
    Action,
    Observation,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolAnnotations, ToolExecutor
from pydantic import ConfigDict, Field


class StrandsEditorAction(Action):
    """Base action class for all strands editor tools."""


class StrandsEditorObservation(Observation):
    """Shared output schema for all strands editor tools."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    command: str = Field(
        description=(
            "The command that was run: "
            "`view`, `str_replace`, `pattern_replace`, `insert`, "
            "`insert_fun_doc`, `find_line`, `undo_edit`."
        )
    )

    path: str | None = Field(
        default=None,
        description="The file path that was operated on.",
    )

    prev_exist: bool = Field(
        default=True,
        description="Indicates if the file previously existed.",
    )

    old_content: str | None = Field(
        default=None,
        description="The content of the file before the edit.",
    )

    new_content: str | None = Field(
        default=None,
        description="The content of the file after the edit.",
    )


class StrandsEditorExecutor[StrandsEditorActionT](
    ToolExecutor[StrandsEditorActionT, StrandsEditorObservation]
):
    """Base executor shared by all strands editor tools.

    Holds a reference to a single shared Editor instance and delegates to the
    concrete get_observation implementation.
    """

    def __init__(
        self,
        editor: Editor,
        allowed_edits_files: list[str] | None = None,
    ):
        self.editor = editor
        self.allowed_edits_files: set[Path] | None = (
            {Path(f).resolve() for f in allowed_edits_files}
            if allowed_edits_files
            else None
        )

    @abstractmethod
    def get_observation(self, action: StrandsEditorActionT) -> StrandsEditorObservation:
        raise NotImplementedError()

    def _is_write_allowed(
        self, path: str, command: str
    ) -> StrandsEditorObservation | None:
        """Return an error observation if the write is not permitted, else None."""
        if self.allowed_edits_files is None:
            return None
        action_path = Path(path).resolve()
        if action_path not in self.allowed_edits_files:
            return StrandsEditorObservation.from_text(
                text=(
                    f"Operation '{command}' is not allowed "
                    f"on file '{action_path}'. "
                    f"Only the following files can be edited: "
                    f"{sorted(str(p) for p in self.allowed_edits_files)}"
                ),
                command=command,
                is_error=True,
            )
        return None

    def __call__(
        self,
        action: StrandsEditorActionT,
        conversation: Any | None = None,
    ) -> StrandsEditorObservation:
        try:
            return self.get_observation(action)
        except Exception as e:
            return StrandsEditorObservation.from_text(
                text=str(e),
                command=self._command_name,
                is_error=True,
            )

    @property
    def _command_name(self) -> str:
        """Derived command name used in error fallback; subclasses override."""
        return "unknown"


class StrandsEditorTool(ToolDefinition[StrandsEditorAction, StrandsEditorObservation]):
    """Base tool class for all strands editor tools."""

    @classmethod
    def create(
        cls,
        description: str,
        action_type: type[StrandsEditorAction],
        executor: StrandsEditorExecutor,
        annotations: ToolAnnotations | None = None,
    ) -> Sequence[ToolDefinition[StrandsEditorAction, StrandsEditorObservation]]:
        kwargs: dict = {
            "description": description,
            "action_type": action_type,
            "executor": executor,
        }
        if annotations is not None:
            kwargs["annotations"] = annotations
        return [cls(**kwargs)]


class StrandsEditorViewAction(StrandsEditorAction):
    """View a file or directory."""

    path: str = Field(description="Absolute or relative path to file or directory.")

    view_range: Annotated[list[int], Field(min_length=2, max_length=2)] | None = Field(
        default=None,
        description=(
            "Optional line range when path points to a file, e.g. [11, 12]. "
            "Indexing at 1 to start. If omitted the full file is shown."
        ),
    )


class StrandsEditorViewExecutor(StrandsEditorExecutor[StrandsEditorViewAction]):
    @property
    def _command_name(self) -> str:
        return "view"

    @override
    def get_observation(
        self, action: StrandsEditorViewAction
    ) -> StrandsEditorObservation:
        view_range = tuple(action.view_range) if action.view_range else None
        return self.editor.view(Path(action.path), view_range)


class StrandsEditorViewTool(StrandsEditorTool):
    pass


class StrandsEditorStrReplaceAction(StrandsEditorAction):
    """Replace an exact string in a file."""

    path: str = Field(description="Absolute or relative path to the file.")

    old_str: str = Field(description="The exact string to replace.")

    new_str: str = Field(description="The replacement string.")


class StrandsEditorStrReplaceExecutor(
    StrandsEditorExecutor[StrandsEditorStrReplaceAction]
):
    @property
    def _command_name(self) -> str:
        return "str_replace"

    @override
    def get_observation(
        self, action: StrandsEditorStrReplaceAction
    ) -> StrandsEditorObservation:
        if err := self._is_write_allowed(action.path, "str_replace"):
            return err
        return self.editor.str_replace(
            Path(action.path), action.old_str, action.new_str
        )


class StrandsEditorStrReplaceTool(StrandsEditorTool):
    pass


class StrandsEditorPatternReplaceAction(StrandsEditorAction):
    """Replace regex pattern matches in a file."""

    path: str = Field(description="Absolute or relative path to the file.")

    pattern: str = Field(description="The regex pattern to replace.")

    new_str: str = Field(description="The replacement string.")


class StrandsEditorPatternReplaceExecutor(
    StrandsEditorExecutor[StrandsEditorPatternReplaceAction]
):
    @property
    def _command_name(self) -> str:
        return "pattern_replace"

    @override
    def get_observation(
        self, action: StrandsEditorPatternReplaceAction
    ) -> StrandsEditorObservation:
        if err := self._is_write_allowed(action.path, "pattern_replace"):
            return err
        return self.editor.pattern_replace(
            Path(action.path), action.pattern, action.new_str
        )


class StrandsEditorPatternReplaceTool(StrandsEditorTool):
    pass


class StrandsEditorInsertAction(StrandsEditorAction):
    """Insert text at a specific line or after a search string in a file."""

    path: str = Field(description="Absolute or relative path to the file.")

    insert_line: str | int = Field(
        description=(
            "The insertion point. "
            "If an integer (or string parseable as integer): 1-based line number; "
            "the new text is inserted before that line. "
            "If a non-integer string: search text; the insertion point is the "
            "matching line."
        ),
    )

    new_str: str = Field(description="The string to insert.")

    fuzzy: bool = Field(
        default=False,
        description="Enable fuzzy matching when insert_line is a search string.",
    )


class StrandsEditorInsertExecutor(StrandsEditorExecutor[StrandsEditorInsertAction]):
    @property
    def _command_name(self) -> str:
        return "insert"

    @override
    def get_observation(
        self, action: StrandsEditorInsertAction
    ) -> StrandsEditorObservation:
        if err := self._is_write_allowed(action.path, "insert"):
            return err
        return self.editor.insert(
            Path(action.path), action.insert_line, action.new_str, action.fuzzy
        )


class StrandsEditorInsertTool(StrandsEditorTool):
    pass


class StrandsEditorInsertFunDocAction(StrandsEditorAction):
    """Insert or replace a function doc comment."""

    path: str = Field(description="Absolute or relative path to the file.")

    fun_sig: str = Field(
        description=(
            "The function signature string to search for (substring of the fn line). "
            "Must appear exactly as in the file."
        ),
    )

    doc_str: str = Field(
        description=(
            "The doc comment to insert. "
            "Must contain only `///` comment lines. "
            "Example: `/// # Safety\\n/// This function requires ...`"
        ),
    )


class StrandsEditorInsertFunDocExecutor(
    StrandsEditorExecutor[StrandsEditorInsertFunDocAction]
):
    @property
    def _command_name(self) -> str:
        return "insert_fun_doc"

    @override
    def get_observation(
        self, action: StrandsEditorInsertFunDocAction
    ) -> StrandsEditorObservation:
        if err := self._is_write_allowed(action.path, "insert_fun_doc"):
            return err
        return self.editor.insert_fun_doc(
            Path(action.path), action.fun_sig, action.doc_str
        )


class StrandsEditorInsertFunDocTool(StrandsEditorTool):
    pass


class StrandsEditorFindLineAction(StrandsEditorAction):
    """Find the line number of a search string in a file."""

    path: str = Field(description="Absolute or relative path to the file.")

    search_str: str = Field(description="The text to search for.")

    fuzzy: bool = Field(
        default=False,
        description="Enable fuzzy matching.",
    )


class StrandsEditorFindLineExecutor(StrandsEditorExecutor[StrandsEditorFindLineAction]):
    @property
    def _command_name(self) -> str:
        return "find_line"

    @override
    def get_observation(
        self, action: StrandsEditorFindLineAction
    ) -> StrandsEditorObservation:
        return self.editor.find_line(Path(action.path), action.search_str, action.fuzzy)


class StrandsEditorFindLineTool(StrandsEditorTool):
    pass


class StrandsEditorUndoEditAction(StrandsEditorAction):
    """Undo the last edit to a file."""

    path: str = Field(
        description="Absolute or relative path to the file whose last edit to undo."
    )


class StrandsEditorUndoEditExecutor(StrandsEditorExecutor[StrandsEditorUndoEditAction]):
    @property
    def _command_name(self) -> str:
        return "undo_edit"

    @override
    def get_observation(
        self, action: StrandsEditorUndoEditAction
    ) -> StrandsEditorObservation:
        return self.editor.undo_edit(Path(action.path))


class StrandsEditorUndoEditTool(StrandsEditorTool):
    pass


_STRANDS_TOOL_INFO: dict[
    type[StrandsEditorTool],
    tuple[type[StrandsEditorAction], type[StrandsEditorExecutor], str, ToolAnnotations],
] = {
    StrandsEditorViewTool: (
        StrandsEditorViewAction,
        StrandsEditorViewExecutor,
        (
            "View the contents of a file or directory.\n"
            "* On a file: displays the full text. Use `view_range` to limit to "
            "a line range.\n"
            "* On a directory: lists non-hidden files recursively."
        ),
        ToolAnnotations(
            title="strands_editor_view",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    ),
    StrandsEditorStrReplaceTool: (
        StrandsEditorStrReplaceAction,
        StrandsEditorStrReplaceExecutor,
        (
            "Replace an exact string in a file.\n"
            "* `old_str` must match exactly as it appears in the file.\n"
            "* State is persistent across tool calls."
        ),
        ToolAnnotations(
            title="strands_editor_str_replace",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    StrandsEditorPatternReplaceTool: (
        StrandsEditorPatternReplaceAction,
        StrandsEditorPatternReplaceExecutor,
        (
            "Replace regex pattern matches in a file.\n"
            "* `pattern` must be a valid Python regex.\n"
            "* State is persistent across tool calls."
        ),
        ToolAnnotations(
            title="strands_editor_pattern_replace",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    StrandsEditorInsertTool: (
        StrandsEditorInsertAction,
        StrandsEditorInsertExecutor,
        (
            "Insert text at a specific line or after a search string in a file.\n"
            "* Provide an integer `insert_line` (1-based) to insert before that line, "
            "or a string to locate the insertion point by content search.\n"
            "* State is persistent across tool calls."
        ),
        ToolAnnotations(
            title="strands_editor_insert",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    StrandsEditorInsertFunDocTool: (
        StrandsEditorInsertFunDocAction,
        StrandsEditorInsertFunDocExecutor,
        (
            "Add or replace a Rust function doc comment (`///`) at a function "
            "signature.\n"
            "* Provide `fun_sig` as a substring of the `fn ...` line exactly as it "
            "appears in the file.\n"
            "* State is persistent across tool calls."
        ),
        ToolAnnotations(
            title="strands_editor_insert_fun_doc",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    StrandsEditorFindLineTool: (
        StrandsEditorFindLineAction,
        StrandsEditorFindLineExecutor,
        (
            "Find the line number of a search string in a file.\n"
            "* Supports fuzzy matching via the `fuzzy` parameter."
        ),
        ToolAnnotations(
            title="strands_editor_find_line",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    ),
    StrandsEditorUndoEditTool: (
        StrandsEditorUndoEditAction,
        StrandsEditorUndoEditExecutor,
        (
            "Revert the last edit made to a file.\n"
            "* Restores the most recent `.bak` backup.\n"
            "* State is persistent across tool calls."
        ),
        ToolAnnotations(
            title="strands_editor_undo_edit",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
}

_STRANDS_DEFAULT_ENABLED: tuple[type[StrandsEditorTool], ...] = (
    StrandsEditorViewTool,
    StrandsEditorStrReplaceTool,
    StrandsEditorPatternReplaceTool,
    StrandsEditorInsertTool,
    StrandsEditorInsertFunDocTool,
    StrandsEditorFindLineTool,
    StrandsEditorUndoEditTool,
)


def _make_strands_editor_tools(
    conv_state: Any,
    allowed_dirs: list[Path] | None = None,
    allowed_files: list[Path] | None = None,
    tool_classes: tuple[type[StrandsEditorTool], ...] = _STRANDS_DEFAULT_ENABLED,
) -> Sequence[ToolDefinition]:
    shared_editor = Editor(allowed_dirs=allowed_dirs, allowed_files=allowed_files)

    tools: list[ToolDefinition] = []
    for tool_cls in tool_classes:
        if tool_cls not in _STRANDS_TOOL_INFO:
            continue

        action_type, executor_cls, description, annotations = _STRANDS_TOOL_INFO[
            tool_cls
        ]
        executor = executor_cls(shared_editor)
        tools.extend(tool_cls.create(description, action_type, executor, annotations))

    return tools


STRANDS_EDITOR_TOOLS = "strands_editor_tools"
register_tool(STRANDS_EDITOR_TOOLS, _make_strands_editor_tools)


class Editor:
    def __init__(
        self,
        allowed_dirs: list[Path] | None = None,
        allowed_files: list[Path] | None = None,
    ):
        """
        Editor with allow permissions.

        Allow everything if allowed_dirs and allowed_files are empty.
        """

        self.CONTENT_HISTORY = {}
        self.allowed_dirs = [dir.resolve() for dir in allowed_dirs or []]
        self.allowed_files = {file.resolve() for file in allowed_files or []}

        self.valid_commands = [
            "view",
            "str_replace",
            "pattern_replace",
            "insert",
            "insert_fun_doc",
            "find_line",
            "undo_edit",
        ]

    def _find_context_line(
        self,
        content: str,
        search_str: str,
        fuzzy: bool = False,
    ) -> int:
        """Find line number based on contextual search.
        Returns: Line number (0-based) or -1 if not found
        """
        lines = content.split("\n")

        if fuzzy:
            # Convert search text to regex pattern
            pattern = ".*".join(map(re.escape, search_str.strip().split()))
            for i, line in enumerate(lines):
                if re.search(pattern, line, re.IGNORECASE):
                    return i
        else:
            for i, line in enumerate(lines):
                if search_str in line:
                    return i

        return -1

    def _validate_pattern(self, pattern: str) -> bool:
        try:
            re.compile(pattern)
            return True
        except re.error:
            return False

    def _validate_args(self, command: str, path: Path):
        if not command:
            raise ValueError("Command is required")

        if command not in self.valid_commands:
            raise ValueError(
                f"Unknown command: {command}. "
                f"Valid commands: {', '.join(self.valid_commands)}"
            )

        path = path.resolve()

        # allow everything when left unspecified
        if not self.allowed_dirs and not self.allowed_files:
            return

        in_allowed_dir = False
        for dir in self.allowed_dirs:
            if path.is_relative_to(dir):
                in_allowed_dir = True

        allowed_file = path in self.allowed_files

        if not in_allowed_dir and not allowed_file:
            raise ValueError(f"Access is denied to {path}")

    def _get_backup_path(self, path: Path) -> Path:
        return Path(f"{path}.bak")

    def _backup(self, path: Path):
        disable_backup = os.getenv("EDITOR_DISABLE_BACKUP", "").lower()
        if disable_backup != "true":
            backup_path = self._get_backup_path(path)
            shutil.copy2(path, backup_path)

    def _get_path_id(self, path: Path) -> str:
        # content hashing is a slower but more robust alternative
        pstr = path.resolve().as_posix()
        mtime_ns = 0
        size_st = 0

        if path.exists():
            stats = path.stat()
            mtime_ns = stats.st_mtime_ns
            size_st = stats.st_size

        return f"{pstr}::{mtime_ns}::{size_st}"

    def _save_content(self, path: Path, content: str) -> None:
        self.CONTENT_HISTORY[self._get_path_id(path)] = content

    def _get_last_content(self, path: Path) -> str | None:
        return self.CONTENT_HISTORY.get(self._get_path_id(path))

    def _get_content(self, path: Path) -> str:
        content = self._get_last_content(path)
        if content is None:
            content = path.read_text()
            self._save_content(path, content)

        return content

    def _put_content(self, path: Path, content: str):
        path.write_text(content)
        self._save_content(path, content)

    @staticmethod
    def with_result(func):
        @functools.wraps(func)
        def run_method(self, path: Path, *args, **kwargs) -> StrandsEditorObservation:
            command = func.__name__
            try:
                self._validate_args(command, path)
                text = func(self, path, *args, **kwargs)
                is_error = False
            except Exception as e:
                text = f"Error: {str(e)}"
                is_error = True

            return StrandsEditorObservation.from_text(
                text=text,
                is_error=is_error,
                command=command,
                path=str(path),
            )

        return run_method

    @with_result
    def view(self, path: Path, view_range: tuple[int, int] | None = None) -> str:
        if path.is_file():
            content = self._get_content(path)

            if view_range:
                assert len(view_range) == 2
                lines = content.split("\n")

                start, end = view_range
                start = max(0, start - 1)
                end = min(len(lines), end)

                content = "\n".join(lines[start:end])

            return f"File content:\n{content}"

        if path.is_dir():
            ignore_prefix = (".", "target", "llm", "results")
            items = []

            for item in path.rglob("*"):
                if item.is_file():
                    rel_item_str = str(item.relative_to(path))
                    if not rel_item_str.startswith(ignore_prefix):
                        items.append(rel_item_str)

            content = "\n".join(items)
            return f"Directory content:\n{content}"

        raise ValueError(f"Path `{path}` does not exist")

    @with_result
    def str_replace(self, path: Path, old_str: str, new_str: str) -> str:
        if not old_str:
            raise ValueError("`old_str` cannot be empty for str_replace")

        content = self._get_content(path)

        count = content.count(old_str)
        if count == 0:
            raise ValueError(f"old_str not found in {path}")

        new_content = content.replace(old_str, new_str)
        self._backup(path)
        self._put_content(path, new_content)

        return f"Replaced {count} occurrences in {path}"

    @with_result
    def pattern_replace(self, path, pattern: str, new_str: str) -> str:
        if not pattern:
            raise ValueError("`pattern` cannot be empty for pattern_replace")

        if not self._validate_pattern(pattern):
            raise ValueError(f"Invalid regex pattern: {pattern}")

        content = self._get_content(path)

        regex = re.compile(pattern)
        matches = list(regex.finditer(content))
        if not matches:
            return f"pattern `{pattern}` not found in {path}"

        new_content = regex.sub(new_str, content)
        self._backup(path)
        self._put_content(path, new_content)

        count = len(matches)
        return f"Replaced {count} pattern matches in {path}"

    @with_result
    def insert(
        self,
        path: Path,
        insert_line: str | int,
        new_str: str,
        fuzzy: bool = False,
    ) -> str:
        if not new_str:
            raise ValueError("`new_str` cannot be empty for insert")

        content = self._get_content(path)
        ret = ""

        if isinstance(insert_line, str):
            try:
                # if (1-based) integer is provided as string, use the integer
                insert_line = int(insert_line)
            except ValueError:
                # handle string content

                # 0-based line
                line_num = self._find_context_line(content, str(insert_line), fuzzy)
                if line_num == -1:
                    return f"Could not find `{insert_line}` in {path}"

                # convert to 1-based line
                insert_line = line_num + 1
                ret = f"Provided insert_line found at line {insert_line}\n"

        # check and convert to 0-based, since line numbers are 1-based
        # originating either from str or int input
        assert isinstance(insert_line, int)
        insert_line -= 1

        lines = content.split("\n")
        if insert_line < 0 or insert_line > len(lines):
            raise ValueError(ret + f"insert_line {insert_line} is out of range")

        lines.insert(insert_line, new_str)
        new_content = "\n".join(lines)
        self._backup(path)
        self._put_content(path, new_content)

        # present line as 1-based
        return ret + f"Text inserted at line {insert_line + 1} in {path}"

    @with_result
    def insert_fun_doc(self, path: Path, fun_sig: str, doc_str: str) -> str:
        if not fun_sig or not doc_str:
            raise ValueError(
                "`doc_str` and `fun_sig` cannot be empty for insert_fun_doc"
            )

        # use first line if more are provided
        # fun_sig = fun_sig.splitlines()[0]
        content = self._get_content(path)

        fun_sig_idx = content.find(fun_sig)
        if fun_sig_idx == -1:
            return f"Could not find `{fun_sig}` in {path}"

        line_num = content.count("\n", 0, fun_sig_idx)
        ret = f"Provided fun_sig found at line {line_num + 1}\n"

        lines = content.split("\n")
        if line_num < 0 or line_num > len(lines):
            raise ValueError(
                ret + f"fun_sig's line number {line_num + 1} is out of range"
            )

        # Find and remove possible previous doc comment
        for line in lines[line_num - 1 :: -1]:
            if line.startswith("///"):
                line_idx = line_num - 1
                lines.pop(line_idx)
                line_num -= 1
            elif line.startswith("#"):
                # found function attribute
                # attributes come after the doc comment
                line_num -= 1
            else:
                # doc comment ended
                break

        # Clean provided doc string iterating backwards
        doc_comment_lines = doc_str.splitlines()
        clean_doc_comment_lines = []

        for line in doc_comment_lines:
            line = line.strip()
            if line.startswith("///"):
                clean_doc_comment_lines.append(line)

        doc_comment = "\n".join(clean_doc_comment_lines)
        lines.insert(line_num, doc_comment)
        new_content = "\n".join(lines)
        self._backup(path)
        self._put_content(path, new_content)

        return ret + f"Doc comment inserted at line {line_num + 1} in {path}"

    @with_result
    def find_line(self, path: Path, search_str: str, fuzzy: bool = False) -> str:
        if not search_str:
            raise ValueError("`search_str` cannot be empty for find_line")

        content = self._get_content(path)
        line_num = self._find_context_line(content, search_str, fuzzy)

        if line_num == -1:
            return f"Could not find `{search_str}` in {path}"

        return f"Text found starting at line {line_num} in {path}"

    @with_result
    def undo_edit(self, path: Path):
        backup_path = self._get_backup_path(path)

        if not backup_path.exists():
            raise ValueError(f"Could not revert last changes to {path}")

        # restore
        shutil.copy2(backup_path, path)
        backup_path.unlink()

        # overwrite content from restored path
        content = path.read_text()
        self._put_content(path, content)

        return f"Reverted last changes of {path}"
