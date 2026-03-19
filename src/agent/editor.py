"""Adapted from openhands.tools.file_editor"""

from __future__ import annotations

import re
from abc import abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, override

from binaryornot.check import is_binary
from openhands.sdk.conversation import LocalConversation
from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.tool import (
    Action,
    Observation,
    ToolAnnotations,
    ToolDefinition,
    ToolExecutor,
    register_tool,
)
from openhands.sdk.utils.truncate import maybe_truncate
from openhands.tools.file_editor.exceptions import (
    EditorToolParameterInvalidError,
    FileValidationError,
    ToolError,
)
from openhands.tools.file_editor.utils.config import SNIPPET_CONTEXT_WINDOW
from openhands.tools.file_editor.utils.constants import (
    BINARY_FILE_CONTENT_TRUNCATED_NOTICE,
    DIRECTORY_CONTENT_TRUNCATED_NOTICE,
    MAX_RESPONSE_LEN_CHAR,
    TEXT_FILE_CONTENT_TRUNCATED_NOTICE,
)
from openhands.tools.file_editor.utils.diff import visualize_diff
from openhands.tools.file_editor.utils.encoding import (
    EncodingManager,
    with_encoding,
)
from openhands.tools.file_editor.utils.history import FileHistoryManager
from openhands.tools.file_editor.utils.shell import run_shell_cmd
from pydantic import ConfigDict, Field, PrivateAttr
from rich.text import Text

from agent.utils import getLogger

logger = getLogger(__name__)

# Matches a Rust function definition keyword: `fn` followed by an identifier.
# Word boundary prevents false-positives on identifiers containing "fn" (e.g. `confn`).
_FN_SIGNATURE_RE = re.compile(r"\bfn\s+\w+")


class EditorAction(Action):
    """Base action class for all editor tools."""


class EditorObservation(Observation):
    """Shared output schema for all editor tools."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    command: str = Field(
        description=(
            "The command that was run: "
            "`view`, `create`, `str_replace`, `insert`, `insert_fun_docs`, `undo_edit`."
        )
    )

    path: str | None = Field(
        default=None,
        description="The file path that was edited.",
    )

    prev_exist: bool = Field(
        default=True,
        description="Indicates if the file previously existed. If not, it was created.",
    )

    old_content: str | None = Field(
        default=None,
        description="The content of the file before the edit.",
    )

    new_content: str | None = Field(
        default=None,
        description="The content of the file after the edit.",
    )

    _diff_cache: Text | None = PrivateAttr(default=None)

    @property
    def visualize(self) -> Text:
        """Return Rich Text representation of this observation.

        Shows diff visualization for meaningful changes (file creation, successful
        edits), otherwise falls back to agent observation.
        """
        text = Text()

        if self.is_error:
            text.append("❌ ", style="red bold")
            text.append(self.ERROR_MESSAGE_HEADER, style="bold red")

        if not self._has_meaningful_diff:
            return super().visualize

        assert self.path is not None, "path should be set for meaningful diff"
        # Generate and cache diff visualization
        if not self._diff_cache:
            change_applied = self.command != "view" and not self.is_error
            self._diff_cache = visualize_diff(
                self.path,
                self.old_content,
                self.new_content,
                n_context_lines=2,
                change_applied=change_applied,
            )

        # Combine error prefix with diff visualization
        text.append(self._diff_cache)
        return text

    @property
    def _has_meaningful_diff(self) -> bool:
        """Check if there's a meaningful diff to display."""
        if self.is_error:
            return False

        if not self.path:
            return False

        if self.command not in (
            "create",
            "str_replace",
            "insert",
            "insert_fun_docs",
            "undo_edit",
        ):
            return False

        # File creation case
        if self.command == "create" and self.new_content and not self.prev_exist:
            return True

        # Only show diff if content actually changed
        if self.command in ("str_replace", "insert", "insert_fun_docs", "undo_edit"):  # noqa: SIM102
            if self.old_content is not None and self.new_content is not None:
                return self.old_content != self.new_content

        return False


class EditorExecutor[EditorActionT](ToolExecutor[EditorActionT, EditorObservation]):
    """Base executor shared by all editor tools.

    Holds a reference to a single shared CustomFileEditor instance and enforces
    the optional allowed_edits_files restriction before delegating to the
    concrete get_observation implementation.
    """

    def __init__(
        self,
        editor: CustomFileEditor,
        allowed_edits_files: list[str] | None = None,
    ):
        self.editor = editor
        self.allowed_edits_files: set[Path] | None = (
            {Path(f).resolve() for f in allowed_edits_files}
            if allowed_edits_files
            else None
        )

    @abstractmethod
    def get_observation(self, action: EditorActionT) -> EditorObservation:
        raise NotImplementedError()

    def _is_write_allowed(self, path: str, command: str) -> EditorObservation | None:
        """Return an error observation if the write is not permitted, else None."""
        if self.allowed_edits_files is None:
            return None
        action_path = Path(path).resolve()
        if action_path not in self.allowed_edits_files:
            return EditorObservation.from_text(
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
        action: EditorActionT,
        conversation: LocalConversation | None = None,
    ) -> EditorObservation:
        try:
            return self.get_observation(action)
        except ToolError as e:
            return EditorObservation.from_text(
                text=e.message,
                command=self._command_name,
                is_error=True,
            )
        except Exception as e:
            logger.error("Exception occurred during editor operation", exc_info=e)
            return EditorObservation.from_text(
                text=str(e),
                command=self._command_name,
                is_error=True,
            )

    @property
    def _command_name(self) -> str:
        """Derived command name used in error fallback; subclasses override."""
        return "unknown"


class EditorTool(ToolDefinition[EditorAction, EditorObservation]):
    """Base tool class for all editor tools."""

    @classmethod
    def create(
        cls,
        description: str,
        action_type: type[EditorAction],
        executor: EditorExecutor,
        annotations: ToolAnnotations | None = None,
    ) -> Sequence[ToolDefinition[EditorAction, EditorObservation]]:
        kwargs: dict = {
            "description": description,
            "action_type": action_type,
            "executor": executor,
        }
        if annotations is not None:
            kwargs["annotations"] = annotations
        return [cls(**kwargs)]


class EditorViewAction(EditorAction):
    """View a file or directory."""

    path: str = Field(description="Absolute path to file or directory.")

    view_range: list[int] | None = Field(
        default=None,
        description=(
            "Optional line range when path points to a file. "
            "If omitted the full file is shown. "
            "If provided, the file will be shown in the indicated line number range, "
            "e.g. [11, 12] will show lines 11 and 12. Indexing at 1 to start. "
            "Setting `[start_line, -1]` shows all lines from `start_line` to end."
        ),
    )


class EditorViewExecutor(EditorExecutor[EditorViewAction]):
    @property
    def _command_name(self) -> str:
        return "view"

    @override
    def get_observation(self, action: EditorViewAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("view", _path)
        return self.editor.view(_path, action.view_range)


class EditorViewTool(EditorTool):
    pass


class EditorCreateAction(EditorAction):
    """Create a new file with the given content."""

    path: str = Field(description="Absolute path for the new file to create.")

    file_text: str = Field(
        description="The content of the file to be created.",
    )


class EditorCreateExecutor(EditorExecutor[EditorCreateAction]):
    @property
    def _command_name(self) -> str:
        return "create"

    @override
    def get_observation(self, action: EditorCreateAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("create", _path)

        if err := self._is_write_allowed(action.path, "create"):
            return err

        self.editor.write_file(_path, action.file_text)
        self.editor._history_manager.add_history(_path, action.file_text)

        return EditorObservation.from_text(
            text=f"File created successfully at: {_path}",
            command="create",
            path=str(_path),
            new_content=action.file_text,
            prev_exist=False,
        )


class EditorCreateTool(EditorTool):
    pass


class EditorStrReplaceAction(EditorAction):
    """Replace an exact string in a file."""

    path: str = Field(description="Absolute path to the file.")

    old_str: str = Field(
        description=(
            "The string in `path` to replace. "
            "Must match EXACTLY one or more consecutive lines "
            "(whitespace and indentation included). "
            "Must be unique in the file; include 3–5 lines of context if needed."
        ),
    )

    new_str: str = Field(
        description=("The replacement string. Must differ from `old_str`."),
    )


class EditorStrReplaceExecutor(EditorExecutor[EditorStrReplaceAction]):
    @property
    def _command_name(self) -> str:
        return "str_replace"

    @override
    def get_observation(self, action: EditorStrReplaceAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("str_replace", _path)

        if err := self._is_write_allowed(action.path, "str_replace"):
            return err

        if action.new_str == action.old_str:
            raise EditorToolParameterInvalidError(
                "new_str",
                action.new_str,
                "No replacement was performed. "
                "`new_str` and `old_str` must be different.",
            )

        return self.editor.str_replace(_path, action.old_str, action.new_str)


class EditorStrReplaceTool(EditorTool):
    pass


class EditorInsertAction(EditorAction):
    """Insert text after a specific line in a file."""

    path: str = Field(description="Absolute path to the file.")

    insert_line: int = Field(
        ge=0,
        description=(
            "The `new_str` will be inserted AFTER this line number of `path`. "
            "Use 0 to insert before the first line."
        ),
    )

    new_str: str = Field(
        description="The string to insert.",
    )


class EditorInsertExecutor(EditorExecutor[EditorInsertAction]):
    @property
    def _command_name(self) -> str:
        return "insert"

    @override
    def get_observation(self, action: EditorInsertAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("insert", _path)

        if err := self._is_write_allowed(action.path, "insert"):
            return err

        return self.editor.insert(_path, action.insert_line, action.new_str)


class EditorInsertTool(EditorTool):
    pass


class EditorInsertFunDocsAction(EditorAction):
    """Insert or replace Rust function doc comments."""

    path: str = Field(description="Absolute path to the file.")

    fun_sigs: list[str] = Field(
        description=(
            "List of function signature strings to search for in the file. "
            "Each must be a substring of the `fn ...` line exactly as it "
            "appears in the file (e.g. `pub fn foo(` or `pub unsafe fn bar`). "
            "The tool locates the line containing this string and automatically finds "
            "the correct insertion point before any `#[...]` attributes."
        ),
    )

    doc_strs: list[str] = Field(
        description=(
            "List of doc comments to insert, corresponding to `fun_sigs`. "
            "Each must contain only `///` comment lines — do not include the function "
            "signature or any other code. "
            "Example: `/// # Safety\\n/// This function requires ...`"
        ),
    )


class EditorInsertFunDocsExecutor(EditorExecutor[EditorInsertFunDocsAction]):
    @property
    def _command_name(self) -> str:
        return "insert_fun_docs"

    @override
    def get_observation(self, action: EditorInsertFunDocsAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("insert_fun_docs", _path)

        if err := self._is_write_allowed(action.path, "insert_fun_docs"):
            return err

        return self.editor.insert_fun_docs(_path, action.fun_sigs, action.doc_strs)


class EditorInsertFunDocsTool(EditorTool):
    pass


class EditorUndoEditAction(EditorAction):
    """Undo the last edit to a file."""

    path: str = Field(description="Absolute path to the file whose last edit to undo.")


class EditorUndoEditExecutor(EditorExecutor[EditorUndoEditAction]):
    @property
    def _command_name(self) -> str:
        return "undo_edit"

    @override
    def get_observation(self, action: EditorUndoEditAction) -> EditorObservation:
        _path = Path(action.path)
        self.editor.validate_path("undo_edit", _path)
        return self.editor.undo_edit(_path)


class EditorUndoEditTool(EditorTool):
    pass


_TOOL_INFO: dict[
    type[EditorTool],
    tuple[type[EditorAction], type[EditorExecutor], str, ToolAnnotations],
] = {
    EditorViewTool: (
        EditorViewAction,
        EditorViewExecutor,
        (
            "View the contents of a file or directory.\n"
            "* On a file: displays `cat -n` output (line-numbered). "
            "Use `view_range` to limit to a line range.\n"
            "* On a directory: lists non-hidden entries up to 2 levels deep.\n"
            "* Long outputs are truncated and marked with `<response clipped>`."
        ),
        ToolAnnotations(
            title="editor_view",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    ),
    EditorCreateTool: (
        EditorCreateAction,
        EditorCreateExecutor,
        (
            "Create a new plain-text file at the given path with the provided "
            "content.\n"
            "* Cannot be used if `path` already exists.\n"
            "* State is persistent across tool calls and discussions with the user."
        ),
        ToolAnnotations(
            title="editor_create",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    EditorStrReplaceTool: (
        EditorStrReplaceAction,
        EditorStrReplaceExecutor,
        (
            "Replace an exact string in a file.\n"
            "* `old_str` must match EXACTLY one or more consecutive lines "
            "(whitespace and indentation included).\n"
            "* `old_str` must be unique in the file; include 3–5 lines of "
            "context if needed.\n"
            "* `new_str` must differ from `old_str`.\n"
            "* Prefer sending all edits to the same file in a single message "
            "with multiple tool calls.\n"
            "* State is persistent across tool calls and discussions with the user."
        ),
        ToolAnnotations(
            title="editor_str_replace",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    EditorInsertTool: (
        EditorInsertAction,
        EditorInsertExecutor,
        (
            "Insert text after a specific line number in a file.\n"
            "* `new_str` is inserted AFTER line `insert_line`. Use `insert_line=0` "
            "to prepend before the first line.\n"
            "* State is persistent across tool calls and discussions with the user."
        ),
        ToolAnnotations(
            title="editor_insert",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    EditorInsertFunDocsTool: (
        EditorInsertFunDocsAction,
        EditorInsertFunDocsExecutor,
        (
            "Add or replace Rust function doc comments (`///`) at function "
            "signatures.\n"
            "* Provide `fun_sigs`: a list of substrings of the `fn ...` lines "
            "exactly as they appear in the file "
            '(e.g. `["pub fn foo(", "pub unsafe fn bar"]`). '
            "The tool locates the matching lines and automatically finds the correct "
            "insertion points before any `#[...]` attributes.\n"
            "* Provide `doc_strs`: a list of doc comments corresponding to "
            "`fun_sigs`.\n"
            "* Use this instead of `editor_str_replace` or `editor_insert` for "
            "doc comments — it handles existing doc comments and attributes "
            "without requiring a fragile exact-match string.\n"
            "* State is persistent across tool calls and discussions with the user."
        ),
        ToolAnnotations(
            title="editor_insert_fun_docs",
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
    EditorUndoEditTool: (
        EditorUndoEditAction,
        EditorUndoEditExecutor,
        (
            "Revert the last edit made to a file.\n"
            "* Each file maintains its own edit history; only the most recent "
            "edit is undone.\n"
            "* State is persistent across tool calls and discussions with the user."
        ),
        ToolAnnotations(
            title="editor_undo_edit",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    ),
}

EDITOR_TOOLS_PROMPT = """\
## editor tools

- Use `editor_str_replace` for all text edits. Prefer sending all edits to the
  same file in a single message with multiple tool calls.
- To add or replace function doc comments, use `editor_insert_fun_docs` — do NOT
  use `editor_str_replace` or `editor_insert` for this. Provide `fun_sigs` as a
  list of substrings of the `fn ...` line
  (e.g. `["pub fn foo(", "pub unsafe fn bar"]`); and `doc_strs` as the
  corresponding doc comments. The tool locates the functions automatically and
  handles existing doc comments and `#[...]` attributes without requiring a
  fragile exact-match string.
- After editing, verify your changes with `git_diff_unstaged` rather than
  re-viewing the file.
"""

_DEFAULT_ENABLED: tuple[type[EditorTool], ...] = (
    EditorViewTool,
    EditorCreateTool,
    EditorStrReplaceTool,
    EditorInsertTool,
    EditorInsertFunDocsTool,
    EditorUndoEditTool,
)


def _make_editor_tools(
    conv_state: ConversationState,
    tool_classes: tuple[type[EditorTool], ...] = _DEFAULT_ENABLED,
) -> Sequence[ToolDefinition]:
    working_dir = conv_state.workspace.working_dir
    shared_editor = CustomFileEditor(workspace_root=working_dir)

    tools: list[ToolDefinition] = []
    for tool_cls in tool_classes:
        if tool_cls not in _TOOL_INFO:
            logger.error(f"Tool class not found: {tool_cls}")
            continue

        action_type, executor_cls, description, annotations = _TOOL_INFO[tool_cls]

        enhanced_description = (
            f"{description}\n\n"
            f"Your current working directory is: {working_dir}\n"
            f"When exploring project structure, start with this directory "
            f"instead of the root filesystem."
        )

        executor = executor_cls(shared_editor)
        tools.extend(
            tool_cls.create(enhanced_description, action_type, executor, annotations)
        )

    return tools


EDITOR_TOOLS = "editor_tools"
register_tool(EDITOR_TOOLS, _make_editor_tools)


class CustomFileEditor:
    """
    A filesystem editor tool that allows the agent to
    - view
    - create
    - navigate
    - edit files
    """

    MAX_FILE_SIZE_MB: int = 10
    _history_manager: FileHistoryManager
    _max_file_size: int
    _encoding_manager: EncodingManager
    _cwd: Path

    def __init__(
        self,
        workspace_root: str | None = None,
        max_file_size_mb: int | None = None,
    ):
        """Initialize the editor.

        Args:
            max_file_size_mb: Maximum file size in MB. If None, uses the default
                MAX_FILE_SIZE_MB.

            workspace_root: Root directory that serves as the current working
                directory for relative path suggestions. Must be an absolute path.
                If None, no path suggestions will be provided for relative paths.
        """
        self._history_manager = FileHistoryManager(max_history_per_file=10)
        self._max_file_size = (
            (max_file_size_mb or self.MAX_FILE_SIZE_MB) * 1024 * 1024
        )  # Convert to bytes

        # Initialize encoding manager
        self._encoding_manager = EncodingManager()

        # Set cwd (current working directory) if workspace_root is provided
        if workspace_root is not None:
            self._cwd = Path(workspace_root).resolve()
        else:
            self._cwd = Path().resolve()

        logger.info(f"CustomFileEditor initialized with cwd: {self._cwd}")

    @with_encoding
    def _count_lines(self, path: Path, encoding: str = "utf-8") -> int:
        """
        Count the number of lines in a file safely.

        Args:
            path: Path to the file
            encoding: The encoding to use when reading the file (auto-detected by
                decorator)

        Returns:
            The number of lines in the file
        """
        with path.open("r", encoding=encoding) as f:
            return sum(1 for _ in f)

    @with_encoding
    def str_replace(
        self,
        path: Path,
        old_str: str,
        new_str: str | None,
    ) -> EditorObservation:
        """
        Implement the str_replace command, which replaces old_str with new_str in
        the file content.

        Args:
            path: Path to the file
            old_str: String to replace
            new_str: Replacement string
            encoding: The encoding to use (auto-detected by decorator)
        """
        self.validate_file(path)
        new_str = new_str or ""

        # Read the entire file first to handle both single-line and multi-line
        # replacements
        file_content = self.read_file(path)

        # Find all occurrences using regex
        # Escape special regex characters in old_str to match it literally
        pattern = re.escape(old_str)
        occurrences = [
            (
                file_content.count("\n", 0, match.start()) + 1,  # line number
                match.group(),  # matched text
                match.start(),  # start position
            )
            for match in re.finditer(pattern, file_content)
        ]

        if not occurrences:
            # We found no occurrences, possibly because of extra white spaces at
            # either the front or back of the string.
            # Remove the white spaces and try again.
            old_str = old_str.strip()
            new_str = new_str.strip()
            pattern = re.escape(old_str)
            occurrences = [
                (
                    file_content.count("\n", 0, match.start()) + 1,  # line number
                    match.group(),  # matched text
                    match.start(),  # start position
                )
                for match in re.finditer(pattern, file_content)
            ]
            if not occurrences:
                raise ToolError(
                    f"No replacement was performed, old_str `{old_str}` did not "
                    f"appear verbatim in {path}."
                )
        if len(occurrences) > 1:
            line_numbers = sorted({line for line, _, _ in occurrences})
            raise ToolError(
                f"No replacement was performed. Multiple occurrences of old_str "
                f"`{old_str}` in lines {line_numbers}. Please ensure it is unique."
            )

        # We found exactly one occurrence
        replacement_line, matched_text, idx = occurrences[0]

        # Create new content by replacing just the matched text
        new_file_content = (
            file_content[:idx] + new_str + file_content[idx + len(matched_text) :]
        )

        # Write the new content to the file
        self.write_file(path, new_file_content)

        # Save the content to history
        self._history_manager.add_history(path, file_content)

        # Create a snippet of the edited section
        start_line = max(0, replacement_line - SNIPPET_CONTEXT_WINDOW)
        end_line = replacement_line + SNIPPET_CONTEXT_WINDOW + new_str.count("\n")

        # Read just the snippet range
        snippet = self.read_file(path, start_line=start_line + 1, end_line=end_line)

        # Prepare the success message
        success_message = f"The file {path} has been edited. "
        success_message += self._make_output(
            snippet, f"a snippet of {path}", start_line + 1
        )

        success_message += (
            "Review the changes and make sure they are as expected. Edit the "
            "file again if necessary."
        )
        return EditorObservation.from_text(
            text=success_message,
            command="str_replace",
            prev_exist=True,
            path=str(path),
            old_content=file_content,
            new_content=new_file_content,
        )

    def view(
        self, path: Path, view_range: list[int] | None = None
    ) -> EditorObservation:
        """
        View the contents of a file or a directory.
        """
        if path.is_dir():
            if view_range:
                raise EditorToolParameterInvalidError(
                    "view_range",
                    str(view_range),
                    "The `view_range` parameter is not allowed when `path` points to "
                    "a directory.",
                )

            # First count hidden files/dirs in current directory only
            # -mindepth 1 excludes . and .. automatically
            _, hidden_stdout, _ = run_shell_cmd(
                rf"find -L {path} -mindepth 1 -maxdepth 1 -name '.*'"
            )
            hidden_count = (
                len(hidden_stdout.strip().split("\n")) if hidden_stdout.strip() else 0
            )

            # Then get files/dirs up to 2 levels deep, excluding hidden entries at
            # both depth 1 and 2
            _, stdout, stderr = run_shell_cmd(
                rf"find -L {path} -maxdepth 2 -not \( -path '{path}/\.*' -o "
                rf"-path '{path}/*/\.*' \) | sort",
                truncate_notice=DIRECTORY_CONTENT_TRUNCATED_NOTICE,
            )
            if stderr:
                return EditorObservation.from_text(
                    text=stderr,
                    command="view",
                    is_error=True,
                    path=str(path),
                    prev_exist=True,
                )
            # Add trailing slashes to directories
            paths = stdout.strip().split("\n") if stdout.strip() else []
            formatted_paths = []
            for p in paths:
                if Path(p).is_dir():
                    formatted_paths.append(f"{p}/")
                else:
                    formatted_paths.append(p)

            msg = [
                f"Here's the files and directories up to 2 levels deep in {path}, "
                "excluding hidden items:\n" + "\n".join(formatted_paths)
            ]
            if hidden_count > 0:
                msg.append(
                    f"\n{hidden_count} hidden files/directories in this directory "
                    f"are excluded. You can use 'ls -la {path}' to see them."
                )
            stdout = "\n".join(msg)
            return EditorObservation.from_text(
                text=stdout,
                command="view",
                path=str(path),
                prev_exist=True,
            )

        # Validate file and count lines
        self.validate_file(path)
        try:
            num_lines = self._count_lines(path)
        except UnicodeDecodeError as e:
            raise ToolError(
                f"Cannot view {path}: file contains binary content that cannot be "
                f"decoded as text. Error: {e}"
            ) from None

        start_line = 1
        if not view_range:
            file_content = self.read_file(path)
            output = self._make_output(file_content, str(path), start_line)

            return EditorObservation.from_text(
                text=output,
                command="view",
                path=str(path),
                prev_exist=True,
            )

        if len(view_range) != 2 or not all(isinstance(i, int) for i in view_range):
            raise EditorToolParameterInvalidError(
                "view_range",
                str(view_range),
                "It should be a list of two integers.",
            )

        start_line, end_line = view_range
        if start_line < 1 or start_line > num_lines:
            raise EditorToolParameterInvalidError(
                "view_range",
                str(view_range),
                f"Its first element `{start_line}` should be within the range of "
                f"lines of the file: {[1, num_lines]}.",
            )

        # Normalize end_line and provide a warning if it exceeds file length
        warning_message: str | None = None
        if end_line == -1:
            end_line = num_lines
        elif end_line > num_lines:
            warning_message = (
                f"We only show up to {num_lines} since there're only {num_lines} "
                "lines in this file."
            )
            end_line = num_lines

        if end_line < start_line:
            raise EditorToolParameterInvalidError(
                "view_range",
                str(view_range),
                f"Its second element `{end_line}` should be greater than or equal "
                f"to the first element `{start_line}`.",
            )

        file_content = self.read_file(path, start_line=start_line, end_line=end_line)

        # Get the detected encoding
        output = self._make_output(
            "\n".join(file_content.splitlines()), str(path), start_line
        )  # Remove extra newlines

        # Prepend warning if we truncated the end_line
        if warning_message:
            output = f"NOTE: {warning_message}\n{output}"

        return EditorObservation.from_text(
            text=output,
            command="view",
            path=str(path),
            prev_exist=True,
        )

    @with_encoding
    def write_file(self, path: Path, file_text: str, encoding: str = "utf-8") -> None:
        """
        Write the content of a file to a given path; raise a ToolError if an
        error occurs.

        Args:
            path: Path to the file to write
            file_text: Content to write to the file
            encoding: The encoding to use when writing the file (auto-detected by
                decorator)
        """
        self.validate_file(path)
        try:
            # Use open with encoding instead of path.write_text
            with path.open("w", encoding=encoding) as f:
                f.write(file_text)

        except Exception as e:
            raise ToolError(f"Ran into {e} while trying to write to {path}") from None

    @with_encoding
    def insert(
        self,
        path: Path,
        insert_line: int,
        new_str: str,
        encoding: str = "utf-8",
    ) -> EditorObservation:
        """
        Implement the insert command, which inserts new_str at the specified line
        in the file content.

        Args:
            path: Path to the file
            insert_line: Line number where to insert the new content
            new_str: Content to insert
            encoding: The encoding to use (auto-detected by decorator)
        """
        # Validate file and read content once
        self.validate_file(path)
        old_file_text = self.read_file(path)
        lines = old_file_text.splitlines()
        num_lines = len(lines)

        if insert_line < 0 or insert_line > num_lines:
            raise EditorToolParameterInvalidError(
                "insert_line",
                str(insert_line),
                f"It should be within the range of allowed values: {[0, num_lines]}",
            )

        new_str_lines = new_str.split("\n")
        new_lines = lines[:insert_line] + new_str_lines + lines[insert_line:]

        new_file_text = "\n".join(new_lines)
        if old_file_text.endswith("\n"):
            new_file_text += "\n"

        self.write_file(path, new_file_text)
        self._history_manager.add_history(path, old_file_text)

        # Build snippet from the new lines
        start_line = max(0, insert_line - SNIPPET_CONTEXT_WINDOW)
        end_line = min(
            len(new_lines),
            insert_line + SNIPPET_CONTEXT_WINDOW + len(new_str_lines),
        )
        snippet = "\n".join(new_lines[start_line:end_line])

        success_message = f"The file {path} has been edited. "
        success_message += self._make_output(
            snippet,
            "a snippet of the edited file",
            max(1, insert_line - SNIPPET_CONTEXT_WINDOW + 1),
        )

        success_message += (
            "Review the changes and make sure they are as expected (correct "
            "indentation, no duplicate lines, etc). Edit the file again if necessary."
        )
        return EditorObservation.from_text(
            text=success_message,
            command="insert",
            prev_exist=True,
            path=str(path),
            old_content=old_file_text,
            new_content=new_file_text,
        )

    @with_encoding
    def insert_fun_doc(
        self,
        path: Path,
        fun_sig: str,
        new_str: str,
        encoding: str = "utf-8",
    ) -> EditorObservation:
        """
        Implement the insert_fun_doc command, which inserts a function documentation
        comment before the function identified by fun_sig.

        Args:
            path: Path to the file
            fun_sig: Substring of the function signature line to search for
            new_str: doc comment to insert
            encoding: The encoding to use (auto-detected by decorator)
        """
        if not fun_sig:
            raise EditorToolParameterInvalidError(
                "fun_sig",
                repr(fun_sig),
                "`fun_sig` cannot be empty.",
            )

        # Validate file and read content once
        self.validate_file(path)
        old_file_text = self.read_file(path)
        lines = old_file_text.splitlines()

        # Locate the function signature line (0-based)
        line_num = next(
            (i for i, line in enumerate(lines) if fun_sig in line),
            None,
        )
        if line_num is None:
            raise EditorToolParameterInvalidError(
                "fun_sig",
                fun_sig,
                f"Could not find `{fun_sig}` in {path}.",
            )

        # Validate that the matched line is actually a Rust fn definition
        if not _FN_SIGNATURE_RE.search(lines[line_num]):
            raise EditorToolParameterInvalidError(
                "fun_sig",
                fun_sig,
                f"The line matching `{fun_sig}` (line {line_num + 1}) does not "
                f"appear to contain a Rust function definition (`fn ...`). "
                f"Got: {lines[line_num]!r}",
            )

        self._history_manager.add_history(path, old_file_text)

        new_str_lines = new_str.splitlines()
        doc_str_lines = []

        # Clean provided doc string — keep only `///` lines
        for line in new_str_lines:
            line = line.strip()
            if line.startswith("///"):
                doc_str_lines.append(line)

        # Walk backwards from the line above the fn to remove any existing doc
        # comment and skip over any #[...] attributes
        insert_at = line_num
        for line in lines[line_num - 1 :: -1]:
            if line.startswith("///"):
                line_idx = insert_at - 1
                lines.pop(line_idx)
                insert_at -= 1
            elif line.startswith("#"):
                # attribute block sits between doc and fn — step over it
                insert_at -= 1
            else:
                break

        # Insert new doc comment
        lines.insert(insert_at, "\n".join(doc_str_lines))

        num_lines = len(lines)
        # Snippet around the insertion point
        start_line = max(0, insert_at - SNIPPET_CONTEXT_WINDOW)
        end_line = min(
            num_lines,
            insert_at + SNIPPET_CONTEXT_WINDOW + len(doc_str_lines),
        )
        snippet = "\n".join(lines[start_line + 1 : end_line])

        new_file_text = "\n".join(lines)
        if old_file_text.endswith("\n"):
            new_file_text += "\n"
        self.write_file(path, new_file_text)

        success_message = f"The file {path} has been edited. "
        success_message += self._make_output(
            snippet,
            "a snippet of the edited file",
            max(1, insert_at - SNIPPET_CONTEXT_WINDOW + 1),
        )
        success_message += (
            "Review the changes and make sure they are as expected (correct "
            "indentation, no duplicate lines, etc). Edit the file again if necessary."
        )
        return EditorObservation.from_text(
            text=success_message,
            command="insert_fun_doc",
            prev_exist=True,
            path=str(path),
            old_content=old_file_text,
            new_content=new_file_text,
        )

    def insert_fun_docs(
        self,
        path: Path,
        fun_sigs: list[str],
        doc_strs: list[str],
    ) -> EditorObservation:
        """
        Batch version of insert_fun_doc that processes multiple function signatures.

        Args:
            path: Path to the file
            fun_sigs: List of function signature substrings to search for
            doc_strs: List of doc comments corresponding to fun_sigs

        Returns:
            Aggregated EditorObservation showing all changes and warnings
        """
        # Validate equal lengths
        if len(fun_sigs) != len(doc_strs):
            raise EditorToolParameterInvalidError(
                "fun_sigs/doc_strs",
                f"lengths {len(fun_sigs)} vs {len(doc_strs)}",
                "The lengths of `fun_sigs` and `doc_strs` must be equal.",
            )

        # Read initial file state
        old_file_text = self.read_file(path)

        successful_sigs = []
        warnings = []
        snippets = []  # Collect snippets from each successful update

        # Process each function signature
        for fun_sig, doc_str in zip(fun_sigs, doc_strs, strict=True):
            # Skip empty signatures
            if not fun_sig:
                warnings.append("Skipped empty `fun_sig`.")
                continue

            # Skip empty doc strings (after cleaning)
            cleaned_lines = [
                line.strip()
                for line in doc_str.splitlines()
                if line.strip().startswith("///")
            ]
            if not cleaned_lines:
                warnings.append(
                    f"Skipped `{fun_sig}` - no valid `///` lines in doc_str."
                )
                continue

            try:
                # Call existing insert_fun_doc method
                obs = self.insert_fun_doc(path, fun_sig, doc_str)
                successful_sigs.append(fun_sig)

                # Extract snippet from the observation text
                snippets.append(obs.text)

            except (EditorToolParameterInvalidError, ToolError) as e:
                # Catch errors and add to warnings
                error_msg = e.message if hasattr(e, "message") else str(e)
                warnings.append(f"Skipped `{fun_sig}` - {error_msg}")
                continue

        # Read final file state
        new_file_text = self.read_file(path)

        # Check if any updates succeeded
        if not successful_sigs:
            msg = f"No valid function signatures were updated in {path}."
            if warnings:
                msg += "\n\nWarnings:\n- " + "\n- ".join(warnings)
            raise ToolError(msg)

        # Construct aggregated success message
        success_message = f"The file {path} has been edited.\n"
        success_message += f"Successfully updated {len(successful_sigs)} function(s):\n"
        for sig in successful_sigs:
            success_message += f"  - {sig}\n"

        if warnings:
            success_message += f"\nSkipped {len(warnings)} item(s):\n"
            for warning in warnings:
                success_message += f"  - {warning}\n"

        # Concatenate all snippets
        success_message += "\n" + "=" * 60 + "\n"
        success_message += "Snippets of changes:\n"
        success_message += "=" * 60 + "\n"
        for i, snippet_text in enumerate(snippets, 1):
            success_message += f"\n--- Change {i}/{len(snippets)} ---\n"
            success_message += snippet_text
            if i < len(snippets):
                success_message += "\n"

        success_message += (
            "\nReview the changes and make sure they are as expected (correct "
            "indentation, no duplicate lines, etc). Edit the file again if necessary."
        )

        return EditorObservation.from_text(
            text=success_message,
            command="insert_fun_docs",
            prev_exist=True,
            path=str(path),
            old_content=old_file_text,
            new_content=new_file_text,
        )

    def undo_edit(self, path: Path) -> EditorObservation:
        """
        Implement the undo_edit command.
        """
        current_text = self.read_file(path)
        old_text = self._history_manager.pop_last_history(path)
        if old_text is None:
            raise ToolError(f"No edit history found for {path}.")

        self.write_file(path, old_text)

        return EditorObservation.from_text(
            text=(
                f"Last edit to {path} undone successfully. "
                f"{self._make_output(old_text, str(path))}"
            ),
            command="undo_edit",
            path=str(path),
            prev_exist=True,
            old_content=current_text,
            new_content=old_text,
        )

    def validate_path(self, command: str, path: Path) -> None:
        """
        Check that the path/command combination is valid.

        Validates:
        1. Path is under the cwd
        2. Path and command are compatible
        """
        if not path.resolve().is_relative_to(self._cwd):
            message = (
                "The path should always be under the current working directory "
                f"({self._cwd}) either absolute or relative to it."
            )

            raise EditorToolParameterInvalidError(
                "path",
                str(path),
                message,
            )

        # Check if path and command are compatible
        if command == "create" and path.exists():
            raise EditorToolParameterInvalidError(
                "path",
                str(path),
                f"File already exists at: {path}. Cannot overwrite files using "
                "command `create`.",
            )
        if command != "create" and not path.exists():
            raise EditorToolParameterInvalidError(
                "path",
                str(path),
                f"The path {path} does not exist. Please provide a valid path.",
            )
        if command != "view" and path.is_dir():
            raise EditorToolParameterInvalidError(
                "path",
                str(path),
                f"The path {path} is a directory and only the `view` command can "
                "be used on directories.",
            )

    def validate_file(self, path: Path) -> None:
        """
        Validate a file for reading or editing operations.

        Args:
            path: Path to the file to validate

        Raises:
            FileValidationError: If the file fails validation
        """
        # Skip validation for directories or non-existent files (for create command)
        if not path.exists() or not path.is_file():
            return

        # Check file size
        file_size = path.stat().st_size
        max_size = self._max_file_size
        if file_size > max_size:
            raise FileValidationError(
                path=str(path),
                reason=(
                    f"File is too large ({file_size / 1024 / 1024:.1f}MB). "
                    f"Maximum allowed size is {int(max_size / 1024 / 1024)}MB."
                ),
            )

        if is_binary(str(path)):
            raise FileValidationError(
                path=str(path),
                reason=(
                    "File appears to be binary and this file type cannot be read "
                    "or edited by this tool."
                ),
            )

    @with_encoding
    def read_file(
        self,
        path: Path,
        start_line: int | None = None,
        end_line: int | None = None,
        encoding: str = "utf-8",  # Default will be overridden by decorator
    ) -> str:
        """
        Read the content of a file from a given path; raise a ToolError if an
        error occurs.

        Args:
            path: Path to the file to read
            start_line: Optional start line number (1-based). If provided with
                end_line, only reads that range.
            end_line: Optional end line number (1-based). Must be provided with
                start_line.
            encoding: The encoding to use when reading the file (auto-detected by
                decorator)
        """
        self.validate_file(path)
        try:
            if start_line is not None and end_line is not None:
                # Read only the specified line range
                lines = []
                with path.open("r", encoding=encoding) as f:
                    for i, line in enumerate(f, 1):
                        if i > end_line:
                            break
                        if i >= start_line:
                            lines.append(line)
                return "".join(lines)
            if start_line is not None or end_line is not None:
                raise ValueError(
                    "Both start_line and end_line must be provided together"
                )
            # Use line-by-line reading to avoid loading entire file into memory
            with path.open("r", encoding=encoding) as f:
                return "".join(f)
        except Exception as e:
            raise ToolError(f"Ran into {e} while trying to read {path}") from None

    def _make_output(
        self,
        snippet_content: str,
        snippet_description: str,
        start_line: int = 1,
        is_converted_markdown: bool = False,
    ) -> str:
        """
        Generate output for the CLI based on the content of a code snippet.
        """
        # If the content is converted from Markdown, we don't need line numbers
        if is_converted_markdown:
            snippet_content = maybe_truncate(
                snippet_content,
                truncate_after=MAX_RESPONSE_LEN_CHAR,
                truncate_notice=BINARY_FILE_CONTENT_TRUNCATED_NOTICE,
            )
            return (
                f"Here's the content of the file {snippet_description} displayed in "
                "Markdown format:\n" + snippet_content + "\n"
            )

        snippet_content = maybe_truncate(
            snippet_content,
            truncate_after=MAX_RESPONSE_LEN_CHAR,
            truncate_notice=TEXT_FILE_CONTENT_TRUNCATED_NOTICE,
        )

        snippet_content = "\n".join(
            [
                f"{i + start_line:6}\t{line}"
                for i, line in enumerate(snippet_content.split("\n"))
            ]
        )
        return (
            f"Here's the result of running `cat -n` on {snippet_description}:\n"
            + snippet_content
            + "\n"
        )
