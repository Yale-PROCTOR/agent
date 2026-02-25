"""Adapted from strands_tools.editor"""

import functools
import os
import re
import shutil
from pathlib import Path
from typing import Any

from strands.tools import tool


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
        # if needed in the future
        os.environ["BYPASS_TOOL_CONSENT"] = "true"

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
        def run_method(self, path: Path, *args, **kwargs) -> dict:
            try:
                command = func.__name__
                self._validate_args(command, path)
                result = func(self, path, *args, **kwargs)
                status = "success"

            except Exception as e:
                result = f"Error: {str(e)}"
                status = "error"

            return {
                "status": status,
                "content": [{"text": result}],
            }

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


class EditorTools:
    def __init__(
        self,
        allowed_dirs: list[Path] | None = None,
        allowed_files: list[Path] | None = None,
    ):
        self.editor = Editor(allowed_dirs, allowed_files)

    editor_prompt = """\
    >> editor tools <<

    - Use the editor tools to make the appropriate changes in the source code files.

    - Since the current working directory contains the project, the path
    arguments to the editor tools should be relative, like `src/main.rs` or
    `./src/main.rs`.

    - CRITICAL: Do NOT load entire files. Use `editor_view` ONLY with specific,
    narrow `view_range`s (e.g., viewing 10-20 lines around the error).

    - Do NOT use `editor_view` to verify your edits after making them. Use
    `git_diff_unstaged` instead.

    - To add missing safety documentation use only the `insert_fun_doc` command.
    Given the function signature and the doc comment, it will automatically insert
    the doc comment saving you time and effort.
    """

    def get_tools(self) -> list[Any]:
        return [
            self.editor_view,
            self.editor_str_replace,
            self.editor_pattern_replace,
            self.editor_insert,
            self.editor_insert_fun_doc,
            self.editor_find_line,
            # self.editor_undo_edit,
        ]

    @tool
    def editor_view(self, path: str, view_range: tuple[int, int] | None = None) -> dict:
        """Editor tool to view files and directories.

        If `path` is a file, you can also view specific file line ranges using
        the `view_range` argument, which has the format `(start, end)`

        If `path` is a directory, you can view its contents.

        Example:
            View a file from line 10 up to line 20:
                editor_view(
                    path="/path/to/file",
                    view_range=[10,20],
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """

        return self.editor.view(
            path=Path(path),
            view_range=view_range,
        )

    @tool
    def editor_str_replace(
        self,
        path: str,
        old_str: str,
        new_str: str,
    ) -> dict:
        """Editor tool to replace text.

        Replaces exact string matches in a file
        Returns details about number of replacements

        Example:
            Replace text:
                editor_str_replace(
                    path="/path/to/file",
                    old_str="text-to-replace",
                    new_str="new-text"
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """

        return self.editor.str_replace(
            path=Path(path),
            old_str=old_str,
            new_str=new_str,
        )

    @tool
    def editor_pattern_replace(
        self,
        path: str,
        pattern: str,
        new_str: str,
    ) -> dict:
        """Editor tool to replace patterns of text.

        Uses regex patterns for advanced text replacement
        Validates patterns before execution

        Example:
            Replace pattern:
                editor_pattern_replace(
                    path="/path/to/file",
                    pattern="pattern-to-use",
                    new_str="new-text"
                )

         Returns dictionary:
             {
                 "status": "success|error",
                 "content": [{"text": "operation details or error cause"}]
             }
        """

        return self.editor.pattern_replace(
            path=Path(path),
            pattern=pattern,
            new_str=new_str,
        )

    @tool
    def editor_insert(
        self,
        path: str,
        new_str: str,
        insert_line: str | int,
        fuzzy: bool = False,
    ) -> dict:
        """Editor tool to insert text.

        Supports finding insertion points by search text or line number

        The `new_str` is inserted at the insertion point and the previous
        content is shifted one line down. For instance, if we insert text
        at line 10 we will have the following before and after content:
        ```                                  ```
        line-9-text      insert 'new-text'   line-9-text
        line-10-text   ------------------->  new-text
                           at line 10        line-10-text
        ```                                  ```

        Example:
            Insert at line 10:
                editor_insert(
                    path="/path/to/file",
                    insert_line=10,
                    new_str="new line"
                )

            Insert after a specific text:
                editor_insert(
                    path="/path/to/file",
                    insert_line="pub fn main",
                    new_str="new line"
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """

        return self.editor.insert(
            path=Path(path),
            insert_line=insert_line,
            new_str=new_str,
            fuzzy=fuzzy,
        )

    @tool
    def editor_insert_fun_doc(self, path: str, fun_sig: str, doc_str: str) -> dict:
        """Editor tool to insert function documentation comment.

        The `fun_sig` is the (first line of the) function signature of the
        target function, and the `doc_str` is only the documentation comment.
        The tool places the doc comment on top of the function signature.

        Note that the `fun_sig` should be **exactly** as it appears in the file.
        If the function signature is split among many lines, the `fun_sig` can
        either be only the first line, or exactly the signature.

        Example:
            Insert function doc comment:
                editor_insert_fun_doc(
                    path="/path/to/file.py",
                    insert_line="pub unsafe fn foo(u: i32)",
                    new_str="/// # Safety\n/// comment 1\n/// comment 2",
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """
        return self.editor.insert_fun_doc(
            path=Path(path),
            fun_sig=fun_sig,
            doc_str=doc_str,
        )

    @tool
    def editor_find_line(
        self,
        path: str,
        search_str: str,
        fuzzy: bool = False,
    ) -> dict:
        """Editor tool to find the line numbers of specific text.

        The tools also supports fuzzy matching for flexible searches

        Example:
            Find a line containing text:
                editor(
                    path="/path/to/file",
                    search_text="use foo::bar;"
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """
        return self.editor.find_line(
            path=Path(path),
            search_str=search_str,
            fuzzy=fuzzy,
        )

    @tool
    def editor_undo_edit(self, path: str) -> dict:
        """Editor tool to revert the last changes.

        Reverts only to the most recent backup
        Only the latest changes are backed up

        Example:
            Undo recent change:
                editor(
                    path="/path/to/file.py"
                )

        Returns dictionary:
            {
                "status": "success|error",
                "content": [{"text": "operation details or error cause"}]
            }
        """
        return self.editor.undo_edit(
            path=Path(path),
        )
