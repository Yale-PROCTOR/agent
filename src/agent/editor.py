"""Adapted from strands_tools.editor"""

import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from strands import tool

# Global content history cache
CONTENT_HISTORY = {}


def save_content_history(path: Path, content: str) -> None:
    """Save file content to history cache."""
    CONTENT_HISTORY[path.name] = content


def get_last_content(path: Path) -> Optional[str]:
    """Get last known content for a file."""
    return CONTENT_HISTORY.get(path.name)


def find_context_line(
    content: str,
    search_text: str,
    fuzzy: bool = False,
) -> int:
    """Find line number based on contextual search.

    Args:
        content: File content to search
        search_text: Text to find
        fuzzy: Enable fuzzy matching

    Returns:
        Line number (0-based) or -1 if not found
    """
    lines = content.split("\n")

    if fuzzy:
        # Convert search text to regex pattern
        pattern = ".*".join(map(re.escape, search_text.strip().split()))
        for i, line in enumerate(lines):
            if re.search(pattern, line, re.IGNORECASE):
                return i
    else:
        for i, line in enumerate(lines):
            if search_text in line:
                return i

    return -1


def validate_pattern(pattern: str) -> bool:
    """Validate regex pattern."""
    try:
        re.compile(pattern)
        return True
    except re.error:
        return False


def format_dir_tree(path: Path) -> str:
    items = [str(item.relative_to(path)) for item in path.rglob("*") if item.is_file()]
    return "\n".join(items)


@tool
def editor(
    command: str,
    path: str,
    file_text: Optional[str] = None,
    insert_line: Optional[Union[str, int]] = None,
    new_str: Optional[str] = None,
    old_str: Optional[str] = None,
    pattern: Optional[str] = None,
    search_text: Optional[str] = None,
    fuzzy: bool = False,
    view_range: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """
    Editor tool designed to do changes iteratively on multiple files.

    This tool provides a comprehensive interface for file operations,
    including viewing, modifying, and searching files.

    IMPORTANT ERROR PREVENTION:
    1. Command-Specific Requirements:
       - insert command: BOTH new_str AND insert_line REQUIRED
       - insert_fun_doc command: BOTH new_str AND insert_line REQUIRED
       - str_replace: Both old_str and new_str are required
       - pattern_replace: Both pattern and new_str required
       - insert: Both new_str and insert_line required
       - find_line: search_text required

    Command Details:
    --------------
    1. view:
       - Displays specific file line ranges with view_range
       - Shows directory structure for directory paths

    2. str_replace:
       - Replaces exact string matches in a file
       - Creates automatic backup before modification
       - Returns details about number of replacements

    3. pattern_replace:
       - Uses regex patterns for advanced text replacement
       - Validates patterns before execution
       - Creates automatic backup before modification

    4. insert:
       - Inserts text AFTER a specified line
       - Supports finding insertion points by line number or search text
       - Shows context around insertion point

    5. insert_fun_doc:
       - Inserts a function doc comment
       - Requires `new_str` to be the doc comment to be inserted
       - Requires `insert_line` to be the function signature to be searched
       - Places the doc comment on top of the function signature

    6. find_line:
       - Finds line numbers matching search text
       - Supports fuzzy matching for flexible searches
       - Shows context around found line

    7. undo_edit:
       - Reverts to the most recent backup
       - Removes the backup file after restoration
       - Updates content cache with restored version

    Args:
        command:
            The commands to run: `view`, `str_replace`, `pattern_replace`, `insert`,
            `insert_fun_doc`, `find_line`, `undo_edit`.

        path:
            Absolute path to file or directory, e.g. `/repo/file.py` or
            `/repo`. User paths with tilde (~) are automatically expanded.

        insert_line:
            Required parameter of `insert` command: The `new_str`
            will be inserted AFTER the line `insert_line` of `path`.
            `insert_line` can be an integer or a string. Also, required
            parameter of `insert_fun_doc` command, which should only
            be the function signature string.

        new_str:
            Required parameter containing the new string for `str_replace`,
            `pattern_replace`, `insert`, or `insert_fun_doc` commands.

        old_str:
            Required parameter of `str_replace` command containing the
            exact string to replace.

        pattern:
            Required parameter of `pattern_replace` command containing the regex
            pattern to match.

        search_text:
            Text to search for in `find_line` command. Supports fuzzy matching.

        fuzzy:
            Enable fuzzy matching for `find_line` command.

        view_range:
            Optional parameter of `view` command when path is a file.
            Line range to show [start, end]. Supports negative indices.

    Returns:
        Dict containing status and response content in the format:
        {
            "status": "success|error",
            "content": [{"text": "Response message"}]
        }

        Success case: Returns details about the operation performed
        Error case: Returns information about what went wrong

    Examples:
        1. View a file from line 10 up to line 20:
            editor(
               command="view",
               path="/path/to/file.py",
               view_range=[10,20]
            )

        2. Replace text:
            editor(
               command="str_replace",
               path="/path/to/file.py",
               old_str="old",
               new_str="new"
            )

        3. Insert after line 10:
            editor(
                command="insert",
                path="/path/to/file.py",
                insert_line=10,
                new_str="// New line"
            )

        4. Insert after a specific text:
            editor(
                command="insert",
                path="/path/to/file.py",
                insert_line="pub fn main",
                new_str="// comment"
            )

        5. Insert function doc comment:
            editor(
                command="insert_fun_doc",
                path="/path/to/file.py",
                insert_line="pub unsafe fn foo(u: i32)",
                new_str="/// # Safety\n/// comment 1\n/// comment 2",
            )

        6. Find a line containing text:
            editor(
                command="find_line",
                path="/path/to/file.py",
                search_text="use foo::bar;"
            )

        7. Undo recent change:
            editor(
                command="undo_edit",
                path="/path/to/file.py"
            )
    """
    try:
        path = Path(path).expanduser()

        # allow only subpaths of src
        allowed_parent = Path("src").resolve()
        if not path.resolve().is_relative_to(allowed_parent):
            raise ValueError("Access is restricted to files in ./src/")

        if not command:
            raise ValueError("Command is required")

        # Validate command
        valid_commands = [
            "view",
            "str_replace",
            "pattern_replace",
            "insert",
            "insert_fun_doc",
            "find_line",
            "undo_edit",
        ]
        if command not in valid_commands:
            raise ValueError(
                f"Unknown command: {command}. "
                f"Valid commands: {', '.join(valid_commands)}"
            )

        result = ""

        if command == "view":
            if path.is_file():
                # Check content history first
                content = get_last_content(path)
                if content is None:
                    with open(path, "r") as f:
                        content = f.read()
                    save_content_history(path, content)

                if view_range:
                    lines = content.split("\n")
                    start = max(0, view_range[0] - 1)
                    end = min(len(lines), view_range[1])
                    content = "\n".join(lines[start:end])

                result = f"File content:\n{content}"

            elif path.is_dir():
                content = format_dir_tree(path)
                result = f"Directory content:\n{content}"

            else:
                raise ValueError(f"Path {path} does not exist")

        elif command == "str_replace":
            if not old_str or new_str is None:
                raise ValueError(
                    "Both old_str and new_str are required for str_replace command"
                )

            # Check content history first
            content = get_last_content(path)
            if content is None:
                with open(path, "r") as f:
                    content = f.read()
                save_content_history(path, content)

            # Count occurrences
            count = content.count(old_str)
            if count == 0:
                # Return existing content if no matches
                raise ValueError(f"old_str not found in {path}")

            # Make replacements and backup
            new_content = content.replace(old_str, new_str)
            disable_backup = (
                os.environ.get("EDITOR_DISABLE_BACKUP", "").lower() == "true"
            )
            if not disable_backup:
                backup_path = f"{path}.bak"
                shutil.copy2(path, backup_path)

            # Write new content and update cache
            with open(path, "w") as f:
                f.write(new_content)
            save_content_history(path, new_content)

            result = (
                f"Text replacement complete, File: {path}\n"
                f"Replaced {count} occurrence{'s' if count > 1 else ''}\n"
            )

        elif command == "pattern_replace":
            if not pattern or new_str is None:
                raise ValueError(
                    "Both pattern and new_str are required for pattern_replace command"
                )

            # Validate pattern
            if not validate_pattern(pattern):
                raise ValueError(f"Invalid regex pattern: {pattern}")

            # Check content history
            content = get_last_content(path)
            if content is None:
                with open(path, "r") as f:
                    content = f.read()
                save_content_history(path, content)

            # Compile pattern and find matches
            regex = re.compile(pattern)
            matches = list(regex.finditer(content))
            if not matches:
                return {
                    "status": "success",
                    "content": [{"text": f"pattern '{pattern}' not found in {path}."}],
                }

            # Make replacements and backup
            new_content = regex.sub(new_str, content)
            disable_backup = (
                os.environ.get("EDITOR_DISABLE_BACKUP", "").lower() == "true"
            )
            if not disable_backup:
                backup_path = f"{path}.bak"
                shutil.copy2(path, backup_path)
            else:
                backup_path = "Disabled"

            # Write new content and update cache
            with open(path, "w") as f:
                f.write(new_content)
            save_content_history(path, new_content)

            result = (
                f"Pattern replacement complete, File: {path}\n"
                f"Pattern: {pattern}\n"
                f"New string: {new_str}\n"
                f"Matches: {len(matches)}"
            )

        elif command == "insert":
            if not new_str or insert_line is None:
                raise ValueError(
                    "Both new_str and insert_line are required for insert command"
                )

            # Get content
            content = get_last_content(path)
            if content is None:
                with open(path, "r") as f:
                    content = f.read()
                save_content_history(path, content)

            lines = content.split("\n")

            # Handle string-based line finding
            if isinstance(insert_line, str):
                line_num = find_context_line(content, insert_line, fuzzy)
                if line_num == -1:
                    return {
                        "status": "success",
                        "content": [
                            {
                                "text": (
                                    "Could not find insertion point "
                                    f"'{insert_line}' in {path}. "
                                )
                            }
                        ],
                    }
                insert_line = line_num

            # Validate line number
            if insert_line < 0 or insert_line > len(lines):
                raise ValueError(f"insert_line {insert_line} is out of range")

            # Make backup
            disable_backup = (
                os.environ.get("EDITOR_DISABLE_BACKUP", "").lower() == "true"
            )
            if not disable_backup:
                backup_path = f"{path}.bak"
                shutil.copy2(path, backup_path)

            # Insert and write
            lines.insert(insert_line, new_str)
            new_content = "\n".join(lines)
            with open(path, "w") as f:
                f.write(new_content)
            save_content_history(path, new_content)

            # Show context
            result = (
                f"Text insertion complete.\nFile: {path}\n"
                f"Inserted at line {insert_line}"
            )

        elif command == "insert_fun_doc":
            if not new_str or insert_line is None:
                raise ValueError(
                    "Both new_str and insert_line are required for "
                    "insert_fun_doc command"
                )
            elif not isinstance(insert_line, str):
                raise ValueError(
                    "insert_line should be a string for insert_fun_doc command"
                )

            # Get content
            content = get_last_content(path)
            if content is None:
                with open(path, "r") as f:
                    content = f.read()
                save_content_history(path, content)

            lines = content.split("\n")

            # Handle string-based line finding
            fun_sig = insert_line
            fun_sig_line_num = find_context_line(content, fun_sig, fuzzy)
            if fun_sig_line_num == -1:
                return {
                    "status": "success",
                    "content": [
                        {
                            "text": (
                                f"Could not find function signature '{fun_sig}' "
                                f"in {path}."
                            )
                        }
                    ],
                }

            # Validate line number
            if fun_sig_line_num < 0 or fun_sig_line_num > len(lines):
                raise ValueError(
                    f"Function signature's line number {fun_sig_line_num} "
                    f"is out of range"
                )

            # Make backup
            disable_backup = (
                os.environ.get("EDITOR_DISABLE_BACKUP", "").lower() == "true"
            )
            if not disable_backup:
                backup_path = f"{path}.bak"
                shutil.copy2(path, backup_path)

            # Find and remove possible previous doc comment
            for line in lines[fun_sig_line_num - 1 :: -1]:
                if line.startswith("///"):
                    line_idx = fun_sig_line_num - 1
                    lines.pop(line_idx)
                    fun_sig_line_num -= 1
                elif line.startswith("#"):
                    # found function attribute
                    # attributes come after the doc comment
                    fun_sig_line_num -= 1
                else:
                    # doc comment ended
                    break

            # Insert and write
            doc_comment_lines = new_str.rstrip().splitlines()
            doc_len = len(doc_comment_lines)
            for line in doc_comment_lines[::-1]:
                if not line.startswith("///"):
                    doc_comment_lines.pop(doc_len - 1)
                    doc_len -= 1

            doc_comment = "\n".join(doc_comment_lines)

            lines.insert(fun_sig_line_num, doc_comment)
            new_content = "\n".join(lines)
            with open(path, "w") as f:
                f.write(new_content)
            save_content_history(path, new_content)

            # Show context
            result = (
                f"Function doc comment insertion complete.\nFile: {path}\n"
                f"Inserted at line {fun_sig_line_num} for function `{fun_sig}`"
            )

        elif command == "find_line":
            if not search_text:
                raise ValueError("search_text is required for find_line command")

            # Get content
            content = get_last_content(path)
            if content is None:
                with open(path, "r") as f:
                    content = f.read()
                save_content_history(path, content)

            # Find line
            line_num = find_context_line(content, search_text, fuzzy)

            if line_num == -1:
                return {
                    "status": "success",
                    "content": [
                        {"text": f"Could not find '{search_text}' in {path}."},
                    ],
                }

            # Show context
            lines = content.split("\n")

            result = f"Line found in file.\nFile: {path}\nLine number: {line_num + 1}"

        elif command == "undo_edit":
            backup_path = f"{path}.bak"

            if not os.path.exists(backup_path):
                raise ValueError(f"No backup file found for {path}")

            # Restore from backup
            shutil.copy2(backup_path, path)
            os.remove(backup_path)

            # Update cache from backup
            with open(path, "r") as f:
                content = f.read()
            save_content_history(path, content)

            result = f"Successfully reverted changes to {path}"

        else:
            raise ValueError(f"Unknown command: {command}")

        return {
            "status": "success",
            "content": [{"text": result}],
        }

    except Exception as e:
        return {
            "status": "error",
            "content": [{"text": f"Error: {str(e)}"}],
        }


class EditorTools:
    def __init__(self):
        os.environ["BYPASS_TOOL_CONSENT"] = "true"

    editor_prompt = """\
    >> editor <<

    - Use the `editor` tool to make the appropriate changes in the
    source code files. The files that need change are in the `src` directory.

    - Since the current working directory contains the project, the path
    arguments to the `editor` should be relative, like `src/main.rs` or `./src/main.rs`
    Do not use a leading `/`, because it changes the project directory.

    - Use the file and line numbers included in the clippy errors and lints.
    For example if you see: `--> src/main.rs 42:17`, this means that the
    lint refers to file `src/main.rs` at line `42` and column `17`.

    - To add missing safety documentation use only the `insert_fun_doc` command.
    Given the function signature and the doc comment, it will automatically insert
    the doc comment saving you time and effort.

    - If one of your changes introduce any unexpected errors or lints,
    you **should use** the git tools and **not** the `undo_edit` command."""

    def get_editor_tool(self) -> any:
        return editor


if __name__ == "__main__":
    from sys import argv

    source_dir = argv[1]
    os.chdir(source_dir)

    def format_print(title, dct):
        dct_str = str(dct).encode().decode("unicode-escape")
        print(f"{title}\n{dct_str}\n\n")

    format_print(
        "view src",
        editor(command="view", path="src", view_range=[10, 20]),
    )

    format_print(
        "view src/main.rs",
        editor(command="view", path="src/main.rs", view_range=[10, 20]),
    )

    format_print(
        "view src/none.rs",
        editor(command="view", path="src/none.rs", view_range=[0, 5]),
    )

    format_print(
        "view Cargo.toml",
        editor(command="view", path="Cargo.toml"),
    )

    format_print(
        "insert_fun_doc",
        editor(
            command="insert_fun_doc",
            path="src/main.rs",
            insert_line="pub(crate) fn good()",
            new_str="/// # Safety\n/// comment 1\n/// comment 2\n#[derive(debug)]\npub fn foo\n",
        ),
    )
