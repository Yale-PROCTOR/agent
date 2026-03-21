from __future__ import annotations

import subprocess
from collections.abc import Sequence
from pathlib import Path

from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.tool import (
    ToolAnnotations,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.utils import sanitized_env
from openhands.tools.grep.definition import (
    TOOL_DESCRIPTION,
    GrepAction,
    GrepObservation,
)
from openhands.tools.grep.impl import GrepExecutor


class CustomGrepExecutor(GrepExecutor):
    def _execute_with_ripgrep(
        self,
        action: GrepAction,
        search_path: Path,
    ) -> GrepObservation:
        """Execute grep content search using ripgrep."""
        cmd = [
            "rg",
            "-n",  # line-number
            "--no-heading",  # show matches as file:line:content
            "-i",  # ignore-case
            "-H",  # print file path with the matched lines
            action.pattern,
            str(search_path),
            "--sortr=modified",
        ]

        # Apply include glob pattern if specified
        if action.include:
            cmd.extend(["-g", action.include])

        # Execute ripgrep
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=sanitized_env(),
        )

        # Parse output into matches
        matches = []
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                if line:
                    matches.append(self._to_relative_path(line))
                    # Limit to first 100 matches
                    if len(matches) >= 100:
                        break

        truncated = len(matches) >= 100

        output = self._format_output(
            matches=matches,
            pattern=action.pattern,
            search_path=str(search_path),
            include_pattern=action.include,
            truncated=truncated,
        )

        return GrepObservation.from_text(
            text=output,
            matches=matches,
            pattern=action.pattern,
            search_path=str(search_path),
            include_pattern=action.include,
            truncated=truncated,
        )

    def _execute_with_grep(
        self,
        action: GrepAction,
        search_path: Path,
    ) -> GrepObservation:
        """Execute grep content search using grep."""
        cmd = [
            "grep",
            "-r",  # recursive
            "-n",  # line-number
            "-I",  # ignore binary files
            "-i",  # ignore-case
            "-H",  # print file path with the matched lines
            action.pattern,
            str(search_path),
            "--exclude-dir=.*",  # exclude hidden directories to match ripgrep behavior
            "--exclude=.*",  # exclude hidden files to match ripgrep behavior
        ]

        # Add include pattern using --include if specified
        if action.include:
            cmd.extend(["--include", action.include])

        # Execute grep
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            env=sanitized_env(),
        )

        # Parse output into matches
        matches = []
        if result.stdout:
            for line in result.stdout.strip().split("\n"):
                if line:
                    # Apply include pattern filtering if --include didn't work properly
                    # This ensures consistent behavior across different grep versions
                    if action.include:
                        import fnmatch

                        # Extract filename from "filename:line:content"
                        # Split by first colon to get filename
                        parts = line.split(":", 1)
                        if len(parts) > 0:
                            filename = Path(parts[0]).name
                            if not fnmatch.fnmatch(filename, action.include):
                                continue

                    matches.append(self._to_relative_path(line))
                    if len(matches) >= 100:
                        break

        truncated = len(matches) >= 100

        output = self._format_output(
            matches=matches,
            pattern=action.pattern,
            search_path=str(search_path),
            include_pattern=action.include,
            truncated=truncated,
        )

        return GrepObservation.from_text(
            text=output,
            matches=matches,
            pattern=action.pattern,
            search_path=str(search_path),
            include_pattern=action.include,
            truncated=truncated,
        )

    def _to_relative_path(self, line: str) -> str:
        """Convert absolute path in grep output to relative path."""
        try:
            # line format: path:line:content
            parts = line.split(":", 2)
            if len(parts) >= 2:
                abs_path = Path(parts[0])
                if abs_path.is_absolute():
                    rel_path = abs_path.relative_to(self.working_dir)
                    return f"{rel_path}:{parts[1]}:{parts[2] if len(parts) > 2 else ''}"

        except (ValueError, IndexError):
            pass

        return line

    def _format_output(
        self,
        matches: list[str],
        pattern: str,
        search_path: str,
        include_pattern: str | None,
        truncated: bool,
    ) -> str:
        search_path = (
            Path(search_path).resolve().relative_to(self.working_dir).as_posix()
        )

        include_info = f" (filtered by '{include_pattern}')" if include_pattern else ""

        if not matches:
            return (
                f"No matches found for pattern '{pattern}' "
                f"in directory '{search_path}'{include_info}"
            )

        file_list = "\n".join(matches)
        output = (
            f"Found {len(matches)} match(es) for pattern '{pattern}' in "
            f"'{search_path}'{include_info}:\n"
            f"{file_list}"
        )

        if truncated:
            output += (
                "\n\n[Results truncated to first 100 matches. "
                "Consider using a more specific pattern.]"
            )

        return output


class GrepTool(ToolDefinition[GrepAction, GrepObservation]):
    @classmethod
    def create(
        cls,
        conv_state: ConversationState,
    ) -> Sequence[GrepTool]:
        working_dir = Path(conv_state.workspace.working_dir)
        if not working_dir.is_dir():
            raise ValueError(f"working_dir '{working_dir}' is not a valid directory")

        # Initialize the executor
        executor = CustomGrepExecutor(working_dir=str(working_dir))

        # Add working directory information to the tool description
        enhanced_description = (
            f"{TOOL_DESCRIPTION}\n\n"
            f"Your current working directory is: {working_dir}\n"
            f"When searching for content, searches are performed in this directory."
        )

        # Initialize the parent ToolDefinition with the executor
        return [
            cls(
                description=enhanced_description,
                action_type=GrepAction,
                observation_type=GrepObservation,
                annotations=ToolAnnotations(
                    title="grep",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=executor,
            )
        ]


register_tool(GrepTool.name, GrepTool)
