from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openhands.sdk.conversation import LocalConversation

from openhands.sdk.conversation.state import ConversationState
from openhands.sdk.llm import TextContent
from openhands.sdk.tool import (
    ToolAnnotations,
    ToolDefinition,
    register_tool,
)
from openhands.tools.glob.definition import (
    TOOL_DESCRIPTION,
    GlobAction,
    GlobObservation,
)
from openhands.tools.glob.impl import GlobExecutor


class CustomGlobExecutor(GlobExecutor):
    def __call__(
        self,
        action: GlobAction,
        conversation: LocalConversation | None = None,
    ) -> GlobObservation:
        observation = super().__call__(action, conversation)

        abs_search_path = observation.search_path
        if abs_search_path:
            rel_search_path = self._to_relative_path(abs_search_path)

            # Update the text content to replace absolute path with relative path
            new_content = observation.content
            if (
                new_content
                and isinstance(new_content[0], TextContent)
                and new_content[0].text
            ):
                new_text = new_content[0].text.replace(
                    f"'{abs_search_path}'", f"'{rel_search_path}'"
                )
                new_text_content = new_content[0].model_copy(update={"text": new_text})

                new_content = [new_text_content] + list(new_content[1:])

            return observation.model_copy(
                update={
                    "search_path": rel_search_path,
                    "content": new_content,
                }
            )

        return observation

    def _to_relative_path(self, path_str: str) -> str:
        try:
            abs_path = Path(path_str)
            if abs_path.is_absolute():
                return str(abs_path.relative_to(self.working_dir))

        except (ValueError, IndexError):
            pass
        return path_str

    def _execute_with_ripgrep(
        self, pattern: str, search_path: Path
    ) -> tuple[list[str], bool]:
        files, truncated = super()._execute_with_ripgrep(pattern, search_path)
        relative_files = [self._to_relative_path(f) for f in files]
        return relative_files, truncated

    def _execute_with_glob(
        self, pattern: str, search_path: Path
    ) -> tuple[list[str], bool]:
        files, truncated = super()._execute_with_glob(pattern, search_path)
        relative_files = [self._to_relative_path(f) for f in files]
        return relative_files, truncated


class GlobTool(ToolDefinition[GlobAction, GlobObservation]):
    @classmethod
    def create(
        cls,
        conv_state: ConversationState,
    ) -> Sequence[GlobTool]:
        working_dir = Path(conv_state.workspace.working_dir)
        if not working_dir.is_dir():
            raise ValueError(f"working_dir '{working_dir}' is not a valid directory")

        executor = CustomGlobExecutor(working_dir=working_dir.as_posix())

        enhanced_description = (
            f"{TOOL_DESCRIPTION}\n\n"
            f"Your current working directory is: {working_dir}\n"
            f"When searching for files, patterns are relative to this directory."
        )

        return [
            cls(
                description=enhanced_description,
                action_type=GlobAction,
                observation_type=GlobObservation,
                annotations=ToolAnnotations(
                    title="glob",
                    readOnlyHint=True,
                    destructiveHint=False,
                    idempotentHint=True,
                    openWorldHint=False,
                ),
                executor=executor,
            )
        ]


register_tool(GlobTool.name, GlobTool)
