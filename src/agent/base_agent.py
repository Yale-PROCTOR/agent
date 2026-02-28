from __future__ import annotations

import json
from abc import abstractmethod
from os import environ
from typing import Any

from openhands.sdk import (
    ConversationStats,
    MessageEvent,
)
from openhands.sdk.llm.message import Message
from openhands.tools.file_editor import FileEditorTool

from agent.clippy import ClippyToolSet
from agent.compile import CompileToolSet
from agent.git_ops import GitToolSet
from agent.tests import TestsToolSet
from agent.utils import getLogger

logger = getLogger(__name__)


def _metrics_to_string(stats: ConversationStats) -> str:
    m = stats.get_combined_metrics()
    usage = m.accumulated_token_usage
    if usage is None:
        token_parts = ["prompt_tokens: 0", "completion_tokens: 0"]
    else:
        token_parts = [
            f"prompt_tokens: {usage.prompt_tokens}",
            f"completion_tokens: {usage.completion_tokens}",
            f"cache_read_tokens: {usage.cache_read_tokens}",
            f"cache_write_tokens: {usage.cache_write_tokens}",
        ]
    parts = [f"cost: ${m.accumulated_cost:.6f}", *token_parts]
    return ", ".join(parts)


class AgentResponse:
    def __init__(
        self,
        events: list[MessageEvent],
        stats: ConversationStats,
        stop_reason: str = "finished",
        agent_name: str = "Agent",
    ):
        self.agent_name = agent_name
        self.stop_reason = stop_reason
        self.stats = stats
        self.tool_use_ids_names: dict[str, str] = {}

        self.trace = ""
        self.user_trace = ""
        self.assistant_trace = ""

        for event in events:
            msg = event.llm_message
            role = msg.role

            start_sep, end_sep = self._get_separators(role)
            formatted_msg = self._format_message(msg)
            formatted_msg_with_seps = f"{start_sep}\n\n{formatted_msg}\n\n{end_sep}"

            self.trace += f"{formatted_msg_with_seps}\n\n"
            if role == "user":
                self.user_trace += f"{formatted_msg}\n\n"
            elif role == "assistant":
                self.assistant_trace += f"{formatted_msg}\n\n"
            else:
                logger.debug(f"MessageEvent with role '{role}': {event}")

    @staticmethod
    def create_partial_response(
        content: str = "-",
        agent_name: str = "Agent",
    ) -> AgentResponse:
        placeholder_event = MessageEvent(
            source="user",
            llm_message=Message(
                role="user",
                content=[],
            ),
        )
        stats = ConversationStats()
        return AgentResponse(
            events=[placeholder_event],
            stats=stats,
            stop_reason=f"partial: {content}",
            agent_name=agent_name,
        )

    @staticmethod
    def _get_separators(
        title: str,
        sep: str = "=",
        max_sep_len: int = 100,
    ) -> tuple[str, str]:
        start_pre = f"{10 * sep} {title}: start "
        start_post = (max_sep_len - len(start_pre)) * sep
        start_sep = start_pre + start_post

        end_pre = f"{10 * sep} {title}: end "
        end_post = (max_sep_len - len(end_pre)) * sep
        end_sep = end_pre + end_post

        return start_sep, end_sep

    def _format_message(self, message: Message) -> str:
        try:
            parts: list[str] = []

            # Text / image content blocks
            for block in message.content:
                text = getattr(block, "text", None)
                if text is not None:
                    parts.append(text)
                else:
                    parts.append(repr(block))

            # Tool calls emitted by the assistant
            if message.tool_calls:
                for tc in message.tool_calls:
                    self.tool_use_ids_names[tc.id] = tc.name
                    try:
                        args_dct = json.loads(tc.arguments)
                    except json.JSONDecodeError:
                        args_dct = {"raw": tc.arguments}
                    prefix = "    "
                    msg = f"Tool Use `{tc.name}` with args:"
                    for arg, val in args_dct.items():
                        msg += f"\n{prefix}{arg}: {val}"
                    parts.append(msg)

            # Tool result message (role == "tool")
            if message.role == "tool":
                tool_call_id = message.tool_call_id or ""
                name = self.tool_use_ids_names.get(tool_call_id, message.name or "???")
                prefix = "    "
                unicode_escape = name in {
                    "refresh_compile_lints",
                    "view_compile_lints",
                    "refresh_clippy_lints",
                    "view_clippy_lints",
                    "run_tests",
                }
                result_text = "\n".join(
                    getattr(b, "text", repr(b)) for b in message.content
                )
                if unicode_escape:
                    result_text = result_text.encode().decode("unicode-escape")
                msg = (
                    f"Tool Result `{name}`:\n"
                    f"{prefix}content:\n"
                    f"{prefix}{prefix}{result_text}"
                )
                parts.append(msg)

            return "\n\n".join(parts) if parts else "(empty)"

        except Exception as e:
            msg = f"Error formatting message:\n {message}\n {e}"
            logger.error(msg)
            return msg

    def to_string(self, with_trace: bool = True) -> str:
        metrics_str = _metrics_to_string(self.stats)
        trace_str = self.trace if with_trace else "... redacted ..."

        return (
            f"{self.agent_name} Response:\n\n"
            f"===Stop Reason===\n{self.stop_reason}\n\n"
            f"===Metrics===\n{metrics_str}\n\n"
            f"===Trace===\n{trace_str}\n\n"
        )


class BaseAgent:
    available_tool_names: list[str] = [
        ClippyToolSet.name,
        CompileToolSet.name,
        TestsToolSet.name,
        GitToolSet.name,
        FileEditorTool.name,
    ]

    mcp_server_configs: dict[str, Any] = {
        "sequential_thinking": {
            "command": "npx",
            "args": ["-y", "@modelcontextprotocol/server-sequential-thinking"],
        },
        "rust_analyzer_mcp": {
            "command": "uv",
            "args": [
                "run",
                "python",
                "-m",
                "agent.rust_analyzer_mcp",
                "${WORKSPACE_PATH}",
            ],
            "env": {**environ, "WORKSPACE_PATH": "/NONE/"},
        },
    }

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str,
        name: str,
    ):
        self.model_id = model_id
        self.base_url = base_url
        self.api_key = api_key
        self.name = name

        logger.info(f"Initializing {self.name}: {self.model_id} @ {self.base_url}")

    @abstractmethod
    def query(
        self,
        prompt: str,
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        **kwargs,
    ) -> AgentResponse: ...
