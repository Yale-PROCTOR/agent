from __future__ import annotations

from abc import abstractmethod
from os import environ
from typing import Any

from mcp import StdioServerParameters, stdio_client
from strands.agent import AgentResult
from strands.telemetry import EventLoopMetrics, metrics_to_string
from strands.tools.mcp import MCPClient
from strands.types.content import ContentBlock, Message

from agent.prompts import custom_tool_prompts
from agent.utils import getLogger

logger = getLogger(__name__)


class AgentResponse:
    def __init__(
        self,
        agent_result: AgentResult,
        session_messages: list[Message],
        agent_name: str = "Agent",
    ):
        self.agent_name = agent_name

        self.stop_reason = str(agent_result.stop_reason)
        self.metrics = agent_result.metrics
        self.tool_use_ids_names = {}

        self.trace = ""
        self.user_trace = ""
        self.assistant_trace = ""

        for message in session_messages:
            role = message.get("role", "No role")

            start_sep, end_sep = self._get_separators(role)
            formatted_msg = self._format_message(message)

            formatted_msg_with_seps = f"{start_sep}\n\n{formatted_msg}\n\n{end_sep}"

            self.trace += f"{formatted_msg_with_seps}\n\n"
            if role == "user":
                self.user_trace += f"{formatted_msg}\n\n"
            elif role == "assistant":
                self.assistant_trace += f"{formatted_msg}\n\n"
            else:
                logger.warning(f"Found message with different role: {message}")

    @staticmethod
    def create_partial_response(
        content: str = "-",
        partial_session_messages: list[Message] | None = None,
        partial_metrics: EventLoopMetrics | None = None,
        agent_name: str = "Agent",
    ) -> AgentResponse:
        message = Message(
            content=[ContentBlock(text=f"No response received: {content}")],
            role="user",
        )
        session_messages = partial_session_messages or [message]
        metrics = partial_metrics or EventLoopMetrics()

        return AgentResponse(
            agent_result=AgentResult(
                stop_reason="end_turn",
                message=session_messages[-1],
                metrics=metrics,
                state=None,
            ),
            session_messages=session_messages,
            agent_name=agent_name,
        )

    def _get_separators(
        self,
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
            return "\n\n".join(
                [
                    self._format_message_content_dct(dict(content_block))
                    for content_block in message["content"]
                ]
            )

        except Exception as e:
            msg = f"Error formatting message:\n {message}\n {e}"
            logger.error(msg)
            return msg

    def _format_message_content_dct(
        self,
        content_block: dict,
        indent=4,
        unicode_escape=False,
    ) -> str:
        if "text" in content_block:
            text = content_block["text"]
            if unicode_escape:
                text = text.encode().decode("unicode-escape")
            return text

        if "toolUse" in content_block:
            prefix = indent * " "
            name = content_block["toolUse"]["name"]
            input_dct = content_block["toolUse"]["input"]

            toolUseId = content_block["toolUse"]["toolUseId"]
            self.tool_use_ids_names[toolUseId] = name

            msg = f"Tool Use `{name}` with args:"
            for arg, val in input_dct.items():
                msg += f"\n{prefix}{arg}: {val}"

            return msg

        if "toolResult" in content_block:
            prefix = indent * " "
            toolUseId = content_block["toolResult"]["toolUseId"]
            name = self.tool_use_ids_names.get(toolUseId, "???")
            status = content_block["toolResult"]["status"]
            content_dcts = content_block["toolResult"]["content"]
            unicode_escape = name in [
                "refresh_compile_lints",
                "view_compile_lints",
                "refresh_clippy_lints",
                "view_clippy_lints",
                "run_tests",
            ]

            msg = f"Tool Result `{name}`:"
            msg += f"\n{prefix}status: {status}"
            msg += f"\n{prefix}content:"
            for inner_dct in content_dcts:
                inner_content = self._format_message_content_dct(
                    content_block=inner_dct,
                    indent=2 * indent,
                    unicode_escape=unicode_escape,
                )

                msg += f"\n{prefix}{prefix}{inner_content}"

            return msg

        if "reasoningContent" in content_block:
            start_sep, end_sep = self._get_separators(
                title="thinking",
                sep="-",
            )
            reasoning_content = content_block["reasoningContent"]
            reasoning_text = reasoning_content["reasoningText"]
            text = reasoning_text["text"]

            return f"{start_sep}\n\n{text}\n\n{end_sep}"

        start_sep, end_sep = self._get_separators(
            title="unformatted",
            sep="-",
        )
        return f"{start_sep}\n\n{content_block}\n\n{end_sep}"

    def to_string(self, with_trace: bool = True):
        metrics_str = metrics_to_string(self.metrics)
        trace_str = self.trace if with_trace else "... redacted ..."

        return (
            f"{self.agent_name} Response:\n\n"
            f"===Stop Reason===\n{self.stop_reason}\n\n"
            f"===Metrics===\n{metrics_str}\n\n"
            f"===Trace===\n{trace_str}\n\n"
        )


class BaseAgent:
    mcp_clients = {
        "sequential_thinking": lambda _: MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command="npx",
                    args=[
                        "-y",
                        "@modelcontextprotocol/server-sequential-thinking",
                    ],
                )
            )
        ),
        "rust_analyzer_mcp": lambda workspace_path: MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command="uv",
                    args=[
                        "run",
                        "python",
                        "-m",
                        "agent.rust_analyzer_mcp",
                        str(workspace_path),
                    ],
                    env=dict(environ),
                )
            )
        ),
    }

    available_tool_names = list(custom_tool_prompts.keys()) + ["stop"]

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
        tools: list[Any] | None = None,
        timeout_sec: float | None = None,
        **kwargs,
    ) -> AgentResponse:
        return AgentResponse.create_partial_response()
