from __future__ import annotations

from typing import Any

from func_timeout import FunctionTimedOut, func_timeout
from openhands.sdk import (
    LLM,
    Agent,
    LocalConversation,
    MessageEvent,
    ToolDefinition,
)
from pydantic import ConfigDict, Field

from agent.base_agent import AgentResponse, BaseAgent
from agent.utils import getLogger

logger = getLogger(__name__)


class _CustomAgent(Agent):
    """Agent subclass that injects a pre-built list of ToolDefinitions at
    initialization time."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    extra_tools: list[ToolDefinition] = Field(default_factory=list)

    def _initialize(self, state: Any) -> None:
        super()._initialize(state)
        for tool in self.extra_tools:
            if tool.name not in self._tools:
                self._tools[tool.name] = tool
            else:
                logger.warning(
                    f"Tool '{tool.name}' already registered; skipping duplicate."
                )


class OpenAIAgent(BaseAgent):
    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str,
        name: str = "OpenAI Agent",
    ):
        super().__init__(
            model_id=model_id,
            base_url=base_url,
            api_key=api_key,
            name=name,
        )

    def query(
        self,
        prompt: str,
        tools: list[ToolDefinition] | None = None,
        timeout_sec: float | None = None,
        **params,
    ) -> AgentResponse:
        tools = tools or []

        litellm_extra_body: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": False},
        }

        llm = LLM(
            model=self.model_id,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=params.pop("temperature", 0),
            timeout=int(timeout_sec) if timeout_sec is not None else None,
            litellm_extra_body=litellm_extra_body,
        )

        agent = _CustomAgent(
            llm=llm,
            system_prompt_kwargs={"llm_security_analyzer": False},
            extra_tools=tools,
        )

        conv = LocalConversation(
            agent=agent,
            workspace=".",
            persistence_dir=None,
        )
        conv.send_message(prompt)

        exception: Exception | None = None

        try:
            if timeout_sec is not None:
                func_timeout(timeout_sec, conv.run)
            else:
                conv.run()
            stop_reason = conv.state.execution_status.value

        except FunctionTimedOut:
            logger.error(f"Timeout ({timeout_sec}s) exceeded for {self.name}")
            stop_reason = "timeout"

        except Exception as e:
            logger.error(f"Exception during {self.name} query", exc_info=e)
            exception = e
            stop_reason = f"error: {e}"

        message_events = [
            event for event in conv.state.events if isinstance(event, MessageEvent)
        ]

        if not message_events and exception is not None:
            return AgentResponse.create_partial_response(
                content=str(exception),
                agent_name=self.name,
            )

        return AgentResponse(
            events=message_events,
            stats=conv.conversation_stats,
            stop_reason=stop_reason,
            agent_name=self.name,
        )
