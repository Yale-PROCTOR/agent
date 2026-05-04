from __future__ import annotations

from pathlib import Path

from func_timeout import FunctionTimedOut, func_timeout
from openhands.sdk import (
    LLM,
    Agent,
    LocalConversation,
    Tool,
)
from openhands.sdk.security.confirmation_policy import NeverConfirm
from pydantic import SecretStr

from agent.base_agent import AgentResponse, BaseAgent
from agent.prompts import ensure_system_prompt_file
from agent.utils import getLogger

logger = getLogger(__name__)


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
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        workspace: str | Path | None = None,
        **params,
    ) -> AgentResponse:
        tool_specs = tool_specs or []
        mcp_config = mcp_config or {}

        # litellm_extra_body: dict[str, Any] = {
        #     "chat_template_kwargs": {"enable_thinking": False},
        #     "return_token_ids": False,
        # }

        llm = LLM(
            usage_id=self.name,
            model=self.model_id,
            base_url=self.base_url,
            api_key=SecretStr(self.api_key),
            temperature=params.pop("temperature", 0),
            timeout=int(timeout_sec) if timeout_sec else None,
            # litellm_extra_body=litellm_extra_body,
        )

        tools = [Tool(name=name, params=params) for name, params in tool_specs]
        system_prompt_kwargs = {"llm_security_analyzer": False}

        agent = Agent(
            llm=llm,
            system_prompt_filename=ensure_system_prompt_file().as_posix(),
            system_prompt_kwargs=system_prompt_kwargs,
            tools=tools,
            mcp_config=mcp_config,
            include_default_tools=["FinishTool"],
        )

        conv = LocalConversation(
            agent=agent,
            workspace=str(workspace) if workspace else ".",
            persistence_dir=None,
        )
        conv.set_security_analyzer(None)
        conv.set_confirmation_policy(NeverConfirm())
        conv.send_message(prompt)

        exception: Exception | None = None

        try:
            if timeout_sec is None:
                logger.info("Starting conversation without timeout")
                conv.run()
            else:
                func_timeout(timeout_sec, conv.run)
            stop_reason = conv.state.execution_status.value

        except FunctionTimedOut:
            logger.error(f"Timeout ({timeout_sec}s) exceeded for {self.name}")
            stop_reason = "timeout"

        except Exception as e:
            logger.error(f"Exception during {self.name} query", exc_info=e)
            stop_reason = f"error: {e}"

        if exception is not None:
            return AgentResponse.create_partial_response(
                content=str(exception),
                agent_name=self.name,
            )

        return AgentResponse(
            events=list(conv.state.events),
            stats=conv.conversation_stats,
            stop_reason=stop_reason,
            agent_name=self.name,
        )
