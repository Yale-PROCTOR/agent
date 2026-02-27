from typing import Any

from func_timeout import FunctionTimedOut, func_timeout
from strands.agent import Agent, AgentResult
from strands.models.openai import OpenAIModel

from agent.base_agent import AgentResponse, BaseAgent
from agent.conversation_manager import CustomSlidingWindowConversationManager
from agent.prompts import SYSTEM_PROMPT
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
        tools: list[Any] | None = None,
        timeout_sec: float | None = None,
        **params,
    ) -> AgentResponse:
        tools = tools or []

        model_config = {
            "base_url": self.base_url,
            "api_key": self.api_key,
        }

        params.update(
            {
                "extra_body": {
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            }
        )

        model = OpenAIModel(
            client_args=model_config,
            model_id=self.model_id,
            params=params,
        )

        conversation_manager = CustomSlidingWindowConversationManager()
        agent = Agent(
            model=model,
            system_prompt=SYSTEM_PROMPT,
            tools=tools,
            callback_handler=None,
            conversation_manager=conversation_manager,
        )

        def query_agent(prompt):
            return agent(prompt)

        def get_messages(agent):
            return conversation_manager.removed_messages + agent.messages

        try:
            agent_result = func_timeout(
                timeout=timeout_sec,
                func=query_agent,
                args=(prompt,),
            )
            assert isinstance(agent_result, AgentResult)

            return AgentResponse(
                agent_result=agent_result,
                session_messages=get_messages(agent),
                agent_name=self.name,
            )

        except (Exception, FunctionTimedOut) as e:
            logger.error(f"Exception during {self.name} query", exc_info=e)
            return AgentResponse.create_partial_response(
                content=str(e),
                partial_session_messages=get_messages(agent),
                partial_metrics=agent.event_loop_metrics,
                agent_name=self.name,
            )
