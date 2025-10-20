from conversation_manager import CustomSlidingWindowConversationManager
from strands.models.openai import OpenAIModel
from agent import BaseAgent, AgentResponse
from func_timeout import func_timeout
from strands.agent import Agent
from utils import getLogger

logger = getLogger(__name__)


class OpenAIAgent(BaseAgent):
    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str,
    ):
        self.name = "OpenAI Agent"

        self.model_id = model_id
        self.base_url = base_url
        self.api_key = api_key

        logger.info(
            f"Initializing {self.name}: {self.model_id} @ {self.base_url}"
        )

    def query(
        self,
        prompt: str,
        tools: list = None,
        timeout_sec: float = 1800.0,
        **params,
    ) -> AgentResponse:
        tools = tools or []

        model_config = {
            "base_url": self.base_url,
            "api_key": self.api_key,
        }

        model = OpenAIModel(
            client_args=model_config,
            model_id=self.model_id,
            params=params,
        )

        conversation_manager = CustomSlidingWindowConversationManager()
        agent = Agent(
            model=model,
            system_prompt=self._system_prompt,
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
                args=(prompt,)
            )

            return AgentResponse(
                agent_result=agent_result,
                session_messages=get_messages(agent),
                agent_name=self.name,
            )

        except Exception as e:
            logger.error(f"Exception during {self.name} query: {e}")
            return AgentResponse.create_partial_response(
                content=str(e),
                partial_session_messages=get_messages(agent),
                partial_metrics=agent.event_loop_metrics,
                agent_name=self.name,
            )
