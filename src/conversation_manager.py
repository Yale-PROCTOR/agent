from strands.types.exceptions import ContextWindowOverflowException
from strands.agent import SlidingWindowConversationManager
from typing import Any, Optional, override
from strands.agent import Agent
from utils import getLogger

logger = getLogger(__name__)


class CustomSlidingWindowConversationManager(SlidingWindowConversationManager):
    def __init__(
        self, window_size: int = 20, should_truncate_results: bool = True
    ):
        super().__init__(window_size, should_truncate_results)
        self.removed_messages = []

    @override
    def reduce_context(
        self, agent: "Agent", e: Optional[Exception] = None, **kwargs: Any
    ) -> None:
        messages = agent.messages

        trim_index = 2
        if len(messages) > self.window_size:
            trim_index = len(messages) - self.window_size

        logger.info(f"reduce context: "
                    f"initial trim_index: {trim_index} | "
                    f"initial msgs: {len(messages)}")

        # Find the next valid trim_index
        while trim_index < len(messages):
            if (
                # Oldest message cannot be a toolResult,
                # because it needs a toolUse preceding it
                any(
                    "toolResult" in content
                    for content in messages[trim_index]["content"]
                )
                or (
                    # Oldest message can be a toolUse
                    # only if a toolResult immediately follows it.
                    any(
                        "toolUse" in content
                        for content in messages[trim_index]["content"]
                    )
                    and trim_index + 1 < len(messages)
                    and not any(
                        "toolResult" in content
                        for content in messages[trim_index + 1]["content"]
                    )
                )
            ):
                trim_index += 1
            else:
                break
        else:
            # If we didn't find a valid trim_index, then we throw
            raise ContextWindowOverflowException(
                "Unable to trim conversation context!"
            ) from e

        self.removed_message_count += trim_index

        # Overwrite message history
        self.removed_messages += messages[:trim_index]
        messages[:] = messages[trim_index:]

        logger.info(f"reduce context: "
                    f"final trim_index: {trim_index} | "
                    f"final msgs: {len(messages)}")
