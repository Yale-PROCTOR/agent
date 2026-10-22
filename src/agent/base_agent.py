from __future__ import annotations

import json
from abc import abstractmethod
from os import environ
from pathlib import Path
from typing import Any

from openhands.sdk import (
    ConversationStats,
)
from openhands.sdk.event import Event

from agent.clippy import CLIPPY_TOOLS
from agent.compile import COMPILE_TOOLS
from agent.editor import EDITOR_TOOLS
from agent.git_ops import GIT_TOOLS
from agent.glob import GlobTool
from agent.grep import GrepTool
from agent.result import Usage
from agent.testinfra import TESTINFRA_TOOLS
from agent.utils import getLogger

logger = getLogger(__name__)


class AgentResponse:
    def __init__(
        self,
        events: list[Event],
        stats: ConversationStats,
        stop_reason: str = "finished",
        agent_name: str = "Agent",
    ):
        self.agent_name = agent_name
        self.stop_reason = stop_reason
        self.stats = stats

        self.trace = ""
        for event in events:
            start_sep, end_sep = self._get_separators(event.source)
            self.trace += f"\n{start_sep}\n\n{event.visualize}\n\n{end_sep}\n"

    @staticmethod
    def create_partial_response(
        content: str = "-",
        agent_name: str = "Agent",
    ) -> AgentResponse:
        placeholder_event = Event()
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

    def usage(self) -> Usage:
        return Usage.from_metrics(self.stats.get_combined_metrics().get())

    def to_string(self, with_trace: bool = True) -> str:
        metrics_str = json.dumps(self.stats.get_combined_metrics().get(), indent=2)
        trace_str = self.trace if with_trace else "... redacted ..."

        return (
            f"{self.agent_name} Response:\n\n"
            f"===Stop Reason===\n{self.stop_reason}\n\n"
            f"===Metrics===\n{metrics_str}\n\n"
            f"===Trace===\n{trace_str}\n\n"
        )


class BaseAgent:
    available_tool_names: list[str] = [
        COMPILE_TOOLS,
        CLIPPY_TOOLS,
        TESTINFRA_TOOLS,
        GIT_TOOLS,
        EDITOR_TOOLS,
        GlobTool.name,
        GrepTool.name,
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
                "str_path_to_project_dir",
            ],
            "env": dict(environ),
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
        workspace: str | Path | None = None,
        **kwargs,
    ) -> AgentResponse: ...
