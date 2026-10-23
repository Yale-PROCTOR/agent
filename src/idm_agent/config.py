"""The configuration of one idiomaticity run."""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from idm_agent.base_agent import BaseAgent
from idm_agent.clippy_lint_map import ClippyLintMap
from idm_agent.representation import FILTER_KEY_OPT

PARTICIPANTS = ("compile", "clippy", "testinfra")

TOOL_CALL_PARSER_FLAG = "--tool-call-parser"


class EngineConfig(BaseModel):
    """What `idm_agent.main` needs to run a local inference engine."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True, extra="forbid")

    model_id: str

    # the local inference engine, started when `agent_host` is `local_openai`
    agent_host: Literal["local_openai", "remote_openai"] | None = None
    engine: Literal["vllm", "sglang"] = "vllm"
    default_vllm_args: list[str] = Field(
        default_factory=lambda: [
            "--enable-auto-tool-choice",
            "--enable-chunked-prefill",
            "--enable-prefix-caching",
            "--async-scheduling",
        ]
    )
    default_sglang_args: list[str] = Field(
        default_factory=lambda: [
            "--chunked-prefill-size",
            "1024",
            "--enable-p2p-check",
        ]
    )
    engine_args: list[str] = Field(default_factory=list)
    engine_startup_timeout_s: float | None = 1800.0

    @classmethod
    def default(cls, name: str) -> Any:
        """The default of field `name`, for the command line parsers."""
        return cls.model_fields[name].get_default(call_default_factory=True)

    @classmethod
    def from_namespace(cls, args: Namespace, **overrides: Any) -> Self:
        """Build from parsed arguments, ignoring options that are not ours."""
        values = {k: v for k, v in vars(args).items() if k in cls.model_fields}
        return cls.model_validate({**values, **overrides})

    @model_validator(mode="after")
    def _local_engine_has_tool_call_parser(self) -> Self:
        if self.agent_host == "local_openai" and (
            TOOL_CALL_PARSER_FLAG not in self.engine_args
        ):
            raise ValueError(
                f"required for local_openai: engine_args {TOOL_CALL_PARSER_FLAG} <name>"
            )
        return self


class RunConfig(EngineConfig):
    # where the run happens
    project_dir: Path
    res_dir: Path

    # the model and its endpoint
    agent_type: Literal["openai"] = "openai"
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str = "OPENAI_API_KEY"

    # how the work is done
    workers: int | None = None
    custom_tools: list[str] = Field(
        default_factory=lambda: list(BaseAgent.available_tool_names)
    )
    mcp_tools: list[str] = Field(default_factory=list)
    tool_timeout: float = 300.0
    llm_timeout: float = 300.0
    filter_key_opts: list[FILTER_KEY_OPT] = Field(
        default_factory=lambda: ["tool", "group", "lint", "filename"]
    )
    clippy_lint_to_group_json: Path = ClippyLintMap.LINT_TO_GROUP_FILE
    cargo_debug: bool = False
    disable_participants: list[str] = Field(default_factory=list)
    max_attempts: int = 5

    # scratch space; the worktrees live next to the project when unset
    workdir: Path | None = None

    # the test oracle
    test_vectors: Path | None = None
    testinfra_root: Path | None = None

    @field_validator("custom_tools")
    @classmethod
    def _known_custom_tools(cls, names: list[str]) -> list[str]:
        unknown = [n for n in names if n not in BaseAgent.available_tool_names]
        if unknown:
            raise ValueError(f"unknown custom tools: {unknown}")
        return names

    @field_validator("mcp_tools")
    @classmethod
    def _known_mcp_tools(cls, names: list[str]) -> list[str]:
        unknown = [n for n in names if n not in BaseAgent.mcp_server_configs]
        if unknown:
            raise ValueError(f"unknown mcp tools: {unknown}")
        return names

    @field_validator("disable_participants")
    @classmethod
    def _known_participants(cls, names: list[str]) -> list[str]:
        unknown = [n for n in names if n not in PARTICIPANTS]
        if unknown:
            raise ValueError(f"unknown participants: {unknown}")
        return names
