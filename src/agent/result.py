"""What a run reports: the LLM usage and the outcome of `Translate.run`."""

from __future__ import annotations

from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field


class Usage(BaseModel):
    """LLM usage, in the units of the proctor stage contract.

    `input_tokens` includes the cached ones, as in `UsageSummary`.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    calls: int = 0
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cost_usd: float = 0.0
    # how many calls reported a cost; without any, a cost of 0 means unknown
    cost_entries: int = 0

    @classmethod
    def from_metrics(cls, combined: dict[str, Any]) -> Self:
        """Map the combined OpenHands `Metrics` dump of a conversation."""
        tokens = combined.get("accumulated_token_usage") or {}
        return cls(
            calls=len(combined.get("token_usages") or []),
            input_tokens=tokens.get("prompt_tokens") or 0,
            cached_input_tokens=tokens.get("cache_read_tokens") or 0,
            output_tokens=tokens.get("completion_tokens") or 0,
            reasoning_tokens=tokens.get("reasoning_tokens") or 0,
            cost_usd=combined.get("accumulated_cost") or 0.0,
            cost_entries=len(combined.get("costs") or []),
        )

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            **{
                name: getattr(self, name) + getattr(other, name)
                for name in Usage.model_fields
            }
        )


class RunResult(BaseModel):
    """The outcome of one `Translate.run`."""

    model_config: ClassVar[ConfigDict] = ConfigDict(frozen=True)

    # the initial state needed no work
    early_exit: bool = False
    # the run could not start, e.g. the project is not a cargo project
    error: str | None = None
    initial_lints: int = 0
    final_lints: int = 0
    lints: dict[str, Any] = Field(default_factory=dict)
    tasks: dict[str, int | float] = Field(default_factory=dict)
    usage: Usage = Field(default_factory=Usage)

    @property
    def changed(self) -> bool:
        """Some fix was merged into the project."""
        return self.tasks.get("success", 0) > 0
