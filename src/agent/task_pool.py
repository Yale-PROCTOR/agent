from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.representation import CargoResultItemLint

TASK_MODE = Literal["auto_mappl", "agent"]
SOURCE_NAME = Literal["compile", "clippy"]
TaskKey = tuple[TASK_MODE, str, int]


class TranslateTask(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    source: SOURCE_NAME
    mode: TASK_MODE
    item: CargoResultItemLint
    filter_keys: list[str] = Field(default_factory=list)
    group_signature: str
    attempt: int = 1
    generation: int = 0

    @property
    def key(self) -> TaskKey:
        return (self.mode, self.group_signature, self.generation)
