from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.representation import FILTER_KEY_OPT, CargoResult, CargoResultItemLint

TASK_MODE = Literal["mappl", "agent"]


class TranslateTask(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    source: str
    mode: TASK_MODE
    items: set[CargoResultItemLint]
    filter_keys: list[str] = Field(default_factory=list)
    group_signature: str
    generation: int = 0


def get_filter_keys(
    item: CargoResultItemLint,
    mode: TASK_MODE,
    opts: list[FILTER_KEY_OPT],
) -> list[str]:
    if mode == "mappl":
        return ["machine_applicable"]
    return CargoResult.filter_keys_from_opts(item, opts)


def build_group_signature(filter_keys: list[str]) -> str:
    normalized = [key.strip().replace("/", ".") for key in filter_keys if key.strip()]
    if not normalized:
        return "all"
    return "-".join(normalized)


def group_lints_by_filter_keys(
    items: Iterable[CargoResultItemLint],
    mode: TASK_MODE,
    filter_key_opts: list[FILTER_KEY_OPT],
) -> dict[tuple[str, ...], set[CargoResultItemLint]]:
    grouped: dict[tuple[str, ...], set[CargoResultItemLint]] = {}
    for item in items:
        if mode == "mappl" and not item.machine_applicable:
            continue
        filter_keys = get_filter_keys(item, mode, filter_key_opts)
        key = tuple(filter_keys)
        grouped.setdefault(key, set()).add(item)
    return grouped


def build_tasks_from_lints(
    *,
    source: str,
    items: Iterable[CargoResultItemLint],
    mode: TASK_MODE,
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
) -> list[TranslateTask]:
    tasks: list[TranslateTask] = []
    grouped = group_lints_by_filter_keys(items, mode, filter_key_opts)
    for filter_key_tuple, grouped_items in grouped.items():
        filter_keys = list(filter_key_tuple)
        group_signature = build_group_signature(filter_keys)
        tasks.append(
            TranslateTask(
                source=source,
                mode=mode,
                items=set(grouped_items),
                filter_keys=filter_keys,
                group_signature=group_signature,
                generation=generation,
            )
        )

    return tasks
