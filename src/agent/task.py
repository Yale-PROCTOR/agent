from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any, ClassVar, Literal, cast

from prwlock import RWLock
from pydantic import BaseModel, ConfigDict, Field

from agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    ToolResult,
)

TASK_MODE = Literal["mappl", "agent"]


class Task(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    source: str
    mode: TASK_MODE
    items: set[CargoResultItemLint]
    filter_keys: list[str] = Field(default_factory=list)
    group_signature: str
    generation: int = 0


@dataclass
class PerTaskMetrics:
    dispatched: int = 0
    success: int = 0
    retryable_failure: int = 0
    stale_dropped: int = 0
    inflight_collision: int = 0


class TaskTracker:
    def __init__(self, max_attempts: int):
        self.max_attempts = max_attempts
        self.processed_items: dict[CargoResultItemLint, dict] = {}
        self.processed_lock = Lock()
        self.in_flight_groups: set[str] = set()
        self.in_flight_lock = Lock()
        self.generation = 0
        self.generation_lock = Lock()
        self.auto_attempted_generations: set[int] = set()
        self.metrics = PerTaskMetrics()
        self.metrics_lock = Lock()

        self.current_results: dict[str, ToolResult] = {}
        self.current_results_lock = RWLock()

    def get_generation(self) -> int:
        with self.generation_lock:
            return self.generation

    def increment_generation(self) -> int:
        with self.generation_lock:
            self.generation += 1
            return self.generation

    def is_generation_auto_attempted(self, generation: int) -> bool:
        with self.generation_lock:
            return generation in self.auto_attempted_generations

    def mark_generation_auto_attempted(self, generation: int):
        with self.generation_lock:
            self.auto_attempted_generations.add(generation)

    def results_read_lock(self):
        lock = cast(Any, self.current_results_lock)
        reader = getattr(lock, "reader_lock", None) or lock.read_lock
        return reader()

    def results_write_lock(self):
        lock = cast(Any, self.current_results_lock)
        writer = getattr(lock, "writer_lock", None) or lock.write_lock
        return writer()

    def get_current_results_snapshot(self) -> dict[str, ToolResult]:
        with self.results_read_lock():
            return dict(self.current_results)

    def set_current_results(self, results: dict[str, ToolResult]):
        with self.results_write_lock():
            self.current_results = results

    def is_task_eligible(self, task: Task) -> bool:
        with self.processed_lock:
            for item in task.items:
                info = self.processed_items.get(item, {})
                if info.get("solved", False):
                    return False
                if info.get("attempts", 0) >= self.max_attempts:
                    return False
        return True

    def increment_attempts(self, task: Task):
        with self.processed_lock:
            for item in task.items:
                info = self.processed_items.setdefault(
                    item,
                    {"attempts": 0, "solved": False},
                )
                info["attempts"] += 1

    def mark_solved(
        self, items: set[CargoResultItemLint], unsolved_items: set[CargoResultItemLint]
    ):
        with self.processed_lock:
            for item in items:
                info = self.processed_items.setdefault(
                    item,
                    {"attempts": 0, "solved": False},
                )
                info["solved"] = item not in unsolved_items

    def try_acquire_in_flight(self, group_signature: str) -> bool:
        with self.in_flight_lock:
            if group_signature in self.in_flight_groups:
                return False
            self.in_flight_groups.add(group_signature)
            return True

    def release_in_flight(self, group_signature: str):
        with self.in_flight_lock:
            self.in_flight_groups.discard(group_signature)

    def increment_metric(self, metric_name: str):
        with self.metrics_lock:
            val = getattr(self.metrics, metric_name)
            setattr(self.metrics, metric_name, val + 1)

    def get_metrics_dict(self) -> dict[str, int]:
        with self.metrics_lock:
            return asdict(self.metrics)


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


def build_proc_id(filter_keys: list[str], generation: int) -> str:
    sig = build_group_signature(filter_keys)
    return f"{sig}-g{generation}"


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
) -> list[Task]:
    tasks: list[Task] = []
    grouped = group_lints_by_filter_keys(items, mode, filter_key_opts)
    for filter_key_tuple, grouped_items in grouped.items():
        filter_keys = list(filter_key_tuple)
        group_signature = build_group_signature(filter_keys)
        tasks.append(
            Task(
                source=source,
                mode=mode,
                items=set(grouped_items),
                filter_keys=filter_keys,
                group_signature=group_signature,
                generation=generation,
            )
        )

    return tasks
