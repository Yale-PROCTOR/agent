from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field

from idm_agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    ToolResult,
)
from idm_agent.result import Usage

if TYPE_CHECKING:
    from idm_agent.participants import StageParticipant

TASK_MODE = Literal["mappl", "agent"]


class LockLike(Protocol):
    def __enter__(self) -> Any: ...
    def __exit__(self, exc_type, exc_val, exc_tb) -> Any: ...


class Task(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    mode: TASK_MODE
    items: set[CargoResultItemLint] = Field(default_factory=set, repr=False)
    filter_keys: list[str] = Field(default_factory=list, repr=False)
    group_signature: str
    generation: int = 0


@dataclass
class TaskMetrics:
    dispatched: int = 0
    success: int = 0
    semantic_failure: int = 0
    integration_failure: int = 0
    stale_dropped: int = 0
    inflight_collision: int = 0
    conflict_resolved: int = 0
    conflict_failed: int = 0
    mappl_attempts: int = 0
    mappl_transformations: int = 0
    total_task_duration_sec: float = 0.0
    total_merge_wait_sec: float = 0.0


@dataclass
class LintMetrics:
    total: int = 0
    solved: int = 0
    solved_by_mappl: int = 0
    solved_by_agent: int = 0
    failed: int = 0
    retried: int = 0
    total_attempts: int = 0
    max_attempts_reached: int = 0

    @classmethod
    def from_processed(cls, processed_items: dict, max_attempts: int) -> LintMetrics:
        total = len(processed_items)
        solved = 0
        failed = 0
        retried = 0
        total_attempts = 0
        max_attempts_reached = 0
        solved_by_mappl = 0
        solved_by_agent = 0

        for info_dct in processed_items.values():
            attempts = info_dct.get("attempts", 0)
            is_solved = info_dct.get("solved", False)
            solve_mode = info_dct.get("solve_mode", "")

            is_solved_by_mappl = is_solved and solve_mode == "mappl"
            is_solved_by_agent = is_solved and solve_mode == "agent"
            is_retried = attempts >= 2
            has_max_attempts = attempts >= max_attempts

            solved += int(is_solved)
            failed += int(not is_solved)
            retried += int(is_retried)
            solved_by_mappl += int(is_solved_by_mappl)
            solved_by_agent += int(is_solved_by_agent)

            total_attempts += attempts
            max_attempts_reached += int(has_max_attempts)

        return cls(
            total=total,
            solved=solved,
            failed=failed,
            retried=retried,
            total_attempts=total_attempts,
            max_attempts_reached=max_attempts_reached,
            solved_by_mappl=solved_by_mappl,
            solved_by_agent=solved_by_agent,
        )


class TaskTracker:
    def __init__(
        self,
        max_attempts: int,
        manager: Any,
    ):
        self.max_attempts = max_attempts
        self.processed_items = manager.dict()
        self.processed_lock = manager.Lock()
        self.in_flight_groups = manager.dict()
        self.in_flight_lock = manager.Lock()
        self.generation_val = manager.Value("i", 0)
        self.generation_lock = manager.Lock()
        self.metrics_dict = manager.dict(asdict(TaskMetrics()))
        self.metrics_lock = manager.Lock()
        self.usage_dict = manager.dict(Usage().model_dump())
        self.usage_lock = manager.Lock()
        self.current_results = manager.dict()
        self.current_results_lock = manager.Lock()
        self.deferred_items = manager.dict()

    def get_generation(self) -> int:
        with self.generation_lock:
            return self.generation_val.value

    def increment_generation(self) -> int:
        with self.generation_lock:
            self.generation_val.value += 1
            return self.generation_val.value

    def results_read_lock(self) -> LockLike:
        return cast(LockLike, self.current_results_lock)

    def results_write_lock(self) -> LockLike:
        return cast(LockLike, self.current_results_lock)

    def get_current_results_snapshot(self) -> dict[str, ToolResult]:
        with self.results_read_lock():
            return dict(self.current_results)

    def set_current_results(self, results: dict[str, ToolResult]):
        with self.results_write_lock():
            self.current_results.clear()
            self.current_results.update(results)

    def filter_eligible_items(
        self,
        items: Iterable[CargoResultItemLint],
    ) -> set[CargoResultItemLint]:
        eligible = set()
        with self.processed_lock:
            for item in items:
                info = self.processed_items.get(item, {})
                if (
                    not info.get("solved", False)
                    and info.get("attempts", 0) < self.max_attempts
                ):
                    eligible.add(item)
        return eligible

    def increment_attempts(self, task: Task):
        with self.processed_lock:
            for item in task.items:
                info = self.processed_items.get(item, {"attempts": 0, "solved": False})
                info = info.copy()
                info["attempts"] += 1
                self.processed_items[item] = info

    def register_items(self, items: Iterable[CargoResultItemLint]):
        with self.processed_lock:
            for item in items:
                if item not in self.processed_items:
                    self.processed_items[item] = {"attempts": 0, "solved": False}

    def mark_solved(
        self,
        unsolved_items: set[CargoResultItemLint],
        solve_mode: TASK_MODE | None = None,
    ):
        with self.processed_lock:
            for item, info in self.processed_items.items():
                should_be_solved = item not in unsolved_items
                if info.get("solved", False) != should_be_solved:
                    info = info.copy()
                    info["solved"] = should_be_solved
                    if should_be_solved:
                        info["solve_mode"] = solve_mode
                    self.processed_items[item] = info

    def try_acquire_in_flight(
        self,
        group_signature: str,
        generation: int,
    ) -> Literal["acquired", "collision_same_gen", "collision_new_gen"]:
        with self.in_flight_lock:
            if group_signature in cast(Any, self.in_flight_groups):
                held_gen = cast(Any, self.in_flight_groups)[group_signature]
                if generation > held_gen:
                    return "collision_new_gen"
                return "collision_same_gen"

            cast(Any, self.in_flight_groups)[group_signature] = generation
            return "acquired"

    def release_in_flight(self, group_signature: str) -> set[CargoResultItemLint]:
        with self.in_flight_lock:
            self.in_flight_groups.pop(group_signature, None)
            return self.deferred_items.pop(group_signature, set())

    def buffer_deferred_items(
        self, group_signature: str, items: set[CargoResultItemLint]
    ):
        with self.in_flight_lock:
            current = self.deferred_items.get(group_signature, set())
            self.deferred_items[group_signature] = current | items

    def increment_metric(self, metric_name: str):
        with self.metrics_lock:
            self.metrics_dict[metric_name] += 1

    def add_metric_value(self, metric_name: str, value: float | int):
        with self.metrics_lock:
            self.metrics_dict[metric_name] += value

    def add_usage(self, usage: Usage):
        if not isinstance(usage, Usage):
            raise TypeError(f"expected Usage, got {type(usage).__name__}")

        with self.usage_lock:
            for name, value in usage.model_dump().items():
                self.usage_dict[name] += value

    def get_usage(self) -> Usage:
        with self.usage_lock:
            return Usage(**dict(self.usage_dict))

    def get_metrics_dict(self) -> dict[str, int | float]:
        with self.metrics_lock:
            metrics = dict(self.metrics_dict)
            dispatched = metrics.get("dispatched", 0)
            total_duration = metrics.get("total_task_duration_sec", 0.0)
            if isinstance(dispatched, (int, float)) and dispatched > 0:
                metrics["avg_task_duration_sec"] = total_duration / dispatched
            return metrics

    def get_lint_metrics_dict(self) -> dict[str, Any]:
        with self.processed_lock:
            processed_copy = dict(self.processed_items)

        metrics = LintMetrics.from_processed(processed_copy, self.max_attempts)
        return asdict(metrics)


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
                mode=mode,
                items=set(grouped_items),
                filter_keys=filter_keys,
                group_signature=group_signature,
                generation=generation,
            )
        )

    return tasks


def transform_mappl_to_agent_tasks(
    mappl_task: Task,
    filter_key_opts: list[FILTER_KEY_OPT],
) -> list[Task]:
    return build_tasks_from_lints(
        items=mappl_task.items,
        mode="agent",
        generation=mappl_task.generation,
        filter_key_opts=filter_key_opts,
    )


def build_generation_tasks(
    stage_participants: dict[str, StageParticipant],
    current_results: dict[str, ToolResult],
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
) -> list[Task]:
    schedulable_participants = [
        (name, p) for name, p in stage_participants.items() if p.schedulable
    ]

    # Check for missing sources
    for name, _ in schedulable_participants:
        if name not in current_results:
            return []  # Cannot enqueue yet

    deduped_lints: set[CargoResultItemLint] = set()
    mappl_enabled_sources: list[str] = []
    for name, participant in schedulable_participants:
        if "mappl" in participant.enqueue_modes:
            mappl_enabled_sources.append(name)
        result = current_results.get(name)
        if isinstance(result, CargoResult):
            deduped_lints.update(result.res_data_lint)

    tasks: list[Task] = []

    should_build_mappl = bool(mappl_enabled_sources)
    if should_build_mappl:
        mappl_lints = {item for item in deduped_lints if item.machine_applicable}
        agent_lints = {item for item in deduped_lints if not item.machine_applicable}

        tasks.extend(
            build_tasks_from_lints(
                items=mappl_lints,
                mode="mappl",
                generation=generation,
                filter_key_opts=filter_key_opts,
            )
        )
    else:
        agent_lints = deduped_lints

    if schedulable_participants:
        tasks.extend(
            build_tasks_from_lints(
                items=agent_lints,
                mode="agent",
                generation=generation,
                filter_key_opts=filter_key_opts,
            )
        )

    return tasks
