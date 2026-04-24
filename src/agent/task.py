from __future__ import annotations

from queue import Empty, Queue
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from agent.representation import FILTER_KEY_OPT, CargoResult, CargoResultItemLint

TASK_MODE = Literal["auto_mappl", "agent"]
TaskKey = tuple[TASK_MODE, str, int]


class TranslateTask(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    source: str
    mode: TASK_MODE
    item: CargoResultItemLint
    filter_keys: list[str] = Field(default_factory=list)
    group_signature: str
    attempt: int = 1
    generation: int = 0

    @property
    def key(self) -> TaskKey:
        return (self.mode, self.group_signature, self.generation)


class TaskScheduler:
    def __init__(self):
        self.task_queue: Queue[TranslateTask] = Queue()
        self.queued_groups: set[TaskKey] = set()
        self.in_flight_groups: set[TaskKey] = set()
        self.group_pending_items: dict[TaskKey, set[CargoResultItemLint]] = {}
        self.group_attempts: dict[TaskKey, int] = {}
        self.auto_attempted_generations: set[int] = set()
        self.metrics: dict[str, int] = {
            "enqueued": 0,
            "dispatched": 0,
            "success": 0,
            "retryable_failure": 0,
            "terminal_failure": 0,
            "stale_dropped": 0,
            "inflight_collisions": 0,
            "auto_mappl_runs": 0,
            "invariant_violations": 0,
        }

    def inc_metric(self, key: str, amount: int = 1):
        self.metrics[key] = self.metrics.get(key, 0) + amount

    def acquire_group(self, key: TaskKey) -> bool:
        if key in self.in_flight_groups:
            return False
        self.in_flight_groups.add(key)
        return True

    def release_group(self, key: TaskKey):
        self.in_flight_groups.discard(key)

    def enqueue_task(self, task: TranslateTask):
        key = task.key
        if key in self.queued_groups or key in self.in_flight_groups:
            self.group_pending_items.setdefault(key, set()).add(task.item)
            return

        self.task_queue.put(task)
        self.queued_groups.add(key)
        self.group_pending_items.setdefault(key, set()).add(task.item)
        self.inc_metric("enqueued")

    def next_task(self, generation: int) -> TranslateTask | None:
        try:
            while True:
                task = self.task_queue.get_nowait()
                key = task.key
                self.queued_groups.discard(key)
                if task.generation < generation:
                    self.group_pending_items.pop(key, None)
                    self.group_attempts.pop(key, None)
                    self.inc_metric("stale_dropped")
                    continue
                return task
        except Empty:
            return None

    def mark_collision(self, key: TaskKey, item: CargoResultItemLint):
        self.group_pending_items.setdefault(key, set()).add(item)
        self.inc_metric("inflight_collisions")

    def bump_attempt(self, key: TaskKey) -> int:
        val = self.group_attempts.get(key, 0) + 1
        self.group_attempts[key] = val
        return val

    def clear_key_state(self, key: TaskKey):
        self.group_pending_items.pop(key, None)
        self.group_attempts.pop(key, None)

    def is_auto_attempted(self, generation: int) -> bool:
        return generation in self.auto_attempted_generations

    def mark_auto_attempted(self, generation: int):
        self.auto_attempted_generations.add(generation)

    def invariant_violations(self) -> list[str]:
        violations: list[str] = []
        overlap = self.queued_groups.intersection(self.in_flight_groups)
        if overlap:
            violations.append(
                "keys present in both queued_groups and in_flight_groups: "
                f"{sorted(overlap)}"
            )
        return violations


def get_filter_keys(
    item: CargoResultItemLint,
    mode: TASK_MODE,
    opts: list[FILTER_KEY_OPT],
) -> list[str]:
    if mode == "auto_mappl":
        return ["machine_applicable"]
    return CargoResult.filter_keys_from_opts(item, opts)


def build_group_signature(filter_keys: list[str]) -> str:
    normalized = [key.strip().replace("/", ".") for key in filter_keys if key.strip()]
    if not normalized:
        return "all"
    return "-".join(normalized)


def build_proc_id(group_signature: str, attempt: int) -> str:
    return f"{group_signature}-a{attempt}"


def build_task_for_item(
    *,
    source: str,
    item: CargoResultItemLint,
    mode: TASK_MODE,
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
    group_attempts: dict[TaskKey, int],
) -> TranslateTask:
    filter_keys = get_filter_keys(item, mode, filter_key_opts)
    group_signature = build_group_signature(filter_keys)
    key: TaskKey = (mode, group_signature, generation)
    attempt = group_attempts.get(key, 0) + 1

    return TranslateTask(
        source=source,
        mode=mode,
        item=item,
        filter_keys=filter_keys,
        group_signature=group_signature,
        attempt=attempt,
        generation=generation,
    )


def build_tasks_from_result(
    *,
    source: str,
    source_result: CargoResult,
    mode: TASK_MODE,
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
    group_attempts: dict[TaskKey, int],
) -> list[TranslateTask]:
    tasks: list[TranslateTask] = []
    for item in source_result.res_data_lint:
        if mode == "auto_mappl" and not item.machine_applicable:
            continue

        tasks.append(
            build_task_for_item(
                source=source,
                item=item,
                mode=mode,
                generation=generation,
                filter_key_opts=filter_key_opts,
                group_attempts=group_attempts,
            )
        )

    return tasks
