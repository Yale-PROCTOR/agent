from __future__ import annotations

from queue import Empty, Queue

from agent.representation import CargoResultItemLint
from agent.task_pool import TaskKey, TranslateTask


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
