from queue import Empty, Queue
from threading import Condition, Lock
from typing import TYPE_CHECKING

from agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    ToolResult,
)
from agent.task import (
    Task,
    build_group_signature,
    build_tasks_from_lints,
    group_lints_by_filter_keys,
)

if TYPE_CHECKING:
    from agent.participants import StageParticipant


def build_generation_tasks(
    stage_participants: dict[str, "StageParticipant"],
    current_results: dict[str, ToolResult],
    generation: int,
    is_auto_attempted: bool,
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

    if not is_auto_attempted and mappl_enabled_sources:
        tasks.extend(
            build_tasks_from_lints(
                source=mappl_enabled_sources[0],
                items=deduped_lints,
                mode="mappl",
                generation=generation,
                filter_key_opts=filter_key_opts,
            )
        )

    if schedulable_participants:
        tasks.extend(
            build_tasks_from_lints(
                source=schedulable_participants[0][0],
                items=deduped_lints,
                mode="agent",
                generation=generation,
                filter_key_opts=filter_key_opts,
            )
        )

    return tasks


class QueueManager:
    def __init__(self, workers: int, filter_key_opts: list[FILTER_KEY_OPT]):
        self.agent_queue: Queue[Task] = Queue()
        self.mappl_queue: Queue[Task] = Queue()
        self.workers = workers
        self.filter_key_opts = filter_key_opts
        self.idle_workers = 0
        self.lock = Lock()
        self.condition = Condition(self.lock)
        self.shutdown = False

    def reset_idle(self):
        with self.lock:
            self.idle_workers = 0

    def put(self, task: Task):
        if task.mode == "agent":
            self.agent_queue.put(task)
        elif task.mode == "mappl":
            self.mappl_queue.put(task)
        else:
            raise ValueError(f"Unknown task mode: {task.mode}")

        with self.lock:
            self.condition.notify_all()

    def get(self) -> Task | None:
        with self.lock:
            while not self.shutdown:
                # 1. Try agent queue
                try:
                    return self.agent_queue.get_nowait()
                    # self.idle_workers -= 1
                    # return task
                except Empty:
                    pass

                # 2. Try mappl queue
                try:
                    return self.mappl_queue.get_nowait()
                    # self.idle_workers -= 1
                    # return task
                except Empty:
                    pass

                # 3. Both empty, increment idle_workers
                self.idle_workers += 1
                if self.idle_workers >= self.workers:
                    # All workers idle. Check if we can transform mappl to agent.
                    if not self.mappl_queue.empty():
                        try:
                            self._drain_mappl_to_agent_queue()
                            self.idle_workers -= 1
                            self.condition.notify_all()
                            continue

                        except Empty:
                            pass

                    self.shutdown = True
                    self.condition.notify_all()
                    return None

                self.condition.wait()
                self.idle_workers -= 1

        return None

    def _drain_mappl_to_agent_queue(self):
        mappl_task = self.mappl_queue.get_nowait()

        regrouped = group_lints_by_filter_keys(
            mappl_task.items,
            "agent",
            self.filter_key_opts,
        )

        for group_items in regrouped.values():
            sample = next(iter(group_items))
            filter_keys = CargoResult.filter_keys_from_opts(
                sample,
                self.filter_key_opts,
            )

            agent_task = Task(
                source=mappl_task.source,
                mode="agent",
                items=set(group_items),
                filter_keys=filter_keys,
                group_signature=build_group_signature(filter_keys),
                generation=mappl_task.generation,
            )
            self.agent_queue.put(agent_task)
