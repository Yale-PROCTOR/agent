from queue import Empty
from typing import TYPE_CHECKING, Any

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
    def __init__(
        self,
        workers: int,
        filter_key_opts: list[FILTER_KEY_OPT],
        manager: Any,
    ):
        self.workers = workers
        self.filter_key_opts = filter_key_opts
        self.agent_queue = manager.Queue()
        self.mappl_queue = manager.Queue()
        self.lock = manager.Lock()
        self.condition = manager.Condition(self.lock)
        self.idle_workers_val = manager.Value("i", 0)
        self.shutdown_val = manager.Value("b", False)

    @property
    def idle_workers_count(self) -> int:
        return self.idle_workers_val.value

    @idle_workers_count.setter
    def idle_workers_count(self, value: int):
        self.idle_workers_val.value = value

    @property
    def is_shutdown(self) -> bool:
        return self.shutdown_val.value

    @is_shutdown.setter
    def is_shutdown(self, value: bool):
        self.shutdown_val.value = value

    def reset_idle(self):
        with self.lock:
            self.idle_workers_count = 0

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
            while not self.is_shutdown:
                # 1. Try agent queue
                try:
                    return self.agent_queue.get_nowait()
                except Empty:
                    pass

                # 2. Try mappl queue
                try:
                    return self.mappl_queue.get_nowait()
                except Empty:
                    pass

                # 3. Both empty, increment idle_workers
                self.idle_workers_count += 1
                if self.idle_workers_count >= self.workers:
                    # All workers idle. Check if we can transform mappl to agent.
                    if not self.mappl_queue.empty():
                        try:
                            self._drain_mappl_to_agent_queue()
                            self.idle_workers_count -= 1
                            self.condition.notify_all()
                            continue

                        except Empty:
                            pass

                    self.is_shutdown = True
                    self.condition.notify_all()
                    return None

                self.condition.wait()
                self.idle_workers_count -= 1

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
