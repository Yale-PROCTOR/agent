from queue import Empty
from typing import Any

from idm_agent.representation import (
    FILTER_KEY_OPT,
)
from idm_agent.task import Task
from idm_agent.utils import getLogger

logger = getLogger(__name__)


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
        self.condition = manager.Condition()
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

    def put(self, task: Task):
        if task.mode == "agent":
            self.agent_queue.put(task)
        elif task.mode == "mappl":
            self.mappl_queue.put(task)
        else:
            raise ValueError(f"Unknown task mode: {task.mode}")

        with self.condition:
            self.condition.notify_all()

    def _try_get_any(self) -> Task | None:
        try:
            return self.agent_queue.get_nowait()
        except Empty:
            pass
        try:
            return self.mappl_queue.get_nowait()
        except Empty:
            pass
        return None

    def get(self) -> Task | None:
        with self.condition:
            while not self.is_shutdown:
                task = self._try_get_any()
                if task:
                    return task

                # Both empty, increment idle_workers
                self.idle_workers_count += 1
                try:
                    if self.idle_workers_count >= self.workers:
                        # Last worker idling: wait briefly for transit tasks
                        # or final notifications.
                        if not self.condition.wait(timeout=0.5):
                            # Grace period expired. Final check.
                            task = self._try_get_any()
                            if task:
                                return task

                            # Truly nothing left. Shut down.
                            self.is_shutdown = True
                            self.condition.notify_all()
                            return None
                        # Condition was notified during grace period
                        continue

                    self.condition.wait(timeout=1.0)
                finally:
                    self.idle_workers_count -= 1

        return None
