import multiprocessing
import time

import pytest

from idm_agent.queue import QueueManager
from idm_agent.representation import CargoResultItemLint
from idm_agent.task import Task


def worker_proc(worker_id, queue_manager, results):
    while True:
        task = queue_manager.get()
        if task is None:
            break
        results.append(task.group_signature)


@pytest.mark.slow
@pytest.mark.parametrize("iteration", range(20))
def test_termination_race_stress(iteration):
    with multiprocessing.Manager() as manager:
        workers = 4
        queue_manager = QueueManager(
            workers=workers, filter_key_opts=[], manager=manager
        )
        results = manager.list()

        # 1. Start workers
        processes = [
            multiprocessing.Process(
                target=worker_proc, args=(i, queue_manager, results)
            )
            for i in range(workers)
        ]
        for p in processes:
            p.daemon = True  # Ensure they exit if the test crashes
            p.start()

        # 2. Give them a moment to start waiting
        time.sleep(0.2)

        # 3. Enqueue a single task and hope it's not lost
        item = CargoResultItemLint(
            tag="t", filename="f", rendered="r", machine_applicable=False
        )
        task = Task(
            mode="agent",
            items={item},
            filter_keys=[],
            group_signature="final-task",
            generation=0,
        )

        queue_manager.put(task)
        for p in processes:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()

        assert "final-task" in list(results), f"Task was lost in iteration {iteration}"
