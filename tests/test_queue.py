from unittest.mock import MagicMock

from agent.participants import StageParticipant
from agent.queue import QueueManager, build_generation_tasks
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import Task


def make_item(
    tag: str, filename: str, machine_applicable: bool = False
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=tag,
        filename=filename,
        rendered="warning",
        machine_applicable=machine_applicable,
    )


def test_build_generation_tasks_dedupes_lints():
    p1 = MagicMock(spec=StageParticipant)
    p1.schedulable = True
    p1.enqueue_modes = ("agent",)

    p2 = MagicMock(spec=StageParticipant)
    p2.schedulable = True
    p2.enqueue_modes = ("agent",)

    stage_participants = {"p1": p1, "p2": p2}

    item = make_item("c::s::l", "src/main.rs")
    res1 = CargoResult(res_data_lint=[item])
    res2 = CargoResult(res_data_lint=[item])

    current_results = {"p1": res1, "p2": res2}

    tasks = build_generation_tasks(
        stage_participants=stage_participants,
        current_results=current_results,
        generation=0,
        is_auto_attempted=True,
        filter_key_opts=["tool", "group", "lint", "filename"],
    )

    # Only one task should be created for the same lint across sources
    agent_tasks = [t for t in tasks if t.mode == "agent"]
    assert len(agent_tasks) == 1
    assert len(agent_tasks[0].items) == 1


def test_build_generation_tasks_empty_filter_keys():
    p1 = MagicMock(spec=StageParticipant)
    p1.schedulable = True
    p1.enqueue_modes = ("agent",)

    stage_participants = {"p1": p1}
    item = make_item("c::s::l", "src/main.rs")
    current_results = {"p1": CargoResult(res_data_lint=[item])}

    tasks = build_generation_tasks(
        stage_participants=stage_participants,
        current_results=current_results,
        generation=0,
        is_auto_attempted=True,
        filter_key_opts=[],  # Empty opts
    )

    assert len(tasks) == 1
    assert tasks[0].group_signature == "all"


def test_build_generation_tasks_mappl_mode():
    p1 = MagicMock(spec=StageParticipant)
    p1.schedulable = True
    p1.enqueue_modes = ("mappl", "agent")

    stage_participants = {"p1": p1}
    item1 = make_item("c::s::l1", "src/main.rs", machine_applicable=True)
    item2 = make_item("c::s::l2", "src/main.rs", machine_applicable=False)

    current_results = {"p1": CargoResult(res_data_lint=[item1, item2])}

    tasks = build_generation_tasks(
        stage_participants=stage_participants,
        current_results=current_results,
        generation=0,
        is_auto_attempted=False,
        filter_key_opts=["tool", "group", "lint", "filename"],
    )

    mappl_tasks = [t for t in tasks if t.mode == "mappl"]
    agent_tasks = [t for t in tasks if t.mode == "agent"]

    # Mappl task should only include machine_applicable item
    assert len(mappl_tasks) == 1
    assert len(mappl_tasks[0].items) == 1
    assert next(iter(mappl_tasks[0].items)) == item1

    # Agent tasks should include all items
    assert len(agent_tasks) == 2


def test_queue_manager_transform():
    manager = QueueManager(
        workers=1, filter_key_opts=["tool", "group", "lint", "filename"]
    )

    item = make_item("c::s::l", "src/main.rs", machine_applicable=True)
    mappl_task = Task(
        source="p1",
        mode="mappl",
        items={item},
        filter_keys=["machine_applicable"],
        group_signature="machine_applicable",
        generation=0,
    )

    manager.put(mappl_task)

    # Since agent_queue is empty and we have 1 worker,
    # we can simulate a worker being idle and causing transform.
    # We call get() from a "worker".

    task = manager.get()
    # First call to get() should pick from mappl_queue because agent_queue is empty.
    assert task == mappl_task

    # Now mappl_queue is empty, agent_queue is empty.
    # If we call get() again, it will increment idle_workers.
    # Since workers=1, it will reach threshold and try transform.
    # But mappl_queue is already empty. So it will shutdown and return None.

    assert manager.get() is None
    assert manager.shutdown


def test_queue_manager_transform_with_mappl_remaining():
    # If a mappl task is put while workers are idle
    manager = QueueManager(
        workers=2, filter_key_opts=["tool", "group", "lint", "filename"]
    )

    item = make_item("c::s::l", "src/main.rs", machine_applicable=True)
    mappl_task = Task(
        source="p1",
        mode="mappl",
        items={item},
        filter_keys=["machine_applicable"],
        group_signature="machine_applicable",
        generation=0,
    )

    # Simulate worker 1 getting stuck or similar, so worker 2 triggers transform.
    # Actually, the simplest way is to manually populate mappl_queue and then call
    # get() when all other workers are "idle".

    manager.mappl_queue.put(mappl_task)
    manager.idle_workers = 1  # One worker already idle

    # Worker 2 calls get()
    task = manager.get()

    # It should have found mappl_task in the initial check!
    assert task == mappl_task


def test_queue_manager_wait_and_notify():
    import threading
    import time

    manager = QueueManager(workers=2, filter_key_opts=[])

    def producer():
        time.sleep(0.1)
        item = make_item("c::s::l", "src/main.rs")
        task = Task(
            source="p1",
            mode="agent",
            items={item},
            filter_keys=[],
            group_signature="all",
            generation=0,
        )
        manager.put(task)

    thread = threading.Thread(target=producer)
    thread.start()

    task = manager.get()
    assert task is not None
    assert task.mode == "agent"
    thread.join()
