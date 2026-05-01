import multiprocessing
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
    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(
            workers=1,
            filter_key_opts=["tool", "group", "lint", "filename"],
            manager=manager,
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

        queue_manager.put(mappl_task)

        # First call to get() should pick from mappl_queue because agent_queue is empty.
        task = queue_manager.get()
        assert task == mappl_task

        # Now mappl_queue is empty, agent_queue is empty.
        # If we call get() again, it will increment idle_workers.
        # Since workers=1, it will reach threshold and try transform.
        # But mappl_queue is already empty. So it will shutdown and return None.

        assert queue_manager.get() is None
        assert queue_manager.is_shutdown


def test_queue_manager_transform_with_mappl_remaining():
    # If a mappl task is put while workers are idle
    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(
            workers=2,
            filter_key_opts=["tool", "group", "lint", "filename"],
            manager=manager,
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

        # Populate mappl_queue and then call get() when other workers are "idle"
        queue_manager.mappl_queue.put(mappl_task)
        queue_manager.idle_workers_count = 1  # One worker already idle

        # Worker 2 calls get()
        task = queue_manager.get()

        # It should have found mappl_task in the initial check!
        assert task == mappl_task


def test_queue_manager_wait_and_notify():
    import threading
    import time

    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(workers=2, filter_key_opts=[], manager=manager)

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
            queue_manager.put(task)

        thread = threading.Thread(target=producer)
        thread.start()

        task = queue_manager.get()
        assert task is not None
        assert task.mode == "agent"
        thread.join()
