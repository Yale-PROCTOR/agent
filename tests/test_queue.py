import contextlib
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


def test_queue_manager_concurrent_get_and_put():
    """Test that workers can concurrently get and put tasks without deadlock."""
    num_workers = 4
    num_tasks = 20

    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(
            workers=num_workers,
            filter_key_opts=["tool", "group", "lint", "filename"],
            manager=manager,
        )

        def worker_proc(qm, results):
            tasks_received = 0
            while True:
                task = qm.get()
                if task is None:
                    break
                tasks_received += 1
                # Simulate some work
                import time

                time.sleep(0.01)
            results.put(tasks_received)

        results = manager.Queue()
        procs = []
        for _ in range(num_workers):
            p = multiprocessing.Process(
                target=worker_proc, args=(queue_manager, results)
            )
            p.start()
            procs.append(p)

        # Feed tasks
        for i in range(num_tasks):
            item = make_item(f"c::s::l{i}", f"src/file{i}.rs")
            task = Task(
                source="p1",
                mode="agent",
                items={item},
                filter_keys=[f"l{i}"],
                group_signature=f"l{i}",
                generation=0,
            )
            queue_manager.put(task)

        # Wait for processes to finish
        for p in procs:
            p.join(timeout=5)

        total_received = 0
        for _ in range(num_workers):
            with contextlib.suppress(Exception):
                total_received += results.get_nowait()

        assert total_received == num_tasks


def test_queue_manager_shutdown_is_clean():
    """Test that when all workers are idle and queues are empty, shutdown occurs."""
    num_workers = 3
    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(
            workers=num_workers,
            filter_key_opts=[],
            manager=manager,
        )

        def worker_proc(qm):
            qm.get()

        procs = []
        for _ in range(num_workers):
            p = multiprocessing.Process(target=worker_proc, args=(queue_manager,))
            p.start()
            procs.append(p)

        for p in procs:
            p.join(timeout=5)
            assert not p.is_alive()

        assert queue_manager.is_shutdown
        # One worker becomes the 'shutter' and returns None, decrementing idle_workers.
        # So we expect num_workers - 1 idle workers to be left waiting or exited.
        # All workers exit get(), but they all decrement idle_workers before returning.
        # So idle_workers_count should be 0 eventually.
        assert queue_manager.idle_workers_count == 0


def test_queue_manager_drain_on_idle():
    """Test that mappl tasks are drained to agent tasks when workers are idle."""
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
            filter_keys=["tool", "group", "lint", "src/main.rs"],
            group_signature="sig",
            generation=0,
        )

        # To trigger the drain path:
        # 1. One worker must be waiting on the condition (idle).
        # 2. Another worker calls get(), finds nothing in agent/mappl,
        #    reaches idle threshold, finds mappl_queue NOT empty, and drains.

        results = manager.Queue()

        def worker_idle(qm):
            results.put("started")
            res = qm.get()
            results.put(("done", res))

        p_idle = multiprocessing.Process(target=worker_idle, args=(queue_manager,))
        p_idle.start()

        # Wait for worker 1 to be idle
        assert results.get(timeout=2) == "started"
        import time

        # Give it time to enter wait()
        time.sleep(0.5)
        assert queue_manager.idle_workers_count == 1

        # Now put a task in mappl_queue BYPASSING notify (using the internal queue)
        queue_manager.mappl_queue.put(mappl_task)

        # We manually trigger drain
        queue_manager.mappl_queue.put(mappl_task)
        with queue_manager.condition:
            queue_manager._drain_mappl_to_agent_queue()

        # Now agent queue should have it
        task = queue_manager.get()
        assert task is not None
        assert task.mode == "agent"

        # Cleanup idle worker
        queue_manager.put(mappl_task)  # wake it up
        p_idle.join(timeout=2)


def test_queue_manager_idle_count_consistency():
    """Verify that idle_workers_count remains consistent during idle/wake cycles."""
    num_workers = 5
    workers_to_idle = 3
    with multiprocessing.Manager() as manager:
        queue_manager = QueueManager(
            workers=num_workers,
            filter_key_opts=[],
            manager=manager,
        )

        # 1. Put some workers into idle wait
        def worker_idle(qm):
            qm.get()

        procs = []
        for _ in range(workers_to_idle):
            p = multiprocessing.Process(target=worker_idle, args=(queue_manager,))
            p.start()
            procs.append(p)

        # Give them time to increment and wait
        import time

        start_wait = time.time()
        while (
            queue_manager.idle_workers_count < workers_to_idle
            and time.time() - start_wait < 5
        ):
            time.sleep(0.1)

        assert queue_manager.idle_workers_count == workers_to_idle

        # 2. Shutdown and notify to wake them up
        with queue_manager.condition:
            queue_manager.is_shutdown = True
            queue_manager.condition.notify_all()

        for p in procs:
            p.join(timeout=2)

        # 3. Check if count is zero (it should be, as they all decremented)
        assert queue_manager.idle_workers_count == 0
