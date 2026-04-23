from agent.representation import CargoResultItemLint
from agent.task_pool import TranslateTask
from agent.task_scheduler import TaskScheduler


def make_item() -> CargoResultItemLint:
    return CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename="src/lib.rs",
        rendered="--> src/lib.rs:1:1\nwarning",
        machine_applicable=False,
    )


def make_task(item: CargoResultItemLint, generation: int = 0) -> TranslateTask:
    return TranslateTask(
        source="compile",
        mode="agent",
        item=item,
        filter_keys=["clippy", "style", "needless_return", item.filename],
        group_signature="clippy-style-needless_return-src.lib.rs",
        attempt=1,
        generation=generation,
    )


def test_scheduler_enqueue_deduplicates_by_key():
    scheduler = TaskScheduler()
    item1 = make_item()
    item2 = item1.model_copy(update={"rendered": "--> src/lib.rs:3:1\nwarning"})

    scheduler.enqueue_task(make_task(item1))
    scheduler.enqueue_task(make_task(item2))

    assert scheduler.task_queue.qsize() == 1
    key = ("agent", "clippy-style-needless_return-src.lib.rs", 0)
    assert scheduler.group_pending_items[key] == {item1, item2}


def test_scheduler_next_task_drops_stale():
    scheduler = TaskScheduler()
    item = make_item()
    scheduler.enqueue_task(make_task(item, generation=0))

    task = scheduler.next_task(generation=1)
    assert task is None
    assert scheduler.metrics["stale_dropped"] == 1


def test_scheduler_invariant_violations_detect_overlap():
    scheduler = TaskScheduler()
    key = ("agent", "clippy-style-needless_return-src.lib.rs", 0)
    scheduler.queued_groups.add(key)
    scheduler.in_flight_groups.add(key)

    violations = scheduler.invariant_violations()
    assert len(violations) == 1
    assert "queued_groups" in violations[0]
