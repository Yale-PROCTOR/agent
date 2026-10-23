import multiprocessing

from idm_agent.representation import CargoResultItemLint
from idm_agent.task import (
    Task,
    TaskTracker,
    build_group_signature,
    build_proc_id,
    get_filter_keys,
    group_lints_by_filter_keys,
)


def make_item(
    tag: str = "clippy::style::needless_return",
    filename: str = "src/main.rs",
    machine_applicable: bool = False,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=tag,
        filename=filename,
        rendered="warning",
        machine_applicable=machine_applicable,
    )


def test_build_group_signature_empty_fallback():
    assert build_group_signature([]) == "all"
    assert build_group_signature(["", "  "]) == "all"


def test_build_group_signature_normalizes():
    assert (
        build_group_signature(["clippy", "style", "src/lib.rs"])
        == "clippy-style-src.lib.rs"
    )
    assert build_group_signature(["  clippy  ", "style/group"]) == "clippy-style.group"


def test_build_proc_id():
    assert build_proc_id(["a", "b"], 2) == "a-b-g2"
    assert build_proc_id([], 0) == "all-g0"


def test_get_filter_keys():
    item = make_item(tag="c::s::l", filename="src/f.rs")
    opts = ["tool", "lint", "filename"]

    # agent mode
    assert get_filter_keys(item, "agent", opts) == ["c", "l", "src/f.rs"]  # type: ignore

    # mappl mode
    assert get_filter_keys(item, "mappl", opts) == ["machine_applicable"]  # type: ignore


def test_group_lints_by_filter_keys():
    item1 = make_item(tag="c::s::l1", filename="f1.rs")
    item2 = make_item(tag="c::s::l2", filename="f1.rs")
    item3 = make_item(tag="c::s::l1", filename="f1.rs")  # Same as item1

    items = [item1, item2, item3]
    opts = ["tool", "lint"]

    grouped = group_lints_by_filter_keys(items, "agent", opts)  # type: ignore

    assert len(grouped) == 2
    assert grouped[("c", "l1")] == {item1, item3}
    assert grouped[("c", "l2")] == {item2}


def test_task_tracker_eligibility():
    with multiprocessing.Manager() as manager:
        tracker = TaskTracker(max_attempts=3, manager=manager)
        item = make_item("c::s::l", "src/main.rs")
        task = Task(
            mode="agent",
            items={item},
            filter_keys=[],
            group_signature="all",
            generation=0,
        )

        assert len(tracker.filter_eligible_items(task.items)) == 1

        # Increment attempts
        tracker.increment_attempts(task)
        assert len(tracker.filter_eligible_items(task.items)) == 1

        tracker.increment_attempts(task)
        assert len(tracker.filter_eligible_items(task.items)) == 1

        tracker.increment_attempts(task)
        # Now attempts = 3, which is max_attempts
        assert len(tracker.filter_eligible_items(task.items)) == 0


def test_task_tracker_solved():
    with multiprocessing.Manager() as manager:
        tracker = TaskTracker(max_attempts=3, manager=manager)
        item = make_item("c::s::l", "src/main.rs")
        task = Task(
            mode="agent",
            items={item},
            filter_keys=[],
            group_signature="all",
            generation=0,
        )

        assert len(tracker.filter_eligible_items(task.items)) == 1

        tracker.register_items(task.items)

        # Mark as solved
        tracker.mark_solved(unsolved_items=set())
        assert len(tracker.filter_eligible_items(task.items)) == 0


def test_task_tracker_in_flight():
    with multiprocessing.Manager() as manager:
        tracker = TaskTracker(max_attempts=3, manager=manager)

        sig = "group1"
        assert tracker.try_acquire_in_flight(sig, generation=0) == "acquired"
        assert tracker.try_acquire_in_flight(sig, generation=0) == "collision_same_gen"
        assert tracker.try_acquire_in_flight(sig, generation=1) == "collision_new_gen"

        tracker.release_in_flight(sig)
        assert tracker.try_acquire_in_flight(sig, generation=1) == "acquired"


def test_task_tracker_metrics():
    with multiprocessing.Manager() as manager:
        tracker = TaskTracker(max_attempts=3, manager=manager)
        tracker.increment_metric("success")
        tracker.increment_metric("success")
        tracker.increment_metric("dispatched")

        metrics = tracker.get_metrics_dict()
        assert metrics["success"] == 2
        assert metrics["dispatched"] == 1
        assert metrics["semantic_failure"] == 0
        assert metrics["integration_failure"] == 0
