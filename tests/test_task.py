from __future__ import annotations

from pathlib import Path

from agent.base_agent import AgentResponse, BaseAgent
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import (
    TASK_MODE,
    TaskScheduler,
    TranslateTask,
    build_group_signature,
    build_tasks_from_result,
    get_filter_keys,
)
from agent.translate import Translate


class DummyAgent(BaseAgent):
    def __init__(self):
        super().__init__(
            model_id="dummy-model",
            base_url="http://localhost",
            api_key="dummy-key",
            name="DummyAgent",
        )

    def query(
        self,
        prompt: str,
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        **kwargs,
    ) -> AgentResponse:
        return AgentResponse.create_partial_response(content="dummy")


def make_translate(tmp_path: Path) -> Translate:
    return Translate(
        project_dir=tmp_path,
        res_dir=tmp_path / "res",
        agent=DummyAgent(),
        custom_tools=[],
        mcp_tools=[],
        tool_timeout=1.0,
        llm_timeout=1.0,
        filter_key_opts=["tool", "group", "lint", "filename"],
        lint_to_group_dct={},
        release=True,
        disable_participants=["tests"],
        max_attempts=3,
    )


def make_item(
    filename: str = "src/lib.rs",
    *,
    machine_applicable: bool = False,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename=filename,
        rendered=f"--> {filename}:1:1\nwarning",
        machine_applicable=machine_applicable,
    )


def make_task(
    item: CargoResultItemLint,
    *,
    mode: TASK_MODE = "agent",
    source: str = "compile",
    generation: int = 0,
) -> TranslateTask:
    filter_keys = ["clippy", "style", "needless_return", item.filename]
    group_signature = f"clippy-style-needless_return-{item.filename.replace('/', '.')}"
    return TranslateTask(
        source=source,
        mode=mode,
        item=item,
        filter_keys=filter_keys,
        group_signature=group_signature,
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


def test_build_group_signature_normalizes():
    got = build_group_signature(["clippy", "style", "needless_return", "src/lib.rs"])
    assert got == "clippy-style-needless_return-src.lib.rs"


def test_build_group_signature_empty_fallback():
    got = build_group_signature(["", "   "])
    assert got == "all"


def test_get_filter_keys_auto_mappl_ignores_opts():
    item = make_item(machine_applicable=True, filename="src/lib.rs")
    got = get_filter_keys(item, "auto_mappl", ["tool", "group", "lint", "filename"])
    assert got == ["machine_applicable"]


def test_build_tasks_from_result_agent_mode():
    item = make_item(machine_applicable=False, filename="src/lib.rs")
    source_result = CargoResult(res_data_lint=[item])

    tasks = build_tasks_from_result(
        source="clippy",
        source_result=source_result,
        mode="agent",
        generation=2,
        filter_key_opts=["tool", "group", "lint", "filename"],
        group_attempts={},
    )

    assert len(tasks) == 1
    task = tasks[0]
    assert task.mode == "agent"
    assert task.filter_keys == ["clippy", "style", "needless_return", "src/lib.rs"]
    assert task.group_signature == "clippy-style-needless_return-src.lib.rs"
    assert task.generation == 2
    assert task.attempt == 1


def test_build_tasks_from_result_auto_mappl_filters_non_mappl():
    mappl = make_item(machine_applicable=True, filename="src/a.rs")
    non_mappl = make_item(machine_applicable=False, filename="src/b.rs")
    source_result = CargoResult(res_data_lint=[mappl, non_mappl])

    tasks = build_tasks_from_result(
        source="clippy",
        source_result=source_result,
        mode="auto_mappl",
        generation=0,
        filter_key_opts=["tool", "group", "lint", "filename"],
        group_attempts={},
    )

    assert len(tasks) == 1
    task = tasks[0]
    assert task.item == mappl
    assert task.filter_keys == ["machine_applicable"]
    assert task.group_signature == "machine_applicable"


def test_build_tasks_from_result_uses_attempt_from_group_attempts():
    item = make_item(machine_applicable=False, filename="src/lib.rs")
    source_result = CargoResult(res_data_lint=[item])
    key = ("agent", "clippy-style-needless_return-src.lib.rs", 4)

    tasks = build_tasks_from_result(
        source="clippy",
        source_result=source_result,
        mode="agent",
        generation=4,
        filter_key_opts=["tool", "group", "lint", "filename"],
        group_attempts={key: 2},
    )

    assert len(tasks) == 1
    assert tasks[0].attempt == 3


def test_task_pool_no_item_loss_on_inflight_duplicate(tmp_path: Path):
    scheduler = TaskScheduler()
    item1 = make_item("src/a.rs")
    item2 = make_item("src/a.rs")
    task1 = make_task(item1)
    task2 = make_task(item2)

    scheduler.enqueue_task(task1)
    key = task1.key
    assert key in scheduler.queued_groups
    assert scheduler.group_pending_items[key] == {item1}

    popped = scheduler.next_task(task1.generation)
    assert popped is not None
    assert popped.key == key
    assert key not in scheduler.queued_groups

    assert scheduler.acquire_group(key)
    scheduler.enqueue_task(task2)

    assert scheduler.group_pending_items[key] == {item1, item2}
    assert scheduler.task_queue.empty()


def test_task_pool_stale_task_dropped_and_state_cleared(tmp_path: Path):
    scheduler = TaskScheduler()
    item = make_item()
    stale_task = make_task(item, generation=0)

    scheduler.enqueue_task(stale_task)
    key = stale_task.key
    scheduler.group_attempts[key] = 2

    got = scheduler.next_task(generation=1)

    assert got is None
    assert key not in scheduler.group_pending_items
    assert key not in scheduler.group_attempts
    assert scheduler.metrics["stale_dropped"] == 1
