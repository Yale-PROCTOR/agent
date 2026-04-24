from __future__ import annotations

from pathlib import Path

from agent.base_agent import AgentResponse, BaseAgent
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import (
    TASK_MODE,
    TaskScheduler,
    TranslateTask,
    build_group_signature,
    build_proc_id,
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


def test_build_proc_id_short_attempt_suffix():
    got = build_proc_id("clippy-style-needless_return-src.lib.rs", 3)
    assert got == "clippy-style-needless_return-src.lib.rs-a3"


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
    translate = make_translate(tmp_path)
    item1 = make_item("src/a.rs")
    item2 = make_item("src/a.rs")
    task1 = make_task(item1)
    task2 = make_task(item2)

    translate._enqueue_task(task1)
    key = task1.key
    assert key in translate.queued_groups
    assert translate.group_pending_items[key] == {item1}

    popped = translate._next_task()
    assert popped is not None
    assert popped.key == key
    assert key not in translate.queued_groups

    assert translate._acquire_group(key)
    translate._enqueue_task(task2)

    assert translate.group_pending_items[key] == {item1, item2}
    assert translate.task_queue.empty()


def test_task_pool_stale_task_dropped_and_state_cleared(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    stale_task = make_task(item, generation=0)

    translate._enqueue_task(stale_task)
    key = stale_task.key
    translate.group_attempts[key] = 2

    translate.generation = 1
    got = translate._next_task()

    assert got is None
    assert key not in translate.group_pending_items
    assert key not in translate.group_attempts
    assert translate.task_pool_metrics["stale_dropped"] == 1


def test_task_pool_metrics_record_terminal_failure(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item)

    translate.set_current_result("compile", CargoResult(res_data_lint=[item]))
    translate.set_current_result("clippy", CargoResult(res_data_lint=[]))
    translate._enqueue_task(task)

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    def _always_fail(_task: TranslateTask, _source_result: CargoResult) -> bool:
        return False

    translate._process_item_in_worktree = _always_fail  # type: ignore[method-assign]
    translate._process_machine_applicable_items_in_worktree = lambda _task: True  # type: ignore[method-assign]

    translate.max_attempts = 1
    translate.run()

    assert translate.task_pool_metrics["retryable_failure"] >= 1
    assert translate.task_pool_metrics["terminal_failure"] >= 1


def test_task_pool_auto_mappl_runs_once_per_generation(tmp_path: Path):
    translate = make_translate(tmp_path)
    mappl_item = CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename="src/lib.rs",
        rendered="--> src/lib.rs:1:1\nwarning",
        machine_applicable=True,
    )

    translate.set_current_result("compile", CargoResult(res_data_lint=[]))
    translate.set_current_result("clippy", CargoResult(res_data_lint=[mappl_item]))

    translate._enqueue_generation_tasks()
    first_pass_modes: list[str] = []
    while True:
        task = translate._next_task()
        if task is None:
            break
        first_pass_modes.append(task.mode)
        translate.scheduler.clear_key_state(task.key)

    assert first_pass_modes.count("auto_mappl") == 1
    assert first_pass_modes.count("agent") == 1

    translate._enqueue_generation_tasks()
    second_pass_modes: list[str] = []
    while True:
        task = translate._next_task()
        if task is None:
            break
        second_pass_modes.append(task.mode)
        translate.scheduler.clear_key_state(task.key)

    assert second_pass_modes.count("auto_mappl") == 0
    assert second_pass_modes.count("agent") == 1


def test_task_pool_attempt_equal_max_attempts_becomes_terminal(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item)

    translate.set_current_result("compile", CargoResult(res_data_lint=[item]))
    translate.set_current_result("clippy", CargoResult(res_data_lint=[]))
    translate._enqueue_task(task)

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    call_count = {"value": 0}

    def _always_fail(_task: TranslateTask, _source_result: CargoResult) -> bool:
        call_count["value"] += 1
        return False

    translate._process_item_in_worktree = _always_fail  # type: ignore[method-assign]
    translate._process_machine_applicable_items_in_worktree = lambda _task: True  # type: ignore[method-assign]

    translate.max_attempts = 2
    translate.run()

    assert call_count["value"] == 2
    assert translate.task_pool_metrics["retryable_failure"] == 2
    assert translate.task_pool_metrics["terminal_failure"] == 1
    assert translate.task_queue.empty()
