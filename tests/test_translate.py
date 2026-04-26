from __future__ import annotations

from pathlib import Path
from typing import cast

from agent.base_agent import AgentResponse, BaseAgent
from agent.participants import StageParticipant
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import TASK_MODE, TranslateTask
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
    attempt: int = 1,
) -> TranslateTask:
    filter_keys = (
        ["machine_applicable"]
        if mode == "mappl"
        else ["clippy", "style", "needless_return", item.filename]
    )
    group_signature = (
        "machine_applicable"
        if mode == "mappl"
        else f"clippy-style-needless_return-{item.filename.replace('/', '.')}"
    )
    return TranslateTask(
        source=source,
        mode=mode,
        item=item,
        filter_keys=filter_keys,
        group_signature=group_signature,
        attempt=attempt,
        generation=generation,
    )


def test_Translate_registry_set_get_roundtrip(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])

    translate.current_results["compile"] = compile_result

    assert translate.current_results.get("compile") == compile_result


def test_Translate_registry_unknown_source_returns_none(tmp_path: Path):
    translate = make_translate(tmp_path)

    assert translate.current_results.get("unknown") is None


def test_Translate_registry_sets_multiple_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])
    clippy_result = CargoResult(res_data_lint=[make_item("src/lib.rs")])

    translate.current_results["compile"] = compile_result
    translate.current_results["clippy"] = clippy_result

    assert translate.current_results.get("compile") == compile_result
    assert translate.current_results.get("clippy") == clippy_result


def test_Translate_enqueue_generation_requires_all_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = make_item("src/main.rs")
    clippy_item = make_item("src/lib.rs", machine_applicable=True)

    translate.current_results["compile"] = CargoResult(res_data_lint=[compile_item])
    translate._enqueue_generation_tasks()
    assert translate.scheduler.task_queue.empty()

    translate.current_results["clippy"] = CargoResult(res_data_lint=[clippy_item])
    translate._enqueue_generation_tasks()
    assert not translate.scheduler.task_queue.empty()


def test_Translate_dispatch_task_fails_for_missing_source(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item, source="compile")

    assert translate._dispatch_task(task) is False


def test_Translate_enqueue_generation_uses_descriptor_modes(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = CargoResultItemLint(
        tag="rustc::warning::unused_mut",
        filename="src/main.rs",
        rendered="--> src/main.rs:1:1\nwarning",
        machine_applicable=True,
    )
    clippy_item = make_item("src/lib.rs", machine_applicable=True)

    translate.current_results["compile"] = CargoResult(res_data_lint=[compile_item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[clippy_item])

    translate._enqueue_generation_tasks()

    first_pass = []
    while True:
        task = translate.scheduler.next_task(translate.generation)
        if task is None:
            break
        first_pass.append((task.source, task.mode))
        translate.scheduler.clear_key_state(task.key)

    assert first_pass.count(("compile", "agent")) == 1
    assert first_pass.count(("compile", "mappl")) == 1
    assert first_pass.count(("clippy", "agent")) == 1
    assert first_pass.count(("clippy", "mappl")) == 0
    assert len([pair for pair in first_pass if pair[1] == "mappl"]) == 1

    translate._enqueue_generation_tasks()
    second_pass = []
    while True:
        task = translate.scheduler.next_task(translate.generation)
        if task is None:
            break
        second_pass.append((task.source, task.mode))
        translate.scheduler.clear_key_state(task.key)

    assert second_pass.count(("compile", "agent")) == 1
    assert second_pass.count(("compile", "mappl")) == 0
    assert second_pass.count(("clippy", "agent")) == 1
    assert second_pass.count(("clippy", "mappl")) == 0


def test_Translate_enqueue_generation_allows_compile_mappl_only(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = CargoResultItemLint(
        tag="rustc::warning::unused_mut",
        filename="src/main.rs",
        rendered="--> src/main.rs:1:1\nwarning",
        machine_applicable=True,
    )

    translate.current_results["compile"] = CargoResult(res_data_lint=[compile_item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[])

    translate._enqueue_generation_tasks()

    tasks = []
    while True:
        task = translate.scheduler.next_task(translate.generation)
        if task is None:
            break
        tasks.append((task.source, task.mode))
        translate.scheduler.clear_key_state(task.key)

    assert ("compile", "mappl") in tasks


def test_Translate_refresh_state_from_main_uses_source_descriptors(tmp_path: Path):
    from tests.conftest import make_participant_pair

    translate = make_translate(tmp_path)

    compile_item = CargoResultItemLint(
        tag="clippy::style::test",
        filename="src/main.rs",
        rendered="test lint",
        machine_applicable=False,
    )
    clippy_item = CargoResultItemLint(
        tag="clippy::style::test2",
        filename="src/lib.rs",
        rendered="test lint 2",
        machine_applicable=False,
    )
    calls = {"compile": 0, "clippy": 0}

    def _compile_refresh(_fix: bool):
        calls["compile"] += 1
        return CargoResult(res_data_lint=[compile_item]), ""

    def _clippy_refresh(_fix: bool):
        calls["clippy"] += 1
        return CargoResult(res_data_lint=[clippy_item]), ""

    translate.stage_participants = make_participant_pair(
        compile_refresh_fn=_compile_refresh,
        clippy_refresh_fn=_clippy_refresh,
        compile_modes=("agent",),
        clippy_modes=("mappl", "agent"),
    )

    translate._refresh_state_from_main()

    assert calls == {"compile": 1, "clippy": 1}
    compile_result = translate.current_results.get("compile")
    clippy_result = translate.current_results.get("clippy")
    assert compile_result is not None
    assert clippy_result is not None
    assert cast(CargoResult, compile_result).res_data_lint == [compile_item]
    assert cast(CargoResult, clippy_result).res_data_lint == [clippy_item]


def test_Translate_dispatch_task_fails_for_source_not_in_descriptors(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item, source="clippy")

    translate.stage_participants = {
        "compile": StageParticipant(
            name="compile",
            schedulable=True,
            enqueue_modes=("agent",),
            result_key="compile_lints_success",
            setup_fn=lambda: (CargoResult(), ""),
            refresh_fn=lambda _fix: (CargoResult(res_data_lint=[]), ""),
            check_fn=lambda _: (CargoResult(), ""),
            post_process_fn=None,
            exit_early_fn=None,
        )
    }
    translate.current_results["clippy"] = CargoResult(res_data_lint=[item])

    assert translate._dispatch_task(task) is False


def test_Translate_build_proc_id_includes_attempt(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    filter_keys = ["clippy", "style", "needless_return", "src/lib.rs"]

    proc_id = translate._build_proc_id(filter_keys, item)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-a1"

    translate.processed_items[item] = {"attempts": 2, "solved": False}
    proc_id = translate._build_proc_id(filter_keys, item)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-a3"


def test_Translate_acquire_release_group(tmp_path: Path):
    translate = make_translate(tmp_path)
    key = ("agent", "clippy-style-needless_return-src.lib.rs", 0)

    assert translate.scheduler.acquire_group(key)
    assert not translate.scheduler.acquire_group(key)

    translate.scheduler.release_group(key)
    assert translate.scheduler.acquire_group(key)


def test_Translate_run_skips_in_flight_item_without_requeue(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()

    task = make_task(item)
    translate.scheduler.enqueue_task(task)
    translate.current_results["compile"] = CargoResult(res_data_lint=[item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[])

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate.scheduler.acquire_group = lambda _key: False  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    def _unexpected(*_args: object, **_kwargs: object) -> bool:
        raise AssertionError("processing should not run for in-flight duplicate")

    translate._process_item_in_worktree = _unexpected  # type: ignore[method-assign]
    translate._process_machine_applicable_items_in_worktree = _unexpected  # type: ignore[method-assign]

    translate.run()
    assert translate.scheduler.task_queue.empty()


def test_Translate_run_requeues_item_on_worktree_failure(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()

    translate.scheduler.enqueue_task(make_task(item))
    translate.current_results["compile"] = CargoResult(res_data_lint=[item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[])

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    call_count = {"value": 0}

    def _fail_once_and_mark_exhausted(
        _task: TranslateTask,
        _source_result: CargoResult,
    ) -> bool:
        call_count["value"] += 1
        if call_count["value"] == 1:
            translate.processed_items[item] = {
                "attempts": translate.max_attempts + 1,
                "solved": False,
            }
            return False
        return True

    translate._process_item_in_worktree = _fail_once_and_mark_exhausted  # type: ignore[method-assign]
    translate._process_machine_applicable_items_in_worktree = lambda _task: True  # type: ignore[method-assign]

    translate.run()
    assert call_count["value"] == 1
    assert translate.scheduler.task_queue.empty()


def test_Translate_run_requeues_machine_applicable_item_on_failure(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item(machine_applicable=True)

    translate.scheduler.enqueue_task(make_task(item, mode="mappl", source="clippy"))
    translate.current_results["compile"] = CargoResult(res_data_lint=[item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[item])

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    machine_calls = {"value": 0}
    regular_calls = {"value": 0}

    def _machine_fail_once_and_mark_exhausted(_task: TranslateTask) -> bool:
        machine_calls["value"] += 1
        if machine_calls["value"] == 1:
            translate.processed_items[item] = {
                "attempts": translate.max_attempts + 1,
                "solved": False,
            }
            return False
        return True

    def _regular_should_not_run(
        _task: TranslateTask,
        _source_result: CargoResult,
    ) -> bool:
        regular_calls["value"] += 1
        return True

    translate._process_machine_applicable_items_in_worktree = (  # type: ignore[method-assign]
        _machine_fail_once_and_mark_exhausted
    )
    translate._process_item_in_worktree = _regular_should_not_run  # type: ignore[method-assign]

    translate.run()
    assert machine_calls["value"] == 1
    assert regular_calls["value"] == 0
    assert translate.scheduler.task_queue.empty()


def test_Translate_refresh_state_from_main_updates_queues(tmp_path: Path):
    from tests.conftest import make_participant_pair

    translate = make_translate(tmp_path)

    item_compile = CargoResultItemLint(
        tag="rustc::warning::unused_mut",
        filename="src/main.rs",
        rendered="--> src/main.rs:1:1\nwarning",
        machine_applicable=False,
    )
    item_clippy = CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename="src/lib.rs",
        rendered="--> src/lib.rs:2:1\nwarning",
        machine_applicable=False,
    )

    def _compile_refresh(_fix: bool):
        return CargoResult(res_data_lint=[item_compile]), ""

    def _clippy_refresh(_fix: bool):
        return CargoResult(res_data_lint=[item_clippy]), ""

    translate.stage_participants = make_participant_pair(
        compile_refresh_fn=_compile_refresh,
        clippy_refresh_fn=_clippy_refresh,
    )

    translate._refresh_state_from_main()

    compile_result = translate.current_results.get("compile")
    clippy_result = translate.current_results.get("clippy")
    assert compile_result is not None
    assert clippy_result is not None
    assert cast(CargoResult, compile_result).res_data_lint == [item_compile]
    assert cast(CargoResult, clippy_result).res_data_lint == [item_clippy]
    assert not translate.scheduler.task_queue.empty()


def test_scheduler_metrics_record_terminal_failure(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item)

    translate.current_results["compile"] = CargoResult(res_data_lint=[item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[])
    translate.scheduler.enqueue_task(task)

    translate._setup = lambda: True  # type: ignore[method-assign]
    translate._log_processed_items = lambda: None  # type: ignore[method-assign]

    def _always_fail(_task: TranslateTask, _source_result: CargoResult) -> bool:
        return False

    translate._process_item_in_worktree = _always_fail  # type: ignore[method-assign]
    translate._process_machine_applicable_items_in_worktree = lambda _task: True  # type: ignore[method-assign]

    translate.max_attempts = 1
    translate.run()

    assert translate.scheduler.metrics["retryable_failure"] >= 1
    assert translate.scheduler.metrics["terminal_failure"] >= 1


def test_mappl_runs_once_per_generation(tmp_path: Path):
    translate = make_translate(tmp_path)
    mappl_item = make_item("src/lib.rs", machine_applicable=True)

    translate.current_results["compile"] = CargoResult(res_data_lint=[])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[mappl_item])

    translate._enqueue_generation_tasks()
    first_pass_modes: list[str] = []
    while True:
        task = translate.scheduler.next_task(translate.generation)
        if task is None:
            break
        first_pass_modes.append(task.mode)
        translate.scheduler.clear_key_state(task.key)

    assert first_pass_modes.count("mappl") == 1
    assert first_pass_modes.count("agent") == 1

    translate._enqueue_generation_tasks()
    second_pass_modes: list[str] = []
    while True:
        task = translate.scheduler.next_task(translate.generation)
        if task is None:
            break
        second_pass_modes.append(task.mode)
        translate.scheduler.clear_key_state(task.key)

    assert second_pass_modes.count("mappl") == 0
    assert second_pass_modes.count("agent") == 1


def test_attempt_equal_max_attempts_becomes_terminal(tmp_path: Path):
    translate = make_translate(tmp_path)
    item = make_item()
    task = make_task(item)

    translate.current_results["compile"] = CargoResult(res_data_lint=[item])
    translate.current_results["clippy"] = CargoResult(res_data_lint=[])
    translate.scheduler.enqueue_task(task)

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
    assert translate.scheduler.metrics["retryable_failure"] == 2
    assert translate.scheduler.metrics["terminal_failure"] == 1
    assert translate.scheduler.task_queue.empty()
