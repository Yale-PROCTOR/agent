from __future__ import annotations

from pathlib import Path
from typing import cast

from agent.base_agent import AgentResponse, BaseAgent
from agent.participants import StageParticipant
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import TASK_MODE, Task, build_proc_id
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
        workers=1,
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
) -> Task:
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
    return Task(
        source=source,
        mode=mode,
        items={item},
        filter_keys=filter_keys,
        group_signature=group_signature,
        generation=generation,
    )


def test_Translate_registry_set_get_roundtrip(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])

    translate.tracker.set_current_results({"compile": compile_result})

    assert (
        translate.tracker.get_current_results_snapshot().get("compile")
        == compile_result
    )


def test_Translate_registry_unknown_source_returns_none(tmp_path: Path):
    translate = make_translate(tmp_path)

    assert translate.tracker.get_current_results_snapshot().get("unknown") is None


def test_Translate_registry_sets_multiple_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])
    clippy_result = CargoResult(res_data_lint=[make_item("src/lib.rs")])

    translate.tracker.set_current_results(
        {
            "compile": compile_result,
            "clippy": clippy_result,
        }
    )

    results = translate.tracker.get_current_results_snapshot()
    assert results.get("compile") == compile_result
    assert results.get("clippy") == clippy_result


def test_Translate_build_proc_id_uses_generation(tmp_path: Path):
    filter_keys = ["clippy", "style", "needless_return", "src/lib.rs"]

    proc_id = build_proc_id(filter_keys, 0)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-g0"

    proc_id = build_proc_id(filter_keys, 2)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-g2"


def test_Translate_enqueue_generation_requires_all_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = make_item("src/main.rs")
    clippy_item = make_item("src/lib.rs", machine_applicable=True)

    translate.tracker.set_current_results(
        {"compile": CargoResult(res_data_lint=[compile_item])}
    )
    translate._enqueue_generation_tasks()
    assert translate.queue_manager.agent_queue.empty()

    translate.tracker.set_current_results(
        {
            "compile": CargoResult(res_data_lint=[compile_item]),
            "clippy": CargoResult(res_data_lint=[clippy_item]),
        }
    )
    translate._enqueue_generation_tasks()
    assert not translate.queue_manager.agent_queue.empty()


def test_Translate_enqueue_generation_uses_descriptor_modes(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = CargoResultItemLint(
        tag="rustc::warning::unused_mut",
        filename="src/main.rs",
        rendered="--> src/main.rs:1:1\nwarning",
        machine_applicable=True,
    )
    clippy_item = make_item("src/lib.rs", machine_applicable=True)

    translate.tracker.set_current_results(
        {
            "compile": CargoResult(res_data_lint=[compile_item]),
            "clippy": CargoResult(res_data_lint=[clippy_item]),
        }
    )

    translate._enqueue_generation_tasks()

    first_pass = []
    while not translate.queue_manager.agent_queue.empty():
        task = translate.queue_manager.agent_queue.get_nowait()
        first_pass.append((task.source, task.mode))

    mappl_pass = []
    while not translate.queue_manager.mappl_queue.empty():
        task = translate.queue_manager.mappl_queue.get_nowait()
        mappl_pass.append((task.source, task.mode))

    assert first_pass.count(("compile", "agent")) == 2
    assert first_pass.count(("clippy", "agent")) == 0
    assert mappl_pass.count(("compile", "mappl")) == 1
    assert mappl_pass.count(("clippy", "mappl")) == 0

    translate._enqueue_generation_tasks()
    second_pass = []
    while not translate.queue_manager.agent_queue.empty():
        task = translate.queue_manager.agent_queue.get_nowait()
        second_pass.append((task.source, task.mode))

    assert second_pass.count(("compile", "agent")) == 2
    assert second_pass.count(("clippy", "agent")) == 0


def test_Translate_enqueue_generation_allows_compile_mappl_only(tmp_path: Path):
    translate = make_translate(tmp_path)
    compile_item = CargoResultItemLint(
        tag="rustc::warning::unused_mut",
        filename="src/main.rs",
        rendered="--> src/main.rs:1:1\nwarning",
        machine_applicable=True,
    )

    translate.tracker.set_current_results(
        {
            "compile": CargoResult(res_data_lint=[compile_item]),
            "clippy": CargoResult(res_data_lint=[]),
        }
    )

    translate._enqueue_generation_tasks()

    tasks = []
    while not translate.queue_manager.mappl_queue.empty():
        task = translate.queue_manager.mappl_queue.get_nowait()
        tasks.append((task.source, task.mode))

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

    refreshed = translate._refresh_state_from_main()

    assert calls == {"compile": 1, "clippy": 1}
    compile_result = refreshed.get("compile")
    clippy_result = refreshed.get("clippy")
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
    translate.tracker.set_current_results({"clippy": CargoResult(res_data_lint=[item])})

    baseline = {"compile": CargoResult(res_data_lint=[])}
    assert translate._dispatch_task(task, baseline) is False
