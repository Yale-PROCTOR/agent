from agent.representation import CargoResult, CargoResultItemLint
from agent.task_builder import build_tasks_from_result, get_filter_keys


def make_item(*, machine_applicable: bool, filename: str) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename=filename,
        rendered=f"--> {filename}:1:1\nwarning",
        machine_applicable=machine_applicable,
    )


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
