from __future__ import annotations

from idm_agent.participants import (
    create_cando2_local_participant,
    create_clippy_participant,
    create_compile_participant,
    create_run_tests_script_participant,
    create_testinfra_participant,
    init_stage_participants,
)
from idm_agent.representation import CargoResult


def test_create_compile_participant():
    participant = create_compile_participant(release=True, timeout=30.0)

    assert participant.name == "compile"
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("mappl", "agent")
    assert participant.result_type == "cargo"
    assert participant.result_key == "compile_lints_success"


def test_create_clippy_participant():
    participant = create_clippy_participant(lint_to_group_dct={}, timeout=30.0)

    assert participant.name == "clippy"
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("mappl", "agent")
    assert participant.result_type == "cargo"
    assert participant.result_key == "clippy_lints_success"


def test_create_run_tests_script_participant():
    participant = create_run_tests_script_participant(timeout=30.0)

    assert participant.name == "run_tests_script"
    assert participant.schedulable is False
    assert participant.enqueue_modes == ()
    assert participant.result_type == "tests"
    assert participant.result_key == "tests_success"


def test_create_cando2_local_participant():
    participant = create_cando2_local_participant(timeout=30.0)

    assert participant.name == "cando2_local"
    assert participant.schedulable is False
    assert participant.enqueue_modes == ()
    assert participant.result_type == "tests"
    assert participant.result_key == "tests_success"


def test_init_stage_participants_all_enabled():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=[],
    )

    assert "compile" in participants
    assert "clippy" in participants
    assert "testinfra" not in participants


def test_init_stage_participants_disables_clippy():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=["clippy"],
    )

    assert "compile" in participants
    assert "clippy" not in participants


def test_init_stage_participants_disables_multiple():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=["compile", "clippy"],
    )

    assert "compile" not in participants
    assert "clippy" not in participants


def test_tool_spec_fn_compile():
    participant = create_compile_participant(release=True, timeout=30.0)

    assert participant.tool_spec_fn is not None
    assert participant.tool_name == "compile_tools"
    assert participant.tool_spec_fn(["file"]) == {
        "release": True,
        "timeout": 30.0,
        "filter_keys": ["file"],
    }


def test_tool_spec_fn_clippy():
    lint_to_group_dct = {"lint1": "group1"}
    participant = create_clippy_participant(
        lint_to_group_dct=lint_to_group_dct, timeout=45.0
    )

    assert participant.tool_spec_fn is not None
    assert participant.tool_name == "clippy_tools"
    assert participant.tool_spec_fn(["file"]) == {
        "lint_to_group_dct": lint_to_group_dct,
        "timeout": 45.0,
        "filter_keys": ["file"],
    }


def test_tool_spec_fn_run_tests_script():
    participant = create_run_tests_script_participant(timeout=60.0)

    assert participant.tool_spec_fn is not None
    assert participant.tool_spec_fn(["ignored"]) == {"timeout": 60.0}


def test_tool_spec_fn_testinfra():
    participant = create_testinfra_participant(timeout=60.0)

    assert participant.tool_spec_fn is not None
    assert participant.tool_spec_fn(["ignored"]) == {
        "timeout": 60.0,
        "test_package": None,
        "root": None,
    }


def test_stage_participant_post_process_compile():
    participant = create_compile_participant(release=True, timeout=30.0)

    result = CargoResult(res_data_lint=[])
    participant.post_process(result)

    assert isinstance(result, CargoResult)


def test_stage_participant_post_process_clippy():
    participant = create_clippy_participant(lint_to_group_dct={}, timeout=30.0)

    result = CargoResult(res_data_lint=[])
    participant.post_process(result)

    assert isinstance(result, CargoResult)


def test_stage_participant_post_process_run_tests_script():
    participant = create_run_tests_script_participant(timeout=30.0)

    result = CargoResult(res_data_lint=[])
    participant.post_process(result)


def test_stage_participant_post_process_testinfra():
    participant = create_testinfra_participant(timeout=30.0)

    result = CargoResult(res_data_lint=[])
    participant.post_process(result)


def test_stage_participant_should_exit_early_clippy():
    participant = create_clippy_participant(lint_to_group_dct={}, timeout=30.0)

    successful_result = CargoResult(res_data_lint=[])
    assert participant.should_exit_early(successful_result) is True


def test_stage_participant_should_exit_early_compile():
    participant = create_compile_participant(release=True, timeout=30.0)

    result = CargoResult(res_data_lint=[])
    assert participant.should_exit_early(result) is False
