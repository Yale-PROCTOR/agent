from __future__ import annotations

from agent.compile import Compile
from agent.participants import (
    create_clippy_participant,
    create_compile_participant,
    create_tests_participant,
    init_stage_participants,
)
from agent.representation import CargoResult


class DummyCompile:
    def run_compile(self, fix: bool = False):
        return CargoResult(res_data_lint=[]), ""


class DummyClippy:
    def run_clippy(self, fix: bool = False):
        return CargoResult(res_data_lint=[]), ""

    def rustup_add_clippy(self):
        pass


class DummyTests:
    def run_tests(self):
        return CargoResult(res_data_lint=[]), ""


def test_create_compile_participant():
    compile = DummyCompile()
    participant = create_compile_participant(compile)  # type: ignore[invalid-argument-type]

    assert participant.name == "compile"
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("auto_mappl", "agent")
    assert participant.result_type == "cargo"


def test_create_clippy_participant():
    clippy = DummyClippy()
    participant = create_clippy_participant(clippy)  # type: ignore[invalid-argument-type]

    assert participant.name == "clippy"
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("auto_mappl", "agent")
    assert participant.result_type == "cargo"


def test_create_tests_participant():
    tests = DummyTests()
    participant = create_tests_participant(tests)

    assert participant.name == "tests"
    assert participant.schedulable is False
    assert participant.enqueue_modes == ()
    assert participant.result_type == "tests"


def test_init_stage_participants_all_enabled():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
    )

    assert "compile" in participants
    assert "clippy" in participants
    assert "tests" in participants


def test_init_stage_participants_disables_tests():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=["tests"],
    )

    assert "compile" in participants
    assert "clippy" in participants
    assert "tests" not in participants


def test_init_stage_participants_disables_multiple():
    participants = init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=["tests", "clippy"],
    )

    assert "compile" in participants
    assert "clippy" not in participants
    assert "tests" not in participants


def test_stage_participant_setup():
    compile = DummyCompile()
    participant = create_compile_participant(compile)  # type: ignore[invalid-argument-type]

    result, err = participant.setup()

    assert err == ""
    assert isinstance(result, CargoResult)


def test_tool_spec_fn():
    compile_real = Compile(release=True, timeout=30.0)

    p_real = create_compile_participant(compile_real, release=True, timeout=30.0)

    assert p_real.tool_spec_fn is not None
    assert p_real.tool_name == "compile_tools"
    assert p_real.tool_spec_fn(["file"]) == {
        "release": True,
        "timeout": 30.0,
        "filter_keys": ["file"],
    }
