from __future__ import annotations

from agent.clippy import Clippy
from agent.compile import Compile
from agent.participants import (
    create_clippy_participant,
    create_compile_participant,
    create_tests_participant,
    init_stage_participants,
)
from agent.representation import CargoResult, TestsResult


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
        return TestsResult(), ""


def test_create_compile_participant():
    compile = Compile(release=True, timeout=1.0)
    participant = create_compile_participant(compile)

    assert participant.name == "compile"
    assert participant.enabled is True
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("auto_mappl", "agent")


def test_create_clippy_participant():
    clippy = Clippy(lint_to_group_dct={}, timeout=1.0)
    participant = create_clippy_participant(clippy)

    assert participant.name == "clippy"
    assert participant.enabled is True
    assert participant.schedulable is True
    assert participant.enqueue_modes == ("auto_mappl", "agent")


def test_create_tests_participant():
    tests = DummyTests()
    participant = create_tests_participant(tests)

    assert participant.name == "tests"
    assert participant.enabled is True
    assert participant.schedulable is False
    assert participant.enqueue_modes == ()


def test_init_stage_participants_all_enabled():
    compile = DummyCompile()
    clippy = DummyClippy()
    tests = DummyTests()

    participants = init_stage_participants(compile, clippy, tests)

    assert "compile" in participants
    assert "clippy" in participants
    assert "tests" in participants

    assert participants["compile"].enabled is True
    assert participants["clippy"].enabled is True
    assert participants["tests"].enabled is True


def test_init_stage_participants_disables_tests():
    compile = DummyCompile()
    clippy = DummyClippy()
    tests = DummyTests()

    participants = init_stage_participants(
        compile, clippy, tests, disabled_names=["tests"]
    )

    assert participants["compile"].enabled is True
    assert participants["clippy"].enabled is True
    assert participants["tests"].enabled is False


def test_init_stage_participants_disables_multiple():
    compile = DummyCompile()
    clippy = DummyClippy()
    tests = DummyTests()

    participants = init_stage_participants(
        compile, clippy, tests, disabled_names=["tests", "clippy"]
    )

    assert participants["compile"].enabled is True
    assert participants["clippy"].enabled is False
    assert participants["tests"].enabled is False


def test_stage_participant_setup():
    compile = DummyCompile()
    participant = create_compile_participant(compile)

    result, err = participant.setup()

    assert err == ""
    assert isinstance(result, CargoResult)


def test_stage_participant_refresh():
    compile = DummyCompile()
    participant = create_compile_participant(compile)

    result, err = participant.refresh(fix=False)

    assert err == ""
    assert isinstance(result, CargoResult)


def test_stage_participant_check():
    compile = DummyCompile()
    participant = create_compile_participant(compile)

    result, err = participant.check(use_fix=False)

    assert err == ""
    assert isinstance(result, CargoResult)
