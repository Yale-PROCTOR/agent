from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from idm_agent import testinfra
from idm_agent.base_agent import BaseAgent
from idm_agent.config import PARTICIPANTS, RunConfig
from idm_agent.participants import create_testinfra_participant, init_stage_participants
from idm_agent.representation import ImmutableTestsResult, TestsResultItem
from idm_agent.testinfra import (
    MAX_FAILING_SHOWN,
    TESTINFRA_TOOLS,
    ProcessOutput,
    Testinfra,
    TestinfraAction,
    TestinfraExecutor,
    TestinfraObservation,
    default_testinfra_root,
    parse_evaluation,
)


def evaluation(**overrides: Any) -> dict[str, Any]:
    passed = overrides.get("passed", True)
    payload: dict[str, Any] = {
        "status": "ok" if passed else "failed",
        "passed": True,
        "tests_count": 4,
        "successes_count": 4,
        "failures_count": 0,
        "errors_count": 0,
        "skipped_count": 0,
        "summary": "",
        "compiler_errors": [],
        "execution_error": "",
        "failing_testcases": [],
        "coverage_percent": None,
        "coverage_summary": None,
        "warnings": [],
    }
    payload.update(overrides)
    return payload


class FakeRunner:
    def __init__(self, output: ProcessOutput) -> None:
        self.output = output
        self.calls: list[tuple[list[str], float]] = []

    def __call__(self, cmd: list[str], timeout: float) -> ProcessOutput:
        self.calls.append((cmd, timeout))
        return self.output


@pytest.fixture
def root(tmp_path: Path) -> Path:
    path = tmp_path / "testinfra"
    path.mkdir()
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    return path


def install_runner(
    monkeypatch: pytest.MonkeyPatch, stdout: str = "", **kwargs: Any
) -> FakeRunner:
    runner = FakeRunner(ProcessOutput(returncode=0, stdout=stdout, stderr="", **kwargs))
    monkeypatch.setattr(testinfra, "run_process", runner)
    return runner


def test_parse_evaluation_counts() -> None:
    item = parse_evaluation(
        evaluation(
            passed=False,
            tests_count=5,
            successes_count=2,
            failures_count=2,
            errors_count=1,
            skipped_count=1,
        )
    )

    assert item == TestsResultItem(
        tests=5, successes=2, failures=2, errors=1, skipped=1
    )
    assert item.incorrect_testcases is None


def test_parse_evaluation_keeps_failing_testcases() -> None:
    failing = [{"name": "vec_1", "message": "mismatch", "stdout": "x"}]

    item = parse_evaluation(
        evaluation(passed=False, failures_count=1, failing_testcases=failing)
    )

    assert item.incorrect_testcases == failing


def test_a_build_failure_is_one_error_with_the_diagnostics() -> None:
    item = parse_evaluation(
        evaluation(
            status="build_failed",
            passed=False,
            tests_count=0,
            successes_count=0,
            compiler_errors=["E0432 unresolved import", "E0425 unknown name"],
            execution_error="cargo build failed",
        )
    )

    assert item.errors == 1
    assert item.incorrect_testcases == [
        {"name": "build", "failure": "E0432 unresolved import\nE0425 unknown name"},
    ]


def test_a_harness_error_is_one_error_with_its_reason() -> None:
    item = parse_evaluation(
        evaluation(
            status="harness_error",
            passed=False,
            tests_count=0,
            successes_count=0,
            execution_error="test_vectors/ is missing",
        )
    )

    assert item.errors == 1
    assert item.incorrect_testcases == [
        {"name": "harness", "failure": "test_vectors/ is missing"}
    ]


def test_no_tests_is_an_error_not_a_green_run() -> None:
    item = parse_evaluation(
        evaluation(status="no_tests", passed=False, tests_count=0, successes_count=0)
    )

    assert item.tests == 0
    assert item.errors == 1
    assert item.incorrect_testcases is not None
    assert item.incorrect_testcases[0]["name"] == "no_tests"
    assert not ImmutableTestsResult(res_data=item).is_successful(
        ImmutableTestsResult(res_data=TestsResultItem(tests=4, successes=4))
    )


def test_a_failed_run_keeps_the_counts_of_testinfra() -> None:
    item = parse_evaluation(
        evaluation(status="failed", passed=False, successes_count=3, failures_count=1)
    )

    assert (item.successes, item.failures, item.errors) == (3, 1, 0)


def test_the_warnings_are_kept() -> None:
    item = parse_evaluation(
        evaluation(warnings=["test_vector_quality_gate: 1 vector is weak"])
    )

    assert item.warnings == ["test_vector_quality_gate: 1 vector is weak"]


def test_an_unknown_status_is_refused() -> None:
    with pytest.raises(ValueError, match="status"):
        parse_evaluation(evaluation(status="exploded"))


def test_an_evaluation_without_status_is_reported_as_an_old_testinfra(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    payload = evaluation()
    del payload["status"]
    install_runner(monkeypatch, json.dumps(payload))

    result, error = Testinfra(timeout=1, root=root).run_tests(cwd=project)

    assert "status" in error
    assert result.res_data == TestsResultItem()


def test_default_root_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROCTOR_TESTINFRA_ROOT", " /some/where ")

    assert default_testinfra_root() == Path("/some/where")


def test_default_root_falls_back_to_the_resource(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROCTOR_TESTINFRA_ROOT", raising=False)

    assert default_testinfra_root().parts[-3:] == (
        "src",
        "resources",
        "test_infrastructure",
    )


def test_run_tests_builds_the_command(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path, tmp_path: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))
    package = tmp_path / "tests_pkg"

    result, error = Testinfra(timeout=42, test_vectors=package, root=root).run_tests(
        cwd=project
    )

    assert error == ""
    assert isinstance(result, ImmutableTestsResult)
    assert result.res_data.tests == 4
    assert result.res_data.successes == 4
    assert runner.calls == [
        (
            [
                "uv",
                "run",
                "--directory",
                str(root.resolve()),
                "testinfra",
                "run",
                "--project-dir",
                str(project.resolve()),
                "--json",
                "--test-vectors",
                str(package.resolve()),
            ],
            42,
        )
    ]


def test_evaluate_returns_the_raw_evaluation(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    payload = evaluation(failing_testcases=[{"name": "1", "message": "m"}])
    install_runner(monkeypatch, json.dumps(payload))

    result, error = Testinfra(timeout=1, root=root).evaluate(cwd=project)

    assert error == ""
    assert result == payload


def test_evaluate_reports_why_there_is_no_evaluation(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    install_runner(monkeypatch, "not json")

    result, error = Testinfra(timeout=1, root=root).evaluate(cwd=project)

    assert result is None
    assert "no JSON" in error


def test_the_command_can_be_prefixed(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))

    Testinfra(timeout=1, root=root, command_prefix=["apptainer", "exec"]).run_tests(
        cwd=project
    )

    assert runner.calls[0][0][:4] == ["apptainer", "exec", "uv", "run"]


def test_run_tests_without_no_test_vectors_omits_vectors(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))

    Testinfra(timeout=1, root=root).run_tests(cwd=project)

    assert "--test-vectors" not in runner.calls[0][0]


def test_run_tests_defaults_to_the_current_directory(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))
    monkeypatch.chdir(project)

    Testinfra(timeout=1, root=root).run_tests()

    cmd = runner.calls[0][0]
    assert cmd[cmd.index("--project-dir") + 1] == str(project.resolve())


def test_explicit_timeout_overrides_the_default(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))

    Testinfra(timeout=1, root=root).run_tests(timeout=9, cwd=project)

    assert runner.calls[0][1] == 9


def test_failing_run_is_parsed_despite_the_exit_status(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    payload = evaluation(
        passed=False, tests_count=2, successes_count=1, failures_count=1
    )
    monkeypatch.setattr(
        testinfra,
        "run_process",
        FakeRunner(ProcessOutput(returncode=1, stdout=json.dumps(payload), stderr="")),
    )

    result, error = Testinfra(timeout=1, root=root).run_tests(cwd=project)

    assert error == ""
    assert result.res_data.failures == 1
    assert not result.is_successful()


def test_json_is_found_after_log_lines(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    stdout = f"warning: something\nbuilding...\n{json.dumps(evaluation())}\n"
    install_runner(monkeypatch, stdout)

    result, error = Testinfra(timeout=1, root=root).run_tests(cwd=project)

    assert error == ""
    assert result.res_data.tests == 4


def test_timeout_is_reported_as_an_error(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    install_runner(monkeypatch, timed_out=True)

    result, error = Testinfra(timeout=7, root=root).run_tests(cwd=project)

    assert "timed out after 7" in error
    assert result.res_data == TestsResultItem()


def test_output_without_json_is_an_error(
    monkeypatch: pytest.MonkeyPatch, root: Path, project: Path
) -> None:
    monkeypatch.setattr(
        testinfra,
        "run_process",
        FakeRunner(ProcessOutput(returncode=2, stdout="boom", stderr="trace")),
    )

    result, error = Testinfra(timeout=1, root=root).run_tests(cwd=project)

    assert "exit status 2" in error
    assert "boom" in error
    assert "trace" in error
    assert result.res_data == TestsResultItem()


def test_missing_root_is_an_error_without_running(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, project: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))

    result, error = Testinfra(timeout=1, root=tmp_path / "nope").run_tests(cwd=project)

    assert "not found" in error
    assert result.res_data == TestsResultItem()
    assert runner.calls == []


def test_missing_project_is_an_error_without_running(
    monkeypatch: pytest.MonkeyPatch, root: Path, tmp_path: Path
) -> None:
    runner = install_runner(monkeypatch, json.dumps(evaluation()))

    _, error = Testinfra(timeout=1, root=root).run_tests(cwd=tmp_path / "nope")

    assert "not found" in error
    assert runner.calls == []


def test_run_process_captures_output() -> None:
    out = testinfra.run_process(
        [
            sys.executable,
            "-c",
            "import sys; print('out'); print('err', file=sys.stderr)",
        ],
        timeout=30,
    )

    assert out.returncode == 0
    assert out.stdout.strip() == "out"
    assert out.stderr.strip() == "err"
    assert out.timed_out is False


def test_run_process_kills_the_process_group_on_timeout(tmp_path: Path) -> None:
    marker = tmp_path / "grandchild_survived"
    script = (
        "import subprocess, sys, time\n"
        "subprocess.Popen([sys.executable, '-c', "
        f"\"import time, pathlib; time.sleep(2); pathlib.Path(r'{marker}').touch()\""
        "])\n"
        "time.sleep(60)\n"
    )

    start = time.monotonic()
    out = testinfra.run_process([sys.executable, "-c", script], timeout=0.5)
    time.sleep(2.5)

    assert out.timed_out is True
    assert time.monotonic() - start < 20
    assert not marker.exists()


def test_executor_returns_an_observation(
    monkeypatch: pytest.MonkeyPatch, root: Path
) -> None:
    result = ImmutableTestsResult(res_data=TestsResultItem(tests=3, successes=3))
    monkeypatch.setattr(Testinfra, "run_tests", lambda self, **kw: (result, ""))
    executor = TestinfraExecutor(timeout=5, test_vectors=None, root=root)

    observation = executor(TestinfraAction())

    assert observation.result == result
    assert observation.error == ""
    assert observation.is_error is False
    assert '"tests": 3' in observation.to_llm_content[0].text


def failing_result(count: int) -> ImmutableTestsResult:
    failing = [{"name": f"vec_{i}", "message": "mismatch"} for i in range(count)]
    return ImmutableTestsResult(
        res_data=TestsResultItem(
            tests=count, failures=count, incorrect_testcases=failing
        )
    )


def test_the_agent_sees_a_bounded_number_of_failing_testcases() -> None:
    count = MAX_FAILING_SHOWN + 5
    observation = TestinfraObservation(result=failing_result(count))

    shown = json.loads(observation.to_llm_content[0].text)

    assert shown["failures"] == count
    assert len(shown["incorrect_testcases"]) == MAX_FAILING_SHOWN + 1
    assert shown["incorrect_testcases"][0]["name"] == "vec_0"
    assert "5 more" in shown["incorrect_testcases"][-1]["failure"]
    # the result itself is untouched
    assert len(observation.result.res_data.incorrect_testcases or []) == count


def test_few_failing_testcases_are_all_shown() -> None:
    observation = TestinfraObservation(result=failing_result(MAX_FAILING_SHOWN))

    shown = json.loads(observation.to_llm_content[0].text)

    assert len(shown["incorrect_testcases"]) == MAX_FAILING_SHOWN


def test_executor_flags_errors(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    empty = ImmutableTestsResult(res_data=TestsResultItem())
    monkeypatch.setattr(Testinfra, "run_tests", lambda self, **kw: (empty, "broke"))

    observation = TestinfraExecutor(timeout=5, test_vectors=None, root=root)(
        TestinfraAction()
    )

    assert observation.is_error is True
    assert observation.error == "broke"


def test_testinfra_participant(tmp_path: Path) -> None:
    participant = create_testinfra_participant(
        timeout=30.0, test_vectors=tmp_path / "pkg", root=tmp_path / "root"
    )

    assert participant.name == "testinfra"
    assert participant.schedulable is False
    assert participant.enqueue_modes == ()
    assert participant.result_type == "tests"
    assert participant.result_key == "tests_success"
    assert participant.tool_name == TESTINFRA_TOOLS
    assert participant.get_tool_spec([]) == {
        "timeout": 30.0,
        "test_vectors": tmp_path / "pkg",
        "root": tmp_path / "root",
    }


def test_testinfra_participant_runs_the_oracle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    result = ImmutableTestsResult(res_data=TestsResultItem(tests=1, successes=1))
    monkeypatch.setattr(Testinfra, "run_tests", lambda self, **kw: (result, ""))
    participant = create_testinfra_participant(timeout=1.0, test_vectors=tmp_path)

    assert participant.setup() == (result, "")
    assert participant.refresh() == (result, "")
    assert participant.check() == (result, "")


def init(**kwargs: Any) -> dict[str, Any]:
    return init_stage_participants(
        release=False,
        lint_to_group_dct={},
        tool_timeout=60.0,
        disable_participants=kwargs.pop("disable_participants", []),
        **kwargs,
    )


def test_participant_is_present_by_default() -> None:
    assert set(init()) == {"compile", "clippy", "testinfra"}


def test_participant_takes_the_test_vectors_override(tmp_path: Path) -> None:
    participants = init(test_vectors=tmp_path)

    assert set(participants) == {"compile", "clippy", "testinfra"}


def test_participant_can_be_disabled(tmp_path: Path) -> None:
    participants = init(test_vectors=tmp_path, disable_participants=["testinfra"])

    assert set(participants) == {"compile", "clippy"}


def test_legacy_participants_are_never_created(tmp_path: Path) -> None:
    participants = init(test_vectors=tmp_path)

    assert "run_tests_script" not in participants
    assert "cando2_local" not in participants


def test_available_tools() -> None:
    names = BaseAgent.available_tool_names

    assert TESTINFRA_TOOLS in names
    assert "run_tests_script_tools" not in names
    assert "cando2_local_tools" not in names


def test_legacy_participants_are_not_configurable() -> None:
    assert PARTICIPANTS == ("compile", "clippy", "testinfra")
    assert "run_tests_script" not in PARTICIPANTS
    assert "cando2_local" not in PARTICIPANTS
    assert RunConfig.default("disable_participants") == []
