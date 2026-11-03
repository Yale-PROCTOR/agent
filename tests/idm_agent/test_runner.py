from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import pytest
from git import Repo
from pydantic import ValidationError

from idm_agent import runner
from idm_agent.envelope import ContractError, StageInput
from idm_agent.representation import CargoResult, ImmutableTestsResult, TestsResultItem
from idm_agent.result import RunResult, Usage
from idm_agent.runner import (
    STAGE_ID,
    Prepared,
    build_stage_config,
    deliver_output,
    ensure_git_identity,
    execute,
    failure,
    finalize_output,
    prepare_output,
)
from idm_agent.utils import empty_directory

SECRET = "secret-key-123"

USAGE = Usage(
    calls=3,
    input_tokens=157,
    cached_input_tokens=31,
    output_tokens=33,
    reasoning_tokens=7,
    cost_usd=0.75,
    cost_entries=2,
)


def make_input(tmp_path: Path, **overrides: Any) -> StageInput:
    source = tmp_path / "in" / "rust"
    if not source.exists():
        source.mkdir(parents=True)
        (source / "Cargo.toml").write_text("[package]\nname = 'p'\n")
        (source / "src").mkdir()
        (source / "src" / "lib.rs").write_text("pub fn f() {}\n")
        (source / "proctor.toml").write_text("[project]\n")

    data: dict[str, Any] = {
        "run_id": "run-1",
        "stage_id": STAGE_ID,
        "stage_index": 4,
        "inputs": {
            "rust_project": str(source),
            "test_package": None,
        },
        "outputs": {
            "rust_project": str(tmp_path / "out" / "rust"),
            "artifacts_dir": str(tmp_path / "out" / "artifacts"),
        },
        "config": {
            "model": "org/model",
            "base_url": "http://x/v1",
            "api_key": SECRET,
        },
        "framework": {"workdir": str(tmp_path / "work")},
    }
    for key, value in overrides.items():
        if key in ("inputs", "outputs"):
            data[key] = {**data[key], **value}
        else:
            data[key] = value
    return StageInput.model_validate(data)


def tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        digest.update(str(path.relative_to(root)).encode())
        if path.is_file() and not path.is_symlink():
            digest.update(path.read_bytes())
    return digest.hexdigest()


@pytest.fixture(autouse=True)
def git_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "tester")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "tester@example.com")


class FakeCompile:
    error = ""
    calls: list[dict[str, Any]] = []

    def __init__(self, release: bool, timeout: float) -> None:
        self.release = release
        self.timeout = timeout

    def run_compile(self, **kwargs: Any):
        FakeCompile.calls.append({"release": self.release, **kwargs})
        return CargoResult(res_data_lint=[]), FakeCompile.error


class FakeTestinfra:
    result = ImmutableTestsResult(res_data=TestsResultItem(tests=4, successes=4))
    error = ""
    instances: list[FakeTestinfra] = []

    def __init__(self, timeout: float, test_vectors: Path | None, root: Path | None):
        self.test_vectors = test_vectors
        FakeTestinfra.instances.append(self)

    def run_tests(self, **kwargs: Any):
        return FakeTestinfra.result, FakeTestinfra.error


class FakeEngine:
    base_url = "http://localhost:8001/v1"

    def __init__(self) -> None:
        self.stopped = False

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    FakeCompile.error = ""
    FakeCompile.calls = []
    FakeTestinfra.instances = []
    FakeTestinfra.result = ImmutableTestsResult(
        res_data=TestsResultItem(tests=4, successes=4)
    )
    FakeTestinfra.error = ""
    state: dict[str, Any] = {
        "configs": [],
        "result": RunResult(
            initial_lints=3,
            final_lints=0,
            lints={"total": 3, "solved": 3},
            tasks={"success": 2, "dispatched": 2},
            usage=USAGE,
        ),
        "raises": None,
        "cwds": [],
    }

    def fake_run(config: Any) -> RunResult:
        state["configs"].append(config)
        state["cwds"].append(Path.cwd())
        os.chdir(config.project_dir)
        (config.project_dir / "target").mkdir(exist_ok=True)
        if state["raises"]:
            raise state["raises"]
        return state["result"]

    monkeypatch.setattr(runner.translate, "run", fake_run)
    monkeypatch.setattr(runner, "Compile", FakeCompile)
    monkeypatch.setattr(runner, "Testinfra", FakeTestinfra)
    return state


def test_build_stage_config_maps_the_envelope(tmp_path: Path) -> None:
    stage_input = make_input(
        tmp_path,
        config={"model": "org/model", "base_url": "http://x/v1", "workers": 2},
    )

    config = build_stage_config(stage_input)

    assert config.project_dir == tmp_path / "work" / "rust"
    assert config.res_dir == tmp_path / "out" / "artifacts"
    assert config.workdir == tmp_path / "work"
    assert config.model_id == "org/model"
    assert config.base_url == "http://x/v1"
    assert config.workers == 2


def test_build_stage_config_accepts_model_id(tmp_path: Path) -> None:
    stage_input = make_input(tmp_path, config={"model_id": "m"})

    assert build_stage_config(stage_input).model_id == "m"


def test_build_stage_config_does_not_inherit_the_framework_model(
    tmp_path: Path,
) -> None:
    stage_input = make_input(
        tmp_path,
        config={},
        framework={"llm": {"provider": "anthropic", "model": "claude"}},
    )

    with pytest.raises(ValidationError, match="model_id"):
        build_stage_config(stage_input)


def test_build_stage_config_rejects_unknown_keys(tmp_path: Path) -> None:
    stage_input = make_input(tmp_path, config={"model": "m", "typo_option": 1})

    with pytest.raises(ValidationError, match="typo_option"):
        build_stage_config(stage_input)


def test_build_stage_config_artifacts_default_next_to_the_output(
    tmp_path: Path,
) -> None:
    stage_input = make_input(tmp_path, outputs={"artifacts_dir": None})

    config = build_stage_config(stage_input)

    assert config.res_dir == tmp_path / "out" / "artifacts"


@pytest.mark.parametrize(
    ("section", "key"),
    [("inputs", "rust_project"), ("outputs", "rust_project")],
)
def test_build_stage_config_requires_the_projects(
    tmp_path: Path, section: str, key: str
) -> None:
    stage_input = make_input(tmp_path, **{section: {key: None}})

    with pytest.raises(ContractError, match=key):
        build_stage_config(stage_input)


def test_prepare_output_copies_without_touching_the_input(tmp_path: Path) -> None:
    source = make_input(tmp_path).inputs.rust_project
    assert source is not None
    (source / "target").mkdir()
    (source / "target" / "artifact").write_text("x")
    before = tree_digest(source)
    destination = tmp_path / "out" / "rust"

    prepared = prepare_output(source, destination)

    assert (destination / "src" / "lib.rs").read_text() == "pub fn f() {}\n"
    assert (destination / "proctor.toml").exists()
    assert not (destination / "target").exists()
    assert prepared == Prepared(had_git=False, gitignore=None)
    assert tree_digest(source) == before


def test_prepare_output_records_the_git_state(tmp_path: Path) -> None:
    source = make_input(tmp_path).inputs.rust_project
    assert source is not None
    Repo.init(source)
    (source / ".gitignore").write_bytes(b"/target\n")

    prepared = prepare_output(source, tmp_path / "out" / "rust")

    assert prepared == Prepared(had_git=True, gitignore=b"/target\n")


def test_prepare_output_accepts_an_empty_directory(tmp_path: Path) -> None:
    source = make_input(tmp_path).inputs.rust_project
    assert source is not None
    destination = tmp_path / "out" / "rust"
    destination.mkdir(parents=True)

    prepare_output(source, destination)

    assert (destination / "Cargo.toml").exists()


def test_prepare_output_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    source = make_input(tmp_path).inputs.rust_project
    assert source is not None
    destination = tmp_path / "out" / "rust"
    destination.mkdir(parents=True)
    (destination / "precious").write_text("keep")

    with pytest.raises(ContractError, match="not empty"):
        prepare_output(source, destination)

    assert [p.name for p in destination.iterdir()] == ["precious"]


def test_finalize_removes_what_the_run_created(tmp_path: Path) -> None:
    project = tmp_path / "rust"
    (project / "target").mkdir(parents=True)
    Repo.init(project)
    (project / ".gitignore").write_text("target")

    finalize_output(project, Prepared(had_git=False, gitignore=None))

    assert not (project / ".git").exists()
    assert not (project / ".gitignore").exists()
    assert not (project / "target").exists()


def test_finalize_restores_the_original_gitignore(tmp_path: Path) -> None:
    project = tmp_path / "rust"
    project.mkdir()
    Repo.init(project)
    (project / ".gitignore").write_text("overwritten")

    finalize_output(project, Prepared(had_git=False, gitignore=b"/mine\n"))

    assert (project / ".gitignore").read_bytes() == b"/mine\n"


def test_finalize_keeps_the_history_but_drops_leftover_worktrees(
    tmp_path: Path,
) -> None:
    project = tmp_path / "rust"
    project.mkdir()
    repo = Repo.init(project, initial_branch="main")
    (project / "a.rs").write_text("1")
    repo.git.add("-A")
    repo.git.commit(["-m", "first"])
    leftover = tmp_path / ".wt-leftover"
    repo.git.worktree(["add", "-b", "br-leftover", str(leftover)])
    repo.git.branch("keep-me")

    finalize_output(project, Prepared(had_git=True, gitignore=None))

    repo = Repo(project)
    assert {h.name for h in repo.heads} == {"main", "keep-me"}
    assert not leftover.exists()
    assert repo.git.worktree(["list"]).count("\n") == 0
    assert repo.head.commit.message.strip() == "first"


def test_ensure_git_identity_sets_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.delenv(f"GIT_{role}_NAME", raising=False)
        monkeypatch.delenv(f"GIT_{role}_EMAIL", raising=False)

    ensure_git_identity()

    assert os.environ["GIT_AUTHOR_NAME"]
    assert os.environ["GIT_COMMITTER_EMAIL"]


def test_ensure_git_identity_keeps_an_existing_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIT_AUTHOR_NAME", "someone")

    ensure_git_identity()

    assert os.environ["GIT_AUTHOR_NAME"] == "someone"


def test_failure_carries_the_reason() -> None:
    output = failure("x", "boom")

    assert output.status == "failure"
    assert output.stage_id == "x"
    assert output.error == "boom"


def test_execute_success(tmp_path: Path, fakes: dict[str, Any]) -> None:
    stage_input = make_input(tmp_path)
    source = stage_input.inputs.rust_project
    assert source is not None
    before = tree_digest(source)
    cwd = Path.cwd()

    output = execute(stage_input)

    assert output.error is None
    assert output.status == "success"
    assert output.stage_id == STAGE_ID
    assert output.outputs.rust_project == tmp_path / "out" / "rust"
    assert output.outputs.artifacts_dir == tmp_path / "out" / "artifacts"
    assert (tmp_path / "out" / "rust" / "src" / "lib.rs").exists()
    assert not (tmp_path / "out" / "rust" / "target").exists()
    assert not (tmp_path / "out" / "rust" / ".git").exists()
    assert tree_digest(source) == before
    assert Path.cwd() == cwd

    assert [(m.provider, m.model) for m in output.models] == [
        ("openai-compatible", "org/model")
    ]
    assert output.usage is not None
    assert output.usage.calls == 3
    assert output.usage.input_tokens == 157
    assert output.usage.cached_input_tokens == 31
    assert output.usage.output_tokens == 33
    assert output.usage.reasoning_tokens == 7
    assert output.usage.cost_usd == pytest.approx(0.75)
    assert {p.id for p in output.prompts} == {
        "system",
        "instructions",
        "conflict_resolution",
    }
    assert all(p.version >= 1 for p in output.prompts)
    assert output.metrics["changed"] is True
    assert output.metrics["early_exit"] is False
    assert output.metrics["build_ok"] is True
    assert output.metrics["initial_lints"] == 3
    assert output.metrics["final_lints"] == 0
    assert output.metrics["lints_solved"] == 3
    assert output.metrics["tasks_success"] == 2
    assert output.config_used["model_id"] == "org/model"
    assert "api_key" not in output.config_used
    assert SECRET not in json.dumps(output.config_used)
    assert len(FakeTestinfra.instances) == 1


def test_execute_runs_translate_on_the_output(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    execute(make_input(tmp_path))

    (config,) = fakes["configs"]
    assert config.project_dir == tmp_path / "work" / "rust"
    assert config.res_dir == tmp_path / "out" / "artifacts"
    assert config.workdir == tmp_path / "work"
    assert FakeCompile.calls[0]["cwd"] == tmp_path / "work" / "rust"
    assert (tmp_path / "out" / "rust" / "src" / "lib.rs").exists()
    assert not (tmp_path / "work" / "rust").exists()


def test_execute_reports_no_usage_when_no_llm_was_called(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    fakes["result"] = RunResult(early_exit=True)

    output = execute(make_input(tmp_path))

    assert output.status == "success"
    assert output.usage is None
    assert output.metrics["changed"] is False
    assert output.metrics["early_exit"] is True


@pytest.mark.parametrize(
    ("cost_entries", "expected"),
    [(0, None), (2, 0.75)],
)
def test_execute_cost_is_unknown_without_cost_entries(
    tmp_path: Path,
    fakes: dict[str, Any],
    cost_entries: int,
    expected: float | None,
) -> None:
    fakes["result"] = RunResult(
        usage=USAGE.model_copy(update={"cost_entries": cost_entries})
    )

    output = execute(make_input(tmp_path))

    assert output.usage is not None
    assert output.usage.cost_usd == expected


def test_execute_a_recorded_zero_cost_is_known(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    fakes["result"] = RunResult(
        usage=USAGE.model_copy(update={"cost_usd": 0.0, "cost_entries": 3})
    )

    output = execute(make_input(tmp_path))

    assert output.usage is not None
    assert output.usage.cost_usd == 0.0


def test_execute_reports_a_setup_error(tmp_path: Path, fakes: dict[str, Any]) -> None:
    fakes["result"] = RunResult(error="Cargo.toml does not exist")

    output = execute(make_input(tmp_path))

    assert output.status == "failure"
    assert output.error is not None
    assert "Cargo.toml does not exist" in output.error
    assert not (tmp_path / "out" / "rust" / ".git").exists()


def test_execute_fails_when_the_output_does_not_build(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    FakeCompile.error = "error: could not compile `p`"

    output = execute(make_input(tmp_path))

    assert output.status == "failure"
    assert output.error is not None
    assert "does not build" in output.error
    assert "could not compile" in output.error


def test_execute_turns_an_exception_into_a_failure(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    fakes["raises"] = RuntimeError("agent crashed")
    cwd = Path.cwd()

    output = execute(make_input(tmp_path))

    assert output.status == "failure"
    assert output.error is not None
    assert "agent crashed" in output.error
    assert not (tmp_path / "out" / "rust" / "target").exists()
    assert Path.cwd() == cwd


def test_execute_refuses_a_non_empty_output(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    destination = tmp_path / "out" / "rust"
    destination.mkdir(parents=True)
    (destination / "precious").write_text("keep")

    output = execute(make_input(tmp_path))

    assert output.status == "failure"
    assert output.error is not None
    assert "not empty" in output.error
    assert fakes["configs"] == []
    assert [p.name for p in destination.iterdir()] == ["precious"]


def test_execute_reports_a_bad_config_as_a_failure(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    output = execute(make_input(tmp_path, config={"model": "m", "typo_option": 1}))

    assert output.status == "failure"
    assert output.error is not None
    assert "typo_option" in output.error
    assert fakes["configs"] == []
    assert not (tmp_path / "out" / "rust").exists()


def test_execute_reports_tests_without_gating_on_them(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    FakeTestinfra.result = ImmutableTestsResult(
        res_data=TestsResultItem(tests=4, successes=3, failures=1)
    )
    stage_input = make_input(tmp_path)

    output = execute(stage_input)

    assert output.status == "success"
    assert FakeTestinfra.instances[0].test_vectors is None
    assert output.metrics["tests_total"] == 4
    assert output.metrics["tests_failures"] == 1
    assert output.metrics["tests_errors"] == 0
    assert output.metrics["tests_ok"] is False


def test_execute_reports_the_testinfra_warnings(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    FakeTestinfra.result = ImmutableTestsResult(
        res_data=TestsResultItem(tests=4, successes=4, warnings=["weak vectors"])
    )

    output = execute(make_input(tmp_path))

    assert output.metadata["tests_warnings"] == ["weak vectors"]


def test_execute_reports_a_testinfra_error(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    FakeTestinfra.error = "testinfra timed out"
    stage_input = make_input(tmp_path)

    output = execute(stage_input)

    assert output.status == "success"
    assert output.metrics["tests_ok"] is False
    assert output.metadata["tests_error"] == "testinfra timed out"


def test_execute_starts_and_stops_the_local_engine(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    seen: dict[str, Any] = {}

    def fake_get_local_engine(config: Any, log_dir: Path | None = None):
        seen["config"] = config
        seen["log_dir"] = log_dir
        return engine

    monkeypatch.setattr(runner, "get_local_engine", fake_get_local_engine)
    stage_input = make_input(
        tmp_path,
        config={
            "model": "org/model",
            "agent_host": "local_openai",
            "engine_args": ["--tool-call-parser", "hermes"],
        },
    )

    output = execute(stage_input)

    assert output.status == "success"
    assert engine.stopped is True
    assert seen["log_dir"] == tmp_path / "out" / "artifacts" / "engine_logs"
    (config,) = fakes["configs"]
    assert config.model_id == "hosted_vllm/org/model"
    assert config.base_url == "http://localhost:8001/v1"
    assert config.api_key == "none"
    assert [(m.provider, m.model) for m in output.models] == [("vllm", "org/model")]
    assert "api_key" not in output.config_used


def test_execute_stops_the_engine_when_the_run_fails(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = FakeEngine()
    monkeypatch.setattr(runner, "get_local_engine", lambda config, log_dir=None: engine)
    fakes["raises"] = RuntimeError("boom")
    stage_input = make_input(
        tmp_path,
        config={
            "model": "m",
            "agent_host": "local_openai",
            "engine_args": ["--tool-call-parser", "hermes"],
        },
    )

    output = execute(stage_input)

    assert output.status == "failure"
    assert engine.stopped is True


def test_execute_fails_when_the_engine_does_not_start(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "get_local_engine", lambda config, log_dir=None: None)
    stage_input = make_input(
        tmp_path,
        config={
            "model": "m",
            "agent_host": "local_openai",
            "engine_args": ["--tool-call-parser", "hermes"],
        },
    )

    output = execute(stage_input)

    assert output.status == "failure"
    assert output.error is not None
    assert "engine" in output.error
    assert fakes["configs"] == []


def test_execute_keeps_the_history_of_a_project_with_git(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    stage_input = make_input(tmp_path)
    source = stage_input.inputs.rust_project
    assert source is not None
    repo = Repo.init(source, initial_branch="main")
    repo.git.add("-A")
    repo.git.commit(["-m", "from a previous stage"])

    output = execute(stage_input)

    assert output.status == "success"
    delivered = Repo(tmp_path / "out" / "rust")
    assert delivered.head.commit.message.strip() == "from a previous stage"
    assert Repo(source).head.commit.message.strip() == "from a previous stage"


def test_the_envelope_test_package_is_not_used_as_vectors(tmp_path: Path) -> None:
    stage_input = make_input(tmp_path, inputs={"test_package": str(tmp_path / "tests")})

    assert build_stage_config(stage_input).test_vectors is None


def test_the_test_vectors_override_is_passed_to_testinfra(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    config = {"model": "m", "test_vectors": str(tmp_path / "upstream")}

    execute(make_input(tmp_path, config=config))

    assert FakeTestinfra.instances[0].test_vectors == tmp_path / "upstream"


def test_the_tests_are_not_run_when_testinfra_is_disabled(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    config = {"model": "m", "disable_participants": ["testinfra"]}

    output = execute(make_input(tmp_path, config=config))

    assert FakeTestinfra.instances == []
    assert "tests_total" not in output.metrics


def test_build_stage_config_standardizes_project_dir_to_rust(tmp_path: Path) -> None:
    stage_input = make_input(
        tmp_path, outputs={"rust_project": str(tmp_path / "out" / "custom_name")}
    )
    config = build_stage_config(stage_input)
    assert config.project_dir == tmp_path / "work" / "rust"


def test_deliver_output_filters_caches_and_preserves_tooling(tmp_path: Path) -> None:
    work = tmp_path / "work_rust"
    work.mkdir(parents=True)
    (work / "src").mkdir()
    (work / "src" / "lib.rs").write_text("pub fn f() {}")
    (work / "target").mkdir()
    (work / "target" / "artifact").write_text("bin")
    (work / ".venv").mkdir()
    (work / ".venv" / "pyvenv.cfg").write_text("cfg")
    (work / "__pycache__").mkdir()
    (work / "__pycache__" / "mod.cpython-313.pyc").write_bytes(b"pyc")
    (work / ".scripts").mkdir()
    (work / ".scripts" / "gen.py").write_text("print('gen')")

    dest = tmp_path / "out_rust"
    dest.mkdir()

    deliver_output(work, dest, Prepared(had_git=False, gitignore=None))

    assert (dest / "src" / "lib.rs").exists()
    assert (dest / ".scripts" / "gen.py").exists()
    assert not (dest / "target").exists()
    assert not (dest / ".venv").exists()
    assert not (dest / "__pycache__").exists()


def test_empty_directory_preserves_specified_subpaths(tmp_path: Path) -> None:
    root = tmp_path / "work"
    (root / "rust").mkdir(parents=True)
    (root / "rust" / "file.rs").write_text("code")
    (root / "artifacts").mkdir(parents=True)
    (root / "artifacts" / "log.txt").write_text("log")
    (root / "nested" / "out").mkdir(parents=True)
    (root / "nested" / "out" / "file.txt").write_text("nested")
    (root / "nested" / "junk").mkdir()
    (root / "junk.txt").write_text("junk")

    empty_directory(
        root,
        preserve=[root / "artifacts", root / "nested" / "out"],
    )

    assert not (root / "rust").exists()
    assert not (root / "junk.txt").exists()
    assert not (root / "nested" / "junk").exists()
    assert (root / "artifacts" / "log.txt").exists()
    assert (root / "nested" / "out" / "file.txt").exists()


def test_execute_preserves_artifacts_inside_workdir(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    artifacts = tmp_path / "work" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "run.log").write_text("telemetry")
    stage_input = make_input(tmp_path, outputs={"artifacts_dir": str(artifacts)})

    output = execute(stage_input)

    assert output.status == "success"
    assert (artifacts / "run.log").read_text() == "telemetry"
