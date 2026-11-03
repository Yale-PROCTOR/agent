from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from idm_agent import main as agent_main
from idm_agent.main import Tests, get_parser, oracle_args

PAYLOAD = {"passed": True, "tests_count": 2, "successes_count": 2}


class FakeTestinfra:
    payload: dict[str, Any] | None = PAYLOAD
    error = ""
    instances: list[FakeTestinfra] = []

    def __init__(self, timeout: float, **kwargs: Any) -> None:
        self.timeout = timeout
        self.kwargs = kwargs
        FakeTestinfra.instances.append(self)

    def evaluate(self, **kwargs: Any):
        self.evaluate_kwargs = kwargs
        return FakeTestinfra.payload, FakeTestinfra.error


@pytest.fixture(autouse=True)
def fake_testinfra(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeTestinfra.payload = PAYLOAD
    FakeTestinfra.error = ""
    FakeTestinfra.instances = []
    monkeypatch.setattr(agent_main, "Testinfra", FakeTestinfra)


def test_tests_write_the_evaluation(tmp_path: Path) -> None:
    Tests.run_single(tmp_path)

    written = json.loads((tmp_path / "results" / "tests.json").read_text())
    assert written == PAYLOAD
    assert not (tmp_path / "results" / "tests.xml").exists()


def test_tests_evaluate_the_project(tmp_path: Path) -> None:
    Tests.run_single(tmp_path)

    (oracle,) = FakeTestinfra.instances
    assert oracle.evaluate_kwargs == {"cwd": tmp_path}
    assert oracle.timeout == agent_main.TESTS_TIMEOUT_SEC


def test_tests_forward_the_apptainer_command_and_the_oracle_options(
    tmp_path: Path,
) -> None:
    Tests.run_single(
        tmp_path,
        ["apptainer", "exec"],
        test_vectors=tmp_path / "pkg",
        testinfra_root=tmp_path / "root",
    )

    (oracle,) = FakeTestinfra.instances
    assert oracle.kwargs == {
        "test_vectors": tmp_path / "pkg",
        "root": tmp_path / "root",
        "command_prefix": ["apptainer", "exec"],
    }


def test_a_failed_evaluation_is_logged_and_writes_nothing(tmp_path: Path) -> None:
    FakeTestinfra.payload = None
    FakeTestinfra.error = "testinfra timed out"

    with patch.object(agent_main.logger, "error") as log_error:
        Tests.run_single(tmp_path)

    assert not (tmp_path / "results" / "tests.json").exists()
    assert "testinfra timed out" in log_error.call_args.args[0]


def test_tests_run_every_project(tmp_path: Path) -> None:
    projects = [tmp_path / "a", tmp_path / "b"]
    for project in projects:
        project.mkdir()

    Tests.run(projects)

    assert all((p / "results" / "tests.json").exists() for p in projects)


@pytest.mark.parametrize("mode", ["tests", "translation"])
def test_the_commands_take_the_oracle_options(mode: str) -> None:
    extra = ["--model_id", "m", "--agent_host", "remote_openai"]
    args, _ = get_parser().parse_known_args(
        [
            mode,
            "p",
            *(extra if mode == "translation" else []),
            "--test_vectors",
            "/pkg",
            "--testinfra_root",
            "/root",
        ]
    )

    assert args.test_vectors == Path("/pkg")
    assert args.testinfra_root == Path("/root")


def test_the_oracle_options_default_to_none() -> None:
    args, _ = get_parser().parse_known_args(["tests", "p"])

    assert args.test_vectors is None
    assert args.testinfra_root is None


def test_oracle_args_are_forwarded_to_translate() -> None:
    args = Namespace(test_vectors=Path("/pkg"), testinfra_root=Path("/root"))

    assert oracle_args(args) == [
        "--test_vectors",
        "/pkg",
        "--testinfra_root",
        "/root",
    ]
    assert oracle_args(Namespace(test_vectors=None, testinfra_root=None)) == []


@pytest.mark.parametrize("mode", ["tests", "unsafety", "idiomaticity", "clippy_fix"])
def test_every_mode_accepts_the_apptainer_options(mode: str) -> None:
    args, _ = get_parser().parse_known_args(
        [mode, "p", "--in_apptainer", "--apptainer_common_dir", "/common"]
    )

    assert args.in_apptainer is True
    assert args.apptainer_common_dir == Path("/common")


def test_the_apptainer_is_optional_in_every_mode() -> None:
    args, _ = get_parser().parse_known_args(["tests", "p"])

    assert args.in_apptainer is False
    assert args.apptainer_common_dir is None


def test_main_runs_the_tests_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr(Tests, "run", lambda *args: calls.append(args))
    monkeypatch.setattr(
        "sys.argv",
        ["idm-main", "tests", str(tmp_path), "--test_vectors", "/pkg"],
    )

    agent_main.main()

    ((project_dirs, apptainer_cmd, test_vectors, testinfra_root),) = calls
    assert project_dirs == [tmp_path]
    assert apptainer_cmd == []
    assert test_vectors == Path("/pkg")
    assert testinfra_root is None


def test_translation_run_creates_work_out_artifacts_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "src_proj"
    source.mkdir()
    (source / "Cargo.toml").write_text("[package]\nname = 'p'\n")
    (source / "lib.rs").write_text("pub fn f() {}\n")

    monkeypatch.setattr(
        agent_main.Translation, "run_single", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(agent_main.Unsafety, "run_single", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        agent_main.Idiomaticity, "run_single", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(agent_main.Tests, "run_single", lambda *args, **kwargs: None)

    args = Namespace(
        mode="translation",
        source_project_dirs=[source],
        postfix="_test",
        model_id="org/model",
        agent_host="remote_openai",
        test_vectors=None,
        testinfra_root=None,
    )

    agent_main.Translation.run(args, [], [])

    dest_root = tmp_path / "src_proj_org--model_test"
    assert (dest_root / "out" / "rust" / "lib.rs").exists()
    assert (dest_root / "artifacts" / "idiomaticity.log").exists()
    assert not (dest_root / "work" / "rust").exists()
