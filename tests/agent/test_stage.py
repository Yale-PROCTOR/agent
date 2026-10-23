from __future__ import annotations

import json
import os
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

from agent import runner, stage
from agent.envelope import StageInput, StageOutput
from agent.representation import CargoResult
from agent.result import RunResult, Usage
from agent.runner import LOG_NAME, STAGE_ID
from agent.stage import main, run_stage

ROOT = Path(__file__).resolve().parents[2]


def write_input(tmp_path: Path, **overrides: Any) -> Path:
    source = tmp_path / "in" / "rust"
    source.mkdir(parents=True, exist_ok=True)
    (source / "Cargo.toml").write_text("[package]\nname = 'p'\n")
    (source / "lib.rs").write_text("pub fn f() {}\n")

    data: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "run-1",
        "stage_id": STAGE_ID,
        "stage_index": 4,
        "inputs": {"rust_project": str(source)},
        "outputs": {
            "rust_project": str(tmp_path / "out" / "rust"),
            "artifacts_dir": str(tmp_path / "out" / "artifacts"),
        },
        "config": {"model": "org/model", "base_url": "http://x/v1", "api_key": "k"},
        "framework": {"workdir": str(tmp_path / "work")},
    }
    data.update(overrides)
    path = tmp_path / "stage_input.json"
    path.write_text(json.dumps(data))
    return path


def success(**kwargs: Any) -> StageOutput:
    return StageOutput(status="success", stage_id=STAGE_ID, **kwargs)


def patch_execute(monkeypatch: pytest.MonkeyPatch, fn: Any) -> list[StageInput]:
    seen: list[StageInput] = []

    def fake(stage_input: StageInput) -> StageOutput:
        seen.append(stage_input)
        return fn(stage_input)

    monkeypatch.setattr(stage, "execute", fake)
    return seen


def test_main_writes_the_output_and_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    output_path = tmp_path / "stage_output.json"
    seen = patch_execute(monkeypatch, lambda _: success(metrics={"changed": True}))

    code = main(["--input", str(input_path), "--output", str(output_path)])

    assert code == 0
    assert seen[0].stage_id == STAGE_ID
    written = StageOutput.read(output_path)
    assert written.status == "success"
    assert written.metrics == {"changed": True}


def test_main_returns_one_and_writes_a_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    output_path = tmp_path / "stage_output.json"
    patch_execute(monkeypatch, lambda _: runner.failure(STAGE_ID, "boom"))

    code = main(["--input", str(input_path), "--output", str(output_path)])

    assert code == 1
    written = StageOutput.read(output_path)
    assert written.status == "failure"
    assert written.error == "boom"


def test_a_copy_of_the_output_is_kept_with_the_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    output_path = tmp_path / "stage_output.json"
    patch_execute(monkeypatch, lambda _: success(metrics={"x": 1}))

    run_stage(input_path, output_path)

    copy = tmp_path / "out" / "artifacts" / "stage_output.json"
    assert copy.read_text() == output_path.read_text()


def test_a_missing_input_is_a_failure_envelope(tmp_path: Path) -> None:
    output_path = tmp_path / "stage_output.json"

    code = run_stage(tmp_path / "nope.json", output_path)

    assert code == 1
    written = StageOutput.read(output_path)
    assert written.status == "failure"
    assert written.stage_id == STAGE_ID
    assert written.error is not None
    assert "does not exist" in written.error


def test_an_invalid_input_is_a_failure_envelope(tmp_path: Path) -> None:
    bad = tmp_path / "stage_input.json"
    bad.write_text('{"run_id": "r"}')
    output_path = tmp_path / "stage_output.json"

    code = run_stage(bad, output_path)

    assert code == 1
    assert StageOutput.read(output_path).status == "failure"


def test_an_input_without_an_output_dir_still_gets_an_envelope(
    tmp_path: Path,
) -> None:
    input_path = write_input(
        tmp_path, outputs={"rust_project": None, "artifacts_dir": None}
    )
    output_path = tmp_path / "stage_output.json"

    code = run_stage(input_path, output_path)

    assert code == 1
    written = StageOutput.read(output_path)
    assert written.error is not None
    assert "outputs.rust_project" in written.error
    assert not (tmp_path / "out").exists()


def test_an_exception_in_the_run_is_a_failure_envelope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    output_path = tmp_path / "stage_output.json"

    def explode(_: StageInput) -> StageOutput:
        raise RuntimeError("unexpected")

    patch_execute(monkeypatch, explode)

    code = run_stage(input_path, output_path)

    assert code == 1
    written = StageOutput.read(output_path)
    assert written.error is not None
    assert "RuntimeError: unexpected" in written.error
    assert (tmp_path / "out" / "artifacts" / "stage_output.json").exists()


def test_relative_paths_are_resolved_before_the_run_changes_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_input(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    def wander(_: StageInput) -> StageOutput:
        os.chdir(elsewhere)
        return success()

    patch_execute(monkeypatch, wander)
    monkeypatch.chdir(tmp_path)

    code = run_stage(Path("stage_input.json"), Path("result.json"))

    assert code == 0
    assert (tmp_path / "result.json").exists()
    assert not (elsewhere / "result.json").exists()


def test_the_run_is_logged_to_the_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)

    def noisy(_: StageInput) -> StageOutput:
        print("from stdout")
        print("from stderr", file=sys.stderr)
        os.write(2, b"from a subprocess\n")
        return success()

    patch_execute(monkeypatch, noisy)

    run_stage(input_path, tmp_path / "stage_output.json")

    log = (tmp_path / "out" / "artifacts" / LOG_NAME).read_text()
    assert "from stdout" in log
    assert "from stderr" in log
    assert "from a subprocess" in log


def test_the_streams_are_restored_after_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    patch_execute(monkeypatch, lambda _: success())
    before = sys.stdout, sys.stderr

    run_stage(input_path, tmp_path / "stage_output.json")

    assert (sys.stdout, sys.stderr) == before


class FakeCompile:
    def __init__(self, release: bool, timeout: float) -> None:
        pass

    def run_compile(self, **kwargs: Any):
        return CargoResult(res_data_lint=[]), ""


def test_the_whole_stage_with_the_heavy_parts_faked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_path = write_input(tmp_path)
    output_path = tmp_path / "stage_output.json"

    def fake_run(config: Any) -> RunResult:
        print("translating")
        return RunResult(
            initial_lints=1,
            final_lints=0,
            tasks={"success": 1},
            usage=Usage(calls=2, input_tokens=10, output_tokens=5),
        )

    monkeypatch.setattr(runner.translate, "run", fake_run)
    monkeypatch.setattr(runner, "Compile", FakeCompile)

    code = main(["--input", str(input_path), "--output", str(output_path)])

    assert code == 0
    written = StageOutput.read(output_path)
    assert written.status == "success"
    assert written.outputs.rust_project == tmp_path / "out" / "rust"
    assert written.logs == (LOG_NAME,)
    assert written.usage is not None
    assert written.usage.calls == 2
    assert (tmp_path / "out" / "rust" / "lib.rs").exists()
    assert "translating" in (tmp_path / "out" / "artifacts" / LOG_NAME).read_text()
    copy = tmp_path / "out" / "artifacts" / "stage_output.json"
    assert StageOutput.read(copy) == written


def test_the_console_script_is_declared() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert pyproject["project"]["scripts"]["agent-stage"] == "agent.stage:main"


def test_the_parser_requires_input_and_output() -> None:
    with pytest.raises(SystemExit):
        stage.build_parser().parse_args(["--input", "in.json"])
