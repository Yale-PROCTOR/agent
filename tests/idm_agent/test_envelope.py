from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from idm_agent.envelope import (
    SCHEMA_VERSION,
    ContractError,
    OutputDestinations,
    StageInput,
    StageOutput,
)


def make_input_dict(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "run-1",
        "stage_id": "idiomaticity",
        "stage_index": 5,
        "item": "Public-Tests/B01_synthetic/001_helloworld",
        "inputs": {
            "c_project": "/runs/inputs/c",
            "rust_project": "/runs/stages/04/out/rust",
            "test_package": "/runs/inputs/tests",
            "rule_set": None,
        },
        "outputs": {
            "rust_project": "/runs/stages/05/out/rust",
            "rule_set": None,
            "artifacts_dir": "/runs/stages/05/out/artifacts",
        },
        "config": {"model": "m"},
        "framework": {
            "llm": {"provider": "anthropic", "model": "claude"},
            "workdir": "/runs/stages/05/work",
            "timeout_s": 3600,
            "budget": {"max_usd": 5.0, "max_tokens": None},
        },
    }
    data.update(overrides)
    return data


def write_json(path: Path, data: dict[str, Any]) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_read_stage_input(tmp_path: Path) -> None:
    stage_input = StageInput.read(write_json(tmp_path / "in.json", make_input_dict()))

    assert stage_input.stage_id == "idiomaticity"
    assert stage_input.stage_index == 5
    assert stage_input.inputs.rust_project == Path("/runs/stages/04/out/rust")
    assert stage_input.inputs.test_package == Path("/runs/inputs/tests")
    assert stage_input.inputs.rule_set is None
    assert stage_input.outputs.artifacts_dir == Path("/runs/stages/05/out/artifacts")
    assert stage_input.framework.workdir == Path("/runs/stages/05/work")
    assert stage_input.framework.budget.max_usd == 5.0
    assert stage_input.config == {"model": "m"}


def test_unknown_fields_are_ignored(tmp_path: Path) -> None:
    data = make_input_dict(brand_new="field")
    data["inputs"]["brand_new_kind"] = "/x"
    data["framework"]["brand_new"] = 1

    stage_input = StageInput.read(write_json(tmp_path / "in.json", data))

    assert stage_input.run_id == "run-1"


def test_newer_schema_version_is_refused(tmp_path: Path) -> None:
    path = write_json(
        tmp_path / "in.json", make_input_dict(schema_version=SCHEMA_VERSION + 1)
    )

    with pytest.raises(ContractError, match="newer"):
        StageInput.read(path)


@pytest.mark.parametrize("missing", ["stage_index", "inputs", "outputs", "run_id"])
def test_required_input_fields(tmp_path: Path, missing: str) -> None:
    data = make_input_dict()
    del data[missing]

    with pytest.raises(ContractError):
        StageInput.read(write_json(tmp_path / "in.json", data))


def test_missing_input_file(tmp_path: Path) -> None:
    with pytest.raises(ContractError, match="does not exist"):
        StageInput.read(tmp_path / "nope.json")


def test_failure_requires_error() -> None:
    with pytest.raises(ValueError, match="non-empty 'error'"):
        StageOutput(status="failure", stage_id="idiomaticity")


@pytest.mark.parametrize("status", ["success", "skipped"])
def test_non_failure_must_not_carry_error(status: str) -> None:
    with pytest.raises(ValueError, match="must have 'error' null"):
        StageOutput.model_validate(
            {"status": status, "stage_id": "idiomaticity", "error": "boom"}
        )


def test_output_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "out.json"
    output = StageOutput(
        status="success",
        stage_id="idiomaticity",
        outputs=OutputDestinations(rust_project=Path("/out/rust")),
        config_used={"model": "m"},
        metrics={"changed": False},
    )

    output.write(path)

    assert json.loads(path.read_text())["schema_version"] == SCHEMA_VERSION
    assert StageOutput.read(path) == output
