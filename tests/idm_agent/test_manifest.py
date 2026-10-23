"""`stage.toml` and `setup.sh`: how proctor finds, warms up and invokes the stage."""

from __future__ import annotations

import os
import re
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from idm_agent.config import RunConfig
from idm_agent.runner import STAGE_ID, STAGE_VERSION

ROOT = Path(__file__).resolve().parents[2]

# the rules of proctor/contracts/stage_manifest.py
ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
ARTIFACT_KINDS = ("c_project", "rust_project", "test_package", "rule_set")
PRODUCIBLE_KINDS = ("rust_project", "rule_set")
REQUIREMENTS = ("required", "optional", "unused")
DOC_TYPES = ("string", "integer", "number", "boolean", "array")

# set by the stage itself, or deliberately left out of the documentation
SET_BY_THE_STAGE = {"project_dir", "res_dir", "model_id"}
UNDOCUMENTED = {"api_key", "agent_type", "test_vectors"}


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    return tomllib.loads((ROOT / "stage.toml").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scripts() -> dict[str, str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return pyproject["project"]["scripts"]


def test_the_manifest_follows_the_contract(manifest: dict[str, Any]) -> None:
    assert ID_PATTERN.match(manifest["id"])
    assert manifest["version"]
    assert manifest["exec"]
    assert all(isinstance(part, str) and part for part in manifest["exec"])
    assert manifest["description"]

    for kind, level in manifest["requires"].items():
        assert kind in ARTIFACT_KINDS
        assert level in REQUIREMENTS
    for kind, flag in manifest["produces"].items():
        assert kind in PRODUCIBLE_KINDS
        assert isinstance(flag, bool)


def test_the_manifest_matches_the_code(manifest: dict[str, Any]) -> None:
    assert manifest["id"] == STAGE_ID
    assert manifest["version"] == STAGE_VERSION


def test_the_executable_is_the_stage_script(
    manifest: dict[str, Any], scripts: dict[str, str]
) -> None:
    assert manifest["exec"] == ["idm-stage"]
    assert scripts["idm-stage"] == "idm_agent.stage:main"


def test_what_the_stage_consumes_and_produces(manifest: dict[str, Any]) -> None:
    assert manifest["requires"] == {
        "rust_project": "required",
        "test_package": "unused",
        "c_project": "unused",
        "rule_set": "unused",
    }
    assert manifest["produces"] == {"rust_project": True, "rule_set": False}


def accepted_config_keys() -> set[str]:
    return (set(RunConfig.model_fields) - SET_BY_THE_STAGE) | {"model"}


def test_the_documented_config_keys_are_accepted(manifest: dict[str, Any]) -> None:
    assert set(manifest["config"]) <= accepted_config_keys()


def test_every_accepted_config_key_is_documented(manifest: dict[str, Any]) -> None:
    assert accepted_config_keys() - set(manifest["config"]) == UNDOCUMENTED


@pytest.mark.parametrize(
    "name",
    sorted(tomllib.loads((ROOT / "stage.toml").read_text(encoding="utf-8"))["config"]),
)
def test_a_documented_config_key(manifest: dict[str, Any], name: str) -> None:
    entry = manifest["config"][name]

    assert entry["type"] in DOC_TYPES
    assert entry["doc"].strip()
    if "default" in entry:
        assert entry["default"] == RunConfig.default(name)


def test_the_model_is_documented_as_required(manifest: dict[str, Any]) -> None:
    assert manifest["config"]["model"]["required"] is True


def test_the_warmup_runs_the_setup_script(manifest: dict[str, Any]) -> None:
    assert manifest["warmup"] == ["bash", "setup.sh"]
    assert (ROOT / "setup.sh").is_file()
    assert os.access(ROOT / "setup.sh", os.X_OK)


def run_setup(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(ROOT / "setup.sh"), *args],
        capture_output=True,
        text=True,
        cwd="/",
        check=False,
    )


def test_the_setup_script_is_valid_bash() -> None:
    check = subprocess.run(
        ["bash", "-n", str(ROOT / "setup.sh")], capture_output=True, text=True
    )

    assert check.returncode == 0, check.stderr


def test_the_setup_script_explains_itself() -> None:
    result = run_setup("--help")

    assert result.returncode == 0
    assert "Usage" in result.stdout
    assert "--hooks" in result.stdout


def test_the_setup_script_rejects_unknown_options() -> None:
    result = run_setup("--nope")

    assert result.returncode != 0
    assert "--nope" in result.stderr


def test_the_default_setup_is_safe_for_a_warmup() -> None:
    result = run_setup("--dry-run")

    assert result.returncode == 0, result.stderr
    assert "uv sync" in result.stdout
    assert "rustup component add clippy" in result.stdout
    assert "pre-commit" not in result.stdout


def test_the_hooks_are_installed_on_request() -> None:
    result = run_setup("--dry-run", "--hooks")

    assert result.returncode == 0, result.stderr
    assert "pre-commit install" in result.stdout
    assert "--hook-type pre-push" in result.stdout


def test_the_setup_runs_from_any_directory() -> None:
    result = run_setup("--dry-run")

    assert f"--project {ROOT}" in result.stdout or f"cd {ROOT}" in result.stdout
