from __future__ import annotations

import importlib
import importlib.util
import tomllib
from pathlib import Path
from typing import Any

import pytest

from idm_agent import main as agent_main

ROOT = Path(__file__).resolve().parents[2]


def scripts() -> dict[str, str]:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    return pyproject["project"]["scripts"]


def test_the_commands_share_the_idm_prefix() -> None:
    declared = scripts()

    assert declared["idm-main"] == "idm_agent.main:main"
    assert declared["idm-translate"] == "idm_agent.translate:main"
    assert declared["idm-stage"] == "idm_agent.stage:main"


@pytest.mark.parametrize("old", ["main", "translate", "agent-stage"])
def test_the_old_command_names_are_gone(old: str) -> None:
    assert old not in scripts()


@pytest.mark.parametrize(("name", "target"), list(scripts().items()))
def test_every_command_points_at_a_function(name: str, target: str) -> None:
    module_name, _, attribute = target.partition(":")

    assert callable(getattr(importlib.import_module(module_name), attribute)), name


def test_the_translation_driver_runs_the_renamed_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: Any) -> None:
        commands.append(cmd)

    monkeypatch.setattr(agent_main.subprocess, "run", fake_run)

    agent_main.Translation.run_single(tmp_path, ["--x"], ["apptainer", "exec"])

    assert commands[0][:5] == ["apptainer", "exec", "uv", "run", "idm-translate"]
    assert commands[0][5] == "--x"
    assert "--project_dir" in commands[0]
    assert "--res_dir" in commands[0]


def test_the_package_is_named_idm_agent() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())

    assert pyproject["project"]["name"] == "idm_agent"
    assert importlib.util.find_spec("idm_agent") is not None


def test_the_mcp_server_module_exists() -> None:
    from idm_agent.base_agent import BaseAgent

    args = BaseAgent.mcp_server_configs["rust_analyzer_mcp"]["args"]
    module = args[args.index("-m") + 1]

    assert importlib.util.find_spec(module) is not None
