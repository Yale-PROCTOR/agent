from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from idm_agent import translate
from idm_agent.base_agent import BaseAgent
from idm_agent.config import RunConfig
from idm_agent.main import get_parser as main_get_parser

REQUIRED = {"project_dir": "p", "res_dir": "r", "model_id": "m"}


def make_config(**overrides: Any) -> RunConfig:
    return RunConfig.model_validate({**REQUIRED, **overrides})


def parse_translate(*extra: str):
    return translate.get_parser().parse_args(
        [
            "--project_dir",
            "p",
            "--res_dir",
            "r",
            "--agent_type",
            "openai",
            "--model_id",
            "m",
            *extra,
        ]
    )


def test_translate_parser_defaults_match_run_config() -> None:
    args = parse_translate()
    config = RunConfig.from_namespace(args)
    defaults = make_config()

    for name in vars(args):
        assert getattr(config, name) == getattr(defaults, name), name


def test_main_parser_engine_defaults_match_run_config() -> None:
    args, _ = main_get_parser().parse_known_args(
        ["translation", "p", "--model_id", "m", "--agent_host", "remote_openai"]
    )
    defaults = make_config()

    assert args.engine == defaults.engine
    assert args.default_vllm_args == defaults.default_vllm_args
    assert args.default_sglang_args == defaults.default_sglang_args
    assert args.engine_args == defaults.engine_args


def test_from_namespace_round_trip() -> None:
    args = parse_translate(
        "--workers",
        "3",
        "--base_url",
        "http://x/v1",
        "--cargo_debug",
        "--max_attempts",
        "2",
        "--mcp_tools",
        "sequential_thinking",
        "--filter_key_opts",
        "tool",
        "lint",
    )

    config = RunConfig.from_namespace(args)

    assert config.project_dir == Path("p")
    assert config.res_dir == Path("r")
    assert config.workers == 3
    assert config.base_url == "http://x/v1"
    assert config.cargo_debug is True
    assert config.max_attempts == 2
    assert config.mcp_tools == ["sequential_thinking"]
    assert config.filter_key_opts == ["tool", "lint"]


def test_from_namespace_ignores_unrelated_attributes() -> None:
    args, _ = main_get_parser().parse_known_args(
        [
            "translation",
            "p",
            "--model_id",
            "m",
            "--agent_host",
            "remote_openai",
            "--in_apptainer",
        ]
    )
    config = RunConfig.from_namespace(args, project_dir=Path("p"), res_dir=Path("r"))

    assert config.agent_host == "remote_openai"
    assert config.model_id == "m"


def test_unknown_keys_are_rejected() -> None:
    with pytest.raises(ValidationError, match="not_an_option"):
        make_config(not_an_option=1)


def test_config_is_frozen() -> None:
    config = make_config()

    with pytest.raises(ValidationError):
        config.workers = 2


@pytest.mark.parametrize("field", ["custom_tools", "mcp_tools"])
def test_unknown_tool_names_are_rejected(field: str) -> None:
    with pytest.raises(ValidationError, match="nope"):
        make_config(**{field: ["nope"]})


def test_unknown_participants_are_rejected() -> None:
    with pytest.raises(ValidationError, match="nope"):
        make_config(disable_participants=["nope"])


def test_default_tools() -> None:
    config = make_config()

    assert config.custom_tools == list(BaseAgent.available_tool_names)
    assert config.mcp_tools == []


def test_local_openai_requires_tool_call_parser() -> None:
    with pytest.raises(ValidationError, match="tool-call-parser"):
        make_config(agent_host="local_openai")

    config = make_config(
        agent_host="local_openai", engine_args=["--tool-call-parser", "hermes"]
    )
    assert config.engine == "vllm"


def test_remote_openai_needs_no_engine_args() -> None:
    assert make_config(agent_host="remote_openai").engine_args == []


def test_workdir_defaults_to_none() -> None:
    assert make_config().workdir is None
    assert make_config(workdir="/w").workdir == Path("/w")


def test_translate_parser_has_workdir() -> None:
    assert parse_translate().workdir is None
    assert parse_translate("--workdir", "/w").workdir == Path("/w")


def test_test_vectors_defaults_to_none() -> None:
    assert make_config().test_vectors is None
    assert make_config(test_vectors="/t").test_vectors == Path("/t")


def test_get_agent_requires_base_url() -> None:
    with pytest.raises(ValueError, match="base_url"):
        translate.get_agent(make_config(api_key="k"))


def test_get_agent_api_key_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_KEY", "secret")
    config = make_config(base_url="http://x/v1", api_key_env="MY_KEY")

    agent = translate.get_agent(config)

    assert agent.api_key == "secret"
    assert agent.model_id == "m"
    assert agent.base_url == "http://x/v1"


def test_get_agent_missing_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="api key"):
        translate.get_agent(make_config(base_url="http://x/v1"))


def test_run_builds_translate_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeTranslate:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        def run(self) -> None:
            captured["ran"] = True

    monkeypatch.setattr(translate, "Translate", FakeTranslate)
    monkeypatch.setattr(translate, "get_agent", lambda config: "agent")
    config = make_config(
        project_dir=tmp_path / "proj",
        res_dir=tmp_path / "res",
        workers=2,
        cargo_debug=True,
        max_attempts=7,
        test_vectors="/pkg",
        testinfra_root="/ti",
        workdir="/wd",
    )

    translate.run(config)

    assert captured["ran"] is True
    assert captured["agent"] == "agent"
    assert captured["project_dir"] == tmp_path / "proj"
    assert captured["res_dir"] == (tmp_path / "res").absolute()
    assert (tmp_path / "res").is_dir()
    assert captured["workers"] == 2
    assert captured["release"] is False
    assert captured["max_attempts"] == 7
    assert captured["test_vectors"] == Path("/pkg")
    assert captured["testinfra_root"] == Path("/ti")
    assert captured["worktree_dir"] == Path("/wd")
    assert isinstance(captured["lint_to_group_dct"], dict)
