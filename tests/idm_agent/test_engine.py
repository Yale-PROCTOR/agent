from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from idm_agent import engine as engine_module
from idm_agent.config import EngineConfig
from idm_agent.engine import VLLM, InferenceEngine, SGLang, get_local_engine

LISTENER = (
    "import socket, time\n"
    "s = socket.socket()\n"
    "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
    "s.bind(('localhost', {port}))\n"
    "s.listen()\n"
    "time.sleep(60)\n"
)


class FakeEngine(InferenceEngine):
    """Runs an arbitrary command instead of a real inference server."""

    def __init__(self, command: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(name="fake", first_port=20000, last_port=20100, **kwargs)
        self.command = command

    def _create_cmd_info(
        self, model_id: str, host: str, port: int, args: list[str]
    ) -> tuple[str, list[str]]:
        if self.command is not None:
            return f"http://{host}:{port}/v1", self.command
        return f"http://{host}:{port}/v1", [
            sys.executable,
            "-c",
            LISTENER.format(port=port),
        ]


def make_engine_config(**overrides: Any) -> EngineConfig:
    return EngineConfig.model_validate(
        {
            "model_id": "org/model",
            "agent_host": "local_openai",
            "engine_args": ["--tool-call-parser", "hermes"],
            **overrides,
        }
    )


def test_start_waits_for_the_port_and_stop_terminates(tmp_path: Path) -> None:
    engine = FakeEngine(log_dir=tmp_path / "logs", poll_interval_s=0.05)

    assert engine.start("model", []) is True

    assert engine.base_url is not None
    assert engine.base_url.startswith("http://localhost:")
    process = engine.process
    assert process is not None
    assert process.poll() is None

    engine.stop()

    assert process.poll() is not None


def test_start_gives_up_after_the_startup_timeout(tmp_path: Path) -> None:
    engine = FakeEngine(
        command=["sleep", "60"],
        log_dir=tmp_path / "logs",
        startup_timeout_s=0.3,
        poll_interval_s=0.05,
    )

    assert engine.start("model", []) is False

    assert engine.process is None
    assert engine.base_url is None


def test_start_kills_the_process_when_it_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = []
    real_popen = engine_module.subprocess.Popen

    def recording_popen(*args: Any, **kwargs: Any):
        process = real_popen(*args, **kwargs)
        started.append(process)
        return process

    monkeypatch.setattr(engine_module.subprocess, "Popen", recording_popen)
    engine = FakeEngine(
        command=["sleep", "60"],
        log_dir=tmp_path / "logs",
        startup_timeout_s=0.2,
        poll_interval_s=0.05,
    )

    assert engine.start("model", []) is False

    assert len(started) == 1
    assert started[0].poll() is not None


def test_start_fails_when_the_process_exits(tmp_path: Path) -> None:
    engine = FakeEngine(
        command=["false"], log_dir=tmp_path / "logs", poll_interval_s=0.05
    )

    assert engine.start("model", []) is False


def test_start_fails_without_a_free_port(tmp_path: Path) -> None:
    engine = FakeEngine(log_dir=tmp_path / "logs")
    engine.first_port, engine.last_port = 5, 4

    assert engine.start("model", []) is False


def test_logs_are_written_under_log_dir(tmp_path: Path) -> None:
    log_dir = tmp_path / "nested" / "logs"
    engine = FakeEngine(command=["false"], log_dir=log_dir, poll_interval_s=0.05)

    engine.start("model", [])

    assert [p.name for p in log_dir.iterdir()][0].startswith("fake_")


def test_default_log_dir_is_named_after_the_engine() -> None:
    assert FakeEngine().log_dir == Path("fake_logs")


def test_stop_without_a_process_is_a_noop() -> None:
    FakeEngine().stop()


def test_vllm_command() -> None:
    base_url, cmd = VLLM()._create_cmd_info("org/model", "localhost", 8001, ["--x"])

    assert base_url == "http://localhost:8001/v1"
    assert cmd == [
        "vllm",
        "serve",
        "--host",
        "localhost",
        "--port",
        "8001",
        "--x",
        "org/model",
    ]


def test_sglang_command() -> None:
    base_url, cmd = SGLang()._create_cmd_info("org/model", "localhost", 8001, ["--x"])

    assert base_url == "http://localhost:8001/v1"
    assert cmd == [
        "sglang",
        "--host",
        "localhost",
        "--port",
        "8001",
        "--model-path",
        "org/model",
        "--x",
    ]


def test_engine_config_requires_the_tool_call_parser() -> None:
    with pytest.raises(ValidationError, match="tool-call-parser"):
        make_engine_config(engine_args=[])


@pytest.mark.parametrize(
    ("name", "cls", "default_args"),
    [
        ("vllm", VLLM, "default_vllm_args"),
        ("sglang", SGLang, "default_sglang_args"),
    ],
)
def test_get_local_engine_selects_and_starts_the_engine(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
    cls: type[InferenceEngine],
    default_args: str,
) -> None:
    calls: dict[str, Any] = {}

    def fake_start(self: InferenceEngine, model_id: str, args: list[str], **kw: Any):
        calls.update(model_id=model_id, args=args, engine=self)
        return True

    monkeypatch.setattr(cls, "start", fake_start)
    config = make_engine_config(engine=name, engine_startup_timeout_s=12.0)

    result = get_local_engine(config, log_dir=tmp_path / "logs")

    assert isinstance(result, cls)
    assert result is calls["engine"]
    assert calls["model_id"] == "org/model"
    assert calls["args"] == [
        *getattr(config, default_args),
        "--tool-call-parser",
        "hermes",
    ]
    assert result.log_dir == tmp_path / "logs"
    assert result.startup_timeout_s == 12.0


def test_get_local_engine_returns_none_when_the_engine_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(VLLM, "start", lambda self, model_id, args, **kw: False)

    assert get_local_engine(make_engine_config()) is None
