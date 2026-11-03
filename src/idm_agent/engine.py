"""Local inference engines (vLLM, SGLang) serving an OpenAI compatible endpoint."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import time
from abc import abstractmethod
from io import TextIOWrapper
from pathlib import Path
from subprocess import Popen

from idm_agent.config import EngineConfig
from idm_agent.utils import getLogger

logger = getLogger(__name__)

TERMINATE_GRACE_SEC = 30


def terminate(process: Popen[bytes]) -> None:
    """Stop the engine and the workers it spawned (its own process group)."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except (ProcessLookupError, PermissionError):
            return

        try:
            process.wait(timeout=TERMINATE_GRACE_SEC)
            return
        except subprocess.TimeoutExpired:
            continue


class InferenceEngine:
    def __init__(
        self,
        name: str,
        first_port: int,
        last_port: int,
        log_dir: Path | None = None,
        startup_timeout_s: float | None = None,
        poll_interval_s: float = 10.0,
    ):
        self.name = name
        self.first_port = first_port
        self.last_port = last_port
        self.log_dir = log_dir or Path(f"{name}_logs")
        self.startup_timeout_s = startup_timeout_s
        self.poll_interval_s = poll_interval_s
        self.base_url: str | None = None
        self.process: Popen[bytes] | None = None
        self.log_fp: TextIOWrapper | None = None

    def is_available_port(self, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(("localhost", port)) != 0

    def get_available_port(self, first_port: int, last_port: int) -> int | None:
        for port in range(first_port, last_port + 1):
            if self.is_available_port(port):
                return port

        return None

    @abstractmethod
    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        raise NotImplementedError()

    def start(
        self,
        model_id: str,
        args: list[str],
        port: int | None = None,
    ) -> bool:
        host = "localhost"
        name = self.name

        if port is None:
            port = self.get_available_port(self.first_port, self.last_port)
            if port is None:
                range = f"[{self.first_port}, {self.last_port}]"
                logger.critical(f"No available port found in {range}")
                return False

        self.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_dir / f"{name}_{time.time_ns()}.log"
        log_fp = log_path.open("w")

        base_url, cmd = self._create_cmd_info(model_id, host, port, args)

        logger.info(
            f"starting local inference engine\n"
            f"name: {name}\n"
            f"port: {port}\n"
            f"logs: {log_path}\n"
            f"cmd: {' '.join(cmd)}\n"
        )

        process = subprocess.Popen(
            cmd,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

        deadline = (
            None
            if self.startup_timeout_s is None
            else time.monotonic() + self.startup_timeout_s
        )

        # wait for the executable to connect
        while True:
            if process.poll() is not None:
                logger.critical(f"{name} terminated abruptly")
                log_fp.close()
                return False

            try:
                with socket.create_connection((host, port), timeout=1):
                    break

            except (TimeoutError, ConnectionRefusedError, OSError):
                if deadline is not None and time.monotonic() >= deadline:
                    logger.critical(
                        f"{name} did not connect within {self.startup_timeout_s}s"
                    )
                    terminate(process)
                    log_fp.close()
                    return False

                logger.info(f"waiting for {name} to connect to {host}:{port}")
                time.sleep(self.poll_interval_s)

        logger.info(f"{name} is connected")

        self.process = process
        self.log_fp = log_fp
        self.base_url = base_url
        return True

    def stop(self):
        logger.info(f"shutting down {self.name}")

        if self.process:
            terminate(self.process)

        if self.log_fp:
            self.log_fp.close()

        logger.info(f"{self.name} has shut down")


class VLLM(InferenceEngine):
    def __init__(
        self,
        first_port: int = 8000,
        last_port: int = 8100,
        **kwargs,
    ):
        super().__init__(
            name="vllm",
            first_port=first_port,
            last_port=last_port,
            **kwargs,
        )

    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        base_url = f"http://localhost:{port}/v1"

        cmd = [
            "vllm",
            "serve",
            "--host",
            host,
            "--port",
            f"{port}",
            *args,
            model_id,
        ]

        return base_url, cmd


class SGLang(InferenceEngine):
    def __init__(
        self,
        first_port: int = 8000,
        last_port: int = 8100,
        **kwargs,
    ):
        super().__init__(
            name="sglang",
            first_port=first_port,
            last_port=last_port,
            **kwargs,
        )

    def _create_cmd_info(
        self,
        model_id: str,
        host: str,
        port: int,
        args: list[str],
    ) -> tuple[str, list[str]]:
        base_url = f"http://localhost:{port}/v1"

        cmd = [
            "sglang",
            "--host",
            host,
            "--port",
            f"{port}",
            "--model-path",
            model_id,
            *args,
        ]

        return base_url, cmd


def get_local_engine(
    config: EngineConfig,
    log_dir: Path | None = None,
) -> InferenceEngine | None:
    """Start the engine `config` asks for; None when it did not come up."""
    if config.engine == "vllm":
        engine: InferenceEngine = VLLM(
            log_dir=log_dir, startup_timeout_s=config.engine_startup_timeout_s
        )
        default_args = config.default_vllm_args
    else:
        engine = SGLang(
            log_dir=log_dir, startup_timeout_s=config.engine_startup_timeout_s
        )
        default_args = config.default_sglang_args

    if not engine.start(config.model_id, default_args + config.engine_args):
        return None

    return engine
