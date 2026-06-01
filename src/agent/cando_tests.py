from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from openhands.sdk import (
    Action,
    Observation,
    TextContent,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolExecutor
from pydantic import ConfigDict, Field

from agent.representation import ImmutableTestsResult, TestsResultItem
from agent.utils import getLogger, setLevel, setLevelOH

logger = getLogger(__name__)


@dataclass
class VectorExecutionResult:
    outcome: str | None
    message: str | None
    error: str | None


class CandoTests:
    def __init__(self, timeout: float, global_toolchain: str | None = None):
        self.timeout = timeout
        self.global_toolchain = global_toolchain

    @staticmethod
    def get_local_cando2_path() -> Path:
        """Returns the absolute path to the local cando2 resource."""
        agent_root = Path(__file__).resolve().parent.parent.parent
        return agent_root / "src" / "resources" / "cando2"

    def run_tests(
        self,
        timeout: float | None = None,
        cwd: Path | None = None,
    ) -> tuple[ImmutableTestsResult, str]:
        """Orchestrates the full testing lifecycle for a Rust project."""
        timeout = timeout or self.timeout
        cwd_path = (cwd if cwd else Path.cwd()).resolve()

        try:
            runner_dir, test_vectors_dir = self._setup_project_for_testing(cwd_path)

            self._build_project(cwd_path, timeout)
            runner_exe = self._build_runner(runner_dir, timeout)

            # A custom runner implies a library test harness.
            # Otherwise, we use the global bin runner for binary tests.
            is_lib_test = (
                runner_dir is not None and (runner_dir / "Cargo.toml").exists()
            )

            res_item = self._execute_vectors(
                cwd_path, runner_exe, test_vectors_dir, is_lib_test, timeout
            )
            return ImmutableTestsResult(res_data=res_item), ""

        except Exception as e:
            logger.exception("Test execution failed")
            return ImmutableTestsResult(res_data=TestsResultItem()), str(e)

    def _setup_project_for_testing(self, cwd_path: Path) -> tuple[Path | None, Path]:
        logger.debug(f"Setting up project in {cwd_path}")
        local_cando2 = self.get_local_cando2_path()
        if not local_cando2.exists():
            raise RuntimeError(f"Local cando2 not found at {local_cando2}.")

        tests_dir = cwd_path / "tests"
        tests_dir.mkdir(exist_ok=True)

        runner_dir = tests_dir / "runner"
        test_vectors_dir = tests_dir / "test_vectors"

        self._sync_test_resources(cwd_path, runner_dir, test_vectors_dir)

        if runner_dir and runner_dir.exists():
            self._patch_runner_dependencies(runner_dir, local_cando2)

        return (
            runner_dir if runner_dir and runner_dir.exists() else None,
            test_vectors_dir,
        )

    def _sync_test_resources(self, cwd_path: Path, runner_dir: Path, vectors_dir: Path):
        if not runner_dir.exists():
            parent_runner = cwd_path.parent / "runner"
            if parent_runner.exists():
                shutil.copytree(parent_runner, runner_dir)

        if not vectors_dir.exists():
            parent_vectors = cwd_path.parent / "test_vectors"
            if parent_vectors.exists():
                shutil.copytree(parent_vectors, vectors_dir)
            else:
                raise FileNotFoundError(
                    f"Cannot find test_vectors directory in {cwd_path.parent}"
                )

    def _patch_runner_dependencies(self, runner_dir: Path, local_cando2: Path):
        for cargo_toml in runner_dir.rglob("Cargo.toml"):
            content = cargo_toml.read_text()
            if "[workspace]" not in content:
                content = "[workspace]\n" + content

            new_content = re.sub(
                r'cando2\s*=\s*\{\s*path\s*=\s*"[^"]+"\s*\}',
                f'cando2 = {{ path = "{local_cando2.resolve()}" }}',
                content,
            )
            if new_content != content:
                cargo_toml.write_text(new_content)
            elif "[workspace]\n" in content:
                cargo_toml.write_text(content)

    def _determine_project_type(self, cwd_path: Path) -> bool:
        """Returns True if the project is a library, False otherwise."""
        cargo_toml_path = cwd_path / "Cargo.toml"
        if cargo_toml_path.exists():
            content = cargo_toml_path.read_text()
            if "[lib]" in content:
                return True
            if "[[bin]]" in content:
                return False
        return (cwd_path / "src" / "lib.rs").exists() or (cwd_path / "lib.rs").exists()

    def _build_project(self, cwd_path: Path, timeout: float):
        """Compiles the translated Rust project using its own toolchain."""
        logger.debug(f"Building project in {cwd_path}")
        try:
            subprocess.run(
                ["cargo", "build", "--release"],
                cwd=cwd_path,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            self._copy_so_deps(cwd_path)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Project build failed:\n{e.stderr}") from e

    def _copy_so_deps(self, cwd_path: Path):
        """Workaround for some tools placing .so files in deps/."""
        release_dir = cwd_path / "target" / "release"
        if release_dir.exists():
            deps_dir = release_dir / "deps"
            if deps_dir.exists():
                for so_file in deps_dir.glob("*.so"):
                    dest = release_dir / so_file.name
                    if not dest.exists():
                        shutil.copy(so_file, dest)

    def _build_runner(self, runner_dir: Path | None, timeout: float) -> Path:
        if runner_dir and (runner_dir / "Cargo.toml").exists():
            return self._build_custom_runner(runner_dir, timeout)

        return self._build_global_bin_runner(timeout)

    def _get_runner_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.global_toolchain:
            env["RUSTUP_TOOLCHAIN"] = self.global_toolchain
            logger.debug(f"Overriding runner toolchain to {self.global_toolchain}")
        return env

    def _build_custom_runner(self, runner_dir: Path, timeout: float) -> Path:
        """Compiles a project-specific harness runner."""
        logger.info(f"Building custom runner in {runner_dir}")
        try:
            subprocess.run(
                ["cargo", "build", "--release"],
                cwd=runner_dir,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._get_runner_env(),
            )
            release_bin_dir = runner_dir / "target" / "release"
            binaries = [
                f
                for f in release_bin_dir.glob("*")
                if f.is_file()
                and os.access(f, os.X_OK)
                and not f.name.endswith((".so", ".d", ".rlib", ".rmeta", ".pdb"))
            ]
            if not binaries:
                raise FileNotFoundError("No runner binary found after build")
            return next((b for b in binaries if "cando" in b.name), binaries[0])
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Runner build failed:\n{e.stderr}") from e

    def _build_global_bin_runner(self, timeout: float) -> Path:
        """Compiles the shared cando_binrunner for binary projects."""
        logger.info("Using global cando_binrunner")
        local_cando2 = self.get_local_cando2_path()
        try:
            subprocess.run(
                ["cargo", "build", "--release", "--bin", "cando_binrunner"],
                cwd=local_cando2,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._get_runner_env(),
            )
            return local_cando2 / "target" / "release" / "cando_binrunner"
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Global runner build failed:\n{e.stderr}") from e

    def _execute_vectors(
        self,
        cwd_path: Path,
        runner_exe: Path,
        test_vectors_dir: Path,
        is_library: bool,
        timeout: float,
    ) -> TestsResultItem:
        """Runs all test vectors and aggregates outcomes."""
        test_vectors = sorted(test_vectors_dir.glob("*.json"))
        test_vectors += sorted([d for d in test_vectors_dir.iterdir() if d.is_dir()])

        stats = {"success": 0, "failure": 0, "error": 0, "skipped": 0}
        incorrect_testcases = []

        res_json_path = cwd_path / ".temp_cando_res.json"
        run_dir = cwd_path / "target" / "cando_run_dir"
        run_dir.mkdir(parents=True, exist_ok=True)

        for vector in test_vectors:
            vector_name = vector.name if vector.is_dir() else vector.stem
            res = self._run_single_vector(
                cwd_path,
                runner_exe,
                vector,
                is_library,
                res_json_path,
                run_dir,
                timeout,
            )

            if res.error:
                stats["error"] += 1
                incorrect_testcases.append({"name": vector_name, "error": res.error})
            elif res.outcome in ["Pass", "NoCompare"]:
                stats["success"] += 1
            elif res.outcome == "Skip":
                stats["skipped"] += 1
            else:
                stats["failure"] += 1
                test_dct = {
                    "name": vector_name,
                    "outcome": res.outcome,
                    "message": res.message,
                }
                if vector.is_file():
                    with vector.open() as vf:
                        test_dct.update(json.load(vf))
                incorrect_testcases.append(test_dct)

        return TestsResultItem(
            tests=len(test_vectors),
            successes=stats["success"],
            failures=stats["failure"],
            errors=stats["error"],
            skipped=stats["skipped"],
            incorrect_testcases=incorrect_testcases,
        )

    def _run_single_vector(
        self,
        cwd_path: Path,
        runner_exe: Path,
        vector: Path,
        is_library: bool,
        res_json_path: Path,
        run_dir: Path,
        timeout: float,
    ) -> VectorExecutionResult:
        """Executes a single test vector and parses the result."""
        vector_name = vector.name if vector.is_dir() else vector.stem
        vector_run_dir = run_dir / vector_name
        vector_run_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(runner_exe.resolve()),
            "--log-level",
            "none",
            "--test-root-dir",
            str(cwd_path),
            "--output",
            str(res_json_path.resolve()),
            "-v",
            str(vector.resolve()),
            "--rust",
        ]

        if is_library:
            cmd.append("lib")
        else:
            cmd.append("bin")

        env = os.environ.copy()
        env["DEFAULT_RUN_DIR"] = str(vector_run_dir.resolve())

        try:
            res_proc = subprocess.run(
                cmd,
                cwd=vector_run_dir,
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )

            if not res_json_path.exists():
                return VectorExecutionResult(
                    None,
                    None,
                    f"No JSON output.\n"
                    f"stdout: {res_proc.stdout}\n"
                    f"stderr: {res_proc.stderr}",
                )

            with res_json_path.open() as f:
                res_json = json.load(f)
            res_json_path.unlink()

            if not res_json:
                return VectorExecutionResult(None, None, "Empty JSON output")

            key = list(res_json.keys())[0]
            data = res_json[key]
            output = data.get("output", {}) or {}
            message = (
                data.get("diff")
                or output.get("stderr")
                or output.get("stdout")
                or "Test failed"
            )

            return VectorExecutionResult(data.get("result"), message, None)

        except subprocess.TimeoutExpired:
            return VectorExecutionResult(None, None, "Timeout")

        except Exception as e:
            return VectorExecutionResult(None, None, str(e))


_RUN_CANDO_TESTS_DESCRIPTION = """\
Run end-to-end tests using the cando_tests infrastructure on the current Rust project.

Use this tool at the start to detect any pre-existing failures - if failures are
present before any changes, they are inherent to the project and do not need to
be resolved.

After making code changes, use this tool to verify that previously passing tests
still pass. If a change breaks a test, refine the change until it succeeds.

Always invoke this tool one last time at the end to confirm no additional tests
have been broken.

Returns a tuple (results_summary, error_message) where:
  - results_summary: test statistics (total, successes, failures, errors, skipped)
    plus details of any failing test cases.

  - error_message: non-empty string if the test runner invocation itself failed.
"""


class RunCandoTestsAction(Action):
    """Input schema for the cando_tests tool. No parameters needed."""


class RunCandoTestsObservation(Observation):
    """Output schema for the cando_tests tool."""

    model_config: ClassVar[ConfigDict] = ConfigDict(
        extra="forbid", frozen=True, arbitrary_types_allowed=True
    )

    result: ImmutableTestsResult = Field(
        description="class containing the tests statistics",
        default_factory=lambda: ImmutableTestsResult(res_data=TestsResultItem()),
    )
    error: str = Field(
        description="optional error messages during test execution",
        default="",
    )

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(text=self.result.format_readable() + "\n"),
            TextContent(text=self.error + "\n"),
        ]


class RunCandoTestsExecutor(ToolExecutor):
    def __init__(self, timeout: float, runner_toolchain: str = "nightly-2025-06-23"):
        self.tests = CandoTests(timeout, global_toolchain=runner_toolchain)

    def __call__(self, action: RunCandoTestsAction, conversation: object = None):
        result, error = self.tests.run_tests()
        return RunCandoTestsObservation(
            result=result, error=error, is_error=bool(error)
        )


class RunCandoTestsTool(ToolDefinition[RunCandoTestsAction, RunCandoTestsObservation]):
    @classmethod
    def create(
        cls,
        executor: RunCandoTestsExecutor,
    ) -> Sequence[RunCandoTestsTool]:
        return [
            cls(
                description=_RUN_CANDO_TESTS_DESCRIPTION,
                action_type=RunCandoTestsAction,
                observation_type=RunCandoTestsObservation,
                executor=executor,
            )
        ]


def _make_cando_tests_tools(
    conv_state,
    timeout: float,
) -> Sequence[ToolDefinition]:
    executor = RunCandoTestsExecutor(timeout)
    return [
        *RunCandoTestsTool.create(executor),
    ]


CANDO_TESTS_TOOLS = "cando_tests_tools"
register_tool(CANDO_TESTS_TOOLS, _make_cando_tests_tools)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("project_dir", type=str)
    parser.add_argument(
        "--timeout",
        type=float,
        default=300,
    )
    parser.add_argument(
        "--runner-toolchain",
        type=str,
        default="nightly-2025-06-23",
        help="Toolchain to use for building the harness runner",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )
    return parser


def main():
    args = get_parser().parse_args()

    setLevelOH("WARNING")
    if args.debug:
        setLevel(logger, "DEBUG")

    project_dir = Path(args.project_dir).resolve()
    os.chdir(project_dir)

    global_toolchain = args.runner_toolchain
    logger.info(f"Using fixed infrastructure toolchain: {global_toolchain}")

    tester = CandoTests(args.timeout, global_toolchain=global_toolchain)
    result, error = tester.run_tests()

    if error:
        print(f"Error: {error}")
    else:
        print(result.format_readable())


if __name__ == "__main__":
    main()
