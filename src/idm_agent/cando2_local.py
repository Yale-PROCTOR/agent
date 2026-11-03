# DEPRECATED: superseded by `idm_agent.testinfra`, which runs the project's tests
# through test_infrastructure. Kept for reference and manual use only: it is not
# wired into `init_stage_participants`, `BaseAgent.available_tool_names` or the CLI
# choices.
#
# It is a local re-implementation of the cando2 runner built on the vendored
# `src/resources/cando2`, which is an older cando2 than the one shipped with
# test_infrastructure.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import tomlkit
from openhands.sdk import (
    Action,
    Observation,
    TextContent,
    ToolDefinition,
    register_tool,
)
from openhands.sdk.tool import ToolExecutor
from pydantic import ConfigDict, Field

from idm_agent.representation import ImmutableTestsResult, TestsResultItem
from idm_agent.utils import getLogger, setLevel, setLevelOH

logger = getLogger(__name__)


@dataclass
class VectorExecutionResult:
    outcome: str | None
    message: str | None
    error: str | None


class Cando2Local:
    def __init__(self, timeout: float, global_toolchain: str | None = None):
        self.timeout = timeout
        self.global_toolchain = global_toolchain
        self._setup_completed: set[Path] = set()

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

        if not (cwd_path / "Cargo.toml").exists():
            msg = f"Cargo.toml not found in {cwd_path}"
            logger.error(msg)
            return ImmutableTestsResult(res_data=TestsResultItem()), msg

        try:
            runner_dir, test_vectors_dir = self._setup_project_for_testing(cwd_path)

            self._build_project(cwd_path, timeout)

            # A custom runner implies a library test harness.
            is_lib_test = (
                runner_dir is not None and (runner_dir / "Cargo.toml").exists()
            )

            runner_exe = None
            if is_lib_test:
                runner_exe = self._build_runner(runner_dir, timeout)

            res_item = self._execute_vectors(
                cwd_path, runner_exe, test_vectors_dir, is_lib_test, timeout
            )
            return ImmutableTestsResult(res_data=res_item), ""

        except Exception as e:
            logger.exception("Test execution failed")
            return ImmutableTestsResult(res_data=TestsResultItem()), str(e)

    def _setup_project_for_testing(self, cwd_path: Path) -> tuple[Path | None, Path]:
        tests_dir = cwd_path / "tests"
        # We build the runner in a temporary directory inside target/ to avoid
        # modifying files in the source tree (like Cargo.toml and Cargo.lock).
        runner_dir = cwd_path / "target" / "cando_runner"
        test_vectors_dir = tests_dir / "test_vectors"

        if cwd_path in self._setup_completed:
            return (
                runner_dir if runner_dir and runner_dir.exists() else None,
                test_vectors_dir,
            )

        logger.debug(f"Setting up project in {cwd_path}")
        local_cando2 = self.get_local_cando2_path()
        if not local_cando2.exists():
            raise RuntimeError(f"Local cando2 not found at {local_cando2}.")

        tests_dir.mkdir(exist_ok=True)
        (cwd_path / "target").mkdir(exist_ok=True)

        self._sync_test_resources(cwd_path, runner_dir, test_vectors_dir)

        if runner_dir and runner_dir.exists():
            self._patch_runner_dependencies(runner_dir, local_cando2, cwd_path)

        self._setup_completed.add(cwd_path)
        return (
            runner_dir if runner_dir and runner_dir.exists() else None,
            test_vectors_dir,
        )

    def _sync_test_resources(self, cwd_path: Path, runner_dir: Path, vectors_dir: Path):
        # Always use a fresh copy of the runner in target/ to avoid modifying
        # source tree files.
        if runner_dir.exists():
            shutil.rmtree(runner_dir)

        local_runner = cwd_path / "tests" / "runner"
        if local_runner.exists():
            shutil.copytree(local_runner, runner_dir)
        else:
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

    def _patch_runner_dependencies(
        self, runner_dir: Path, local_cando2: Path, cwd_path: Path
    ):
        for cargo_toml in runner_dir.rglob("Cargo.toml"):
            original_content = cargo_toml.read_text(encoding="utf-8")
            doc = tomlkit.parse(original_content)
            changed = False

            if "workspace" not in doc:
                doc["workspace"] = tomlkit.table()
                changed = True

            # Ensure package name is unique to the worker directory
            # to avoid overwrite races in shared CARGO_TARGET_DIR.
            if "package" in doc and "name" in doc["package"]:
                pkg_name = str(doc["package"]["name"])
                hash_suffix = hashlib.md5(cwd_path.as_posix().encode()).hexdigest()[:8]
                expected_suffix = f"_hash_{hash_suffix}"

                if not pkg_name.endswith(expected_suffix):
                    new_name = (
                        re.sub(r"_hash_[a-f0-9]{8}$", "", pkg_name) + expected_suffix
                    )
                    if new_name != pkg_name:
                        doc["package"]["name"] = new_name
                        changed = True

            expected_path = str(local_cando2.resolve())
            for section in ["dependencies", "dev-dependencies"]:
                if section in doc and "cando2" in doc[section]:
                    dep = doc[section]["cando2"]
                    if isinstance(dep, dict) and dep.get("path") != expected_path:
                        dep["path"] = expected_path
                        changed = True

            if changed:
                new_content = tomlkit.dumps(doc)
                if new_content != original_content:
                    cargo_toml.write_text(new_content, encoding="utf-8")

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
                    if (
                        not dest.exists()
                        or so_file.stat().st_mtime > dest.stat().st_mtime
                    ):
                        shutil.copy2(so_file, dest)

    def _build_runner(self, runner_dir: Path | None, timeout: float) -> Path | None:
        if runner_dir and (runner_dir / "Cargo.toml").exists():
            return self._build_custom_runner(runner_dir, timeout)

        return None

    def _get_runner_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.global_toolchain:
            env["RUSTUP_TOOLCHAIN"] = self.global_toolchain
            logger.debug(f"Overriding runner toolchain to {self.global_toolchain}")

        # Use a shared target directory for all runners to cache cando2 dependencies.
        shared_target = self.get_local_cando2_path().resolve() / "target"
        env["CARGO_TARGET_DIR"] = str(shared_target)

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

            # Locate the binary in the shared target directory.
            cargo_toml = runner_dir / "Cargo.toml"
            doc = tomlkit.parse(cargo_toml.read_text(encoding="utf-8"))
            runner_name = str(doc["package"]["name"])

            shared_target = self.get_local_cando2_path().resolve() / "target"
            release_bin_dir = shared_target / "release"
            release_bin = release_bin_dir / runner_name

            if not release_bin.exists():
                raise FileNotFoundError(
                    f"Runner binary {release_bin} not found after build"
                )

            return release_bin

        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Runner build failed:\n{e.stderr}") from e

    def _execute_vectors(
        self,
        cwd_path: Path,
        runner_exe: Path | None,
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

    def _check_output(self, actual, expected_spec):
        if not expected_spec:
            return True, None
        pattern = expected_spec.get("pattern", "")
        is_regex = expected_spec.get("is_regex", False)
        if is_regex:
            if not re.search(pattern, actual):
                return (
                    False,
                    f"Regex mismatch: '{pattern}' not in '{actual}'",
                )
        elif actual != pattern:
            return (
                False,
                f"Output mismatch: expected '{pattern}', got '{actual}'",
            )
        return True, None

    def _run_single_vector(
        self,
        cwd_path: Path,
        runner_exe: Path | None,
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

        if vector.is_dir():
            # Directory-based vector: no single spec file
            spec = {}
        else:
            with vector.open() as f:
                spec = json.load(f)

        if "has_ub" in spec:
            return VectorExecutionResult("Skip", f"Has UB: {spec['has_ub']}", None)

        if is_library:
            if not runner_exe:
                return VectorExecutionResult(None, None, "Runner executable not found")

            cmd = [
                str(runner_exe.resolve()),
                "lib",
                "-c",
                vector.name,
            ]

            env = os.environ.copy()
            env["RUST_ARTIFACTS"] = "1"  # Tell old cando2 to look in target/release
            env["CANDO_CANDIDATE_DIR"] = str(cwd_path.resolve())
            env["CANDO_TEST_CASE_DIR"] = str(vector.parent.resolve())

            try:
                res_proc = subprocess.run(
                    cmd,
                    cwd=cwd_path,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                    env=env,
                )

                # Lib state check marker is appended in the end
                # Format: "vector_name: true" or "vector_name: false"
                stdout = res_proc.stdout
                marker = f"{vector.name}: true"
                if marker not in stdout:
                    expected_state = json.dumps(spec.get("lib_state_out", "Unknown"))
                    return VectorExecutionResult(
                        "Fail",
                        f"Library state mismatch or harness failure.\n"
                        f"Expected lib_state_out: {expected_state}\n"
                        f"stdout:\n{stdout}\n"
                        f"stderr:\n{res_proc.stderr}",
                        None,
                    )

                # Substitute the marker at the end with empty string.
                cleaned_stdout = re.sub(rf"{re.escape(marker)}\n?$", "", stdout)

                out_ok, out_msg = self._check_output(cleaned_stdout, spec.get("stdout"))
                if not out_ok:
                    return VectorExecutionResult("Fail", out_msg, None)

                err_ok, err_msg = self._check_output(
                    res_proc.stderr, spec.get("stderr")
                )
                if not err_ok:
                    return VectorExecutionResult("Fail", err_msg, None)

                return VectorExecutionResult("Pass", None, None)

            except subprocess.TimeoutExpired:
                return VectorExecutionResult(None, None, "Timeout")
            except Exception as e:
                return VectorExecutionResult(None, None, str(e))
        else:
            # Binary project: run driver directly
            driver_exe = cwd_path / "target" / "release" / "driver"
            if not driver_exe.exists():
                return VectorExecutionResult(
                    None, None, f"Driver binary not found at {driver_exe}"
                )

            cmd = [str(driver_exe.resolve())] + spec.get("argv", [])
            stdin = spec.get("stdin")

            try:
                res_proc = subprocess.run(
                    cmd,
                    cwd=cwd_path,
                    input=stdin,
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )

                expected_rc = spec.get("rc", 0)
                if res_proc.returncode != expected_rc:
                    return VectorExecutionResult(
                        "Fail",
                        f"Return code mismatch: expected {expected_rc}, "
                        f"got {res_proc.returncode}",
                        None,
                    )

                out_ok, out_msg = self._check_output(
                    res_proc.stdout, spec.get("stdout")
                )
                if not out_ok:
                    return VectorExecutionResult("Fail", out_msg, None)

                err_ok, err_msg = self._check_output(
                    res_proc.stderr, spec.get("stderr")
                )
                if not err_ok:
                    return VectorExecutionResult("Fail", err_msg, None)

                return VectorExecutionResult("Pass", None, None)

            except subprocess.TimeoutExpired:
                return VectorExecutionResult(None, None, "Timeout")
            except Exception as e:
                return VectorExecutionResult(None, None, str(e))


_RUN_CANDO2_LOCAL_DESCRIPTION = """\
Run end-to-end tests using the local cando2 infrastructure on the current Rust project.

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


class RunCando2LocalAction(Action):
    """Input schema for the cando2_local tool. No parameters needed."""


class RunCando2LocalObservation(Observation):
    """Output schema for the cando2_local tool."""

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


class RunCando2LocalExecutor(ToolExecutor):
    def __init__(self, timeout: float, runner_toolchain: str = "nightly-2025-06-23"):
        self.tests = Cando2Local(timeout, global_toolchain=runner_toolchain)

    def __call__(self, action: RunCando2LocalAction, conversation: object = None):
        result, error = self.tests.run_tests()
        return RunCando2LocalObservation(
            result=result, error=error, is_error=bool(error)
        )


class RunCando2LocalTool(
    ToolDefinition[RunCando2LocalAction, RunCando2LocalObservation]
):
    @classmethod
    def create(
        cls,
        executor: RunCando2LocalExecutor,
    ) -> Sequence[RunCando2LocalTool]:
        return [
            cls(
                description=_RUN_CANDO2_LOCAL_DESCRIPTION,
                action_type=RunCando2LocalAction,
                observation_type=RunCando2LocalObservation,
                executor=executor,
            )
        ]


def _make_cando2_local_tools(
    conv_state,
    timeout: float,
) -> Sequence[ToolDefinition]:
    executor = RunCando2LocalExecutor(timeout)
    return [
        *RunCando2LocalTool.create(executor),
    ]


CANDO2_LOCAL_TOOLS = "cando2_local_tools"
register_tool(CANDO2_LOCAL_TOOLS, _make_cando2_local_tools)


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

    tester = Cando2Local(args.timeout, global_toolchain=global_toolchain)
    result, error = tester.run_tests()

    if error:
        print(f"Error: {error}")
    else:
        print(result.format_readable())


if __name__ == "__main__":
    main()
