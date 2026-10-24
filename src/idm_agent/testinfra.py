"""The test oracle: the project's tests, run by `test_infrastructure`.

`testinfra run --json` evaluates a Rust project against the test vectors it
carries, or against external ones given with `--test-vectors`, and prints an
`EvaluationResult`. This is the same oracle
`discipline_repair` uses; the result is mapped onto `ImmutableTestsResult` so
it plugs into the existing participant machinery.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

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
from idm_agent.utils import getLogger

logger = getLogger(__name__)

TESTINFRA_ROOT_ENV = "PROCTOR_TESTINFRA_ROOT"
KILL_GRACE_SEC = 5
OUTPUT_TAIL_CHARS = 2000
# testinfra bounds each failing entry, not their number: the agent sees the first ones
MAX_FAILING_SHOWN = 20


def default_testinfra_root() -> Path:
    """The test_infrastructure checkout.

    `$PROCTOR_TESTINFRA_ROOT` first, then the copy under `src/resources`.
    """
    env_root = os.environ.get(TESTINFRA_ROOT_ENV, "").strip()
    if env_root:
        return Path(env_root)

    return Path(__file__).resolve().parent.parent / "resources" / "test_infrastructure"


@dataclass(frozen=True)
class ProcessOutput:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


def run_process(cmd: list[str], timeout: float) -> ProcessOutput:
    """Run `cmd`, killing it and everything it spawned when `timeout` expires."""
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )

    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return ProcessOutput(process.returncode, stdout, stderr)

    except subprocess.TimeoutExpired:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except (ProcessLookupError, PermissionError):
                break

            try:
                process.wait(timeout=KILL_GRACE_SEC)
                break
            except subprocess.TimeoutExpired:
                continue

        stdout, stderr = process.communicate()
        return ProcessOutput(process.returncode, stdout, stderr, timed_out=True)


def parse_evaluation(payload: dict[str, Any]) -> TestsResultItem:
    """Map an `EvaluationResult` onto the result item the participants use.

    The `status` tells what the counts mean. A project that does not build, a
    harness that cannot run and a project without test vectors have no failing
    test vectors, so each is one error, reported as a single entry like the
    `build` entry of the `run_tests` report. Raises ValueError on an unknown
    status.
    """
    status = payload.get("status")
    warnings = [str(w) for w in payload.get("warnings") or []]
    execution_error = str(payload.get("execution_error") or "")
    tests = int(payload.get("tests_count") or 0)

    if status in ("ok", "failed"):
        failing = list(payload.get("failing_testcases") or [])
        return TestsResultItem(
            tests=tests,
            successes=int(payload.get("successes_count") or 0),
            failures=int(payload.get("failures_count") or 0),
            errors=int(payload.get("errors_count") or 0),
            skipped=int(payload.get("skipped_count") or 0),
            incorrect_testcases=[dict(tc) for tc in failing if isinstance(tc, dict)]
            or None,
            warnings=warnings,
        )

    if status == "build_failed":
        compiler_errors = [str(e) for e in payload.get("compiler_errors") or []]
        entry = {
            "name": "build",
            "failure": "\n".join(compiler_errors) or execution_error,
        }
    elif status == "harness_error":
        entry = {"name": "harness", "failure": execution_error}
    elif status == "no_tests":
        entry = {
            "name": "no_tests",
            "failure": execution_error or "the project has no test vectors",
        }
    else:
        raise ValueError(f"unknown testinfra status: {status!r}")

    return TestsResultItem(
        tests=tests, errors=1, incorrect_testcases=[entry], warnings=warnings
    )


def _find_json(stdout: str) -> dict[str, Any] | None:
    """The evaluation, printed as the last JSON object of stdout."""
    candidates = [stdout.strip()]
    candidates.extend(
        line for line in reversed(stdout.splitlines()) if line.lstrip().startswith("{")
    )

    for text in candidates:
        try:
            payload = json.loads(text)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload

    return None


class Testinfra:
    __test__ = False

    def __init__(
        self,
        timeout: float,
        test_vectors: Path | None = None,
        root: Path | None = None,
        command_prefix: Sequence[str] = (),
    ):
        self.timeout = timeout
        self.test_vectors = test_vectors
        self.root = root or default_testinfra_root()
        # e.g. the apptainer command to run the evaluation in a container
        self.command_prefix = list(command_prefix)

    def run_tests(
        self,
        timeout: float | None = None,
        cwd: Path | None = None,
    ) -> tuple[ImmutableTestsResult, str]:
        payload, error = self.evaluate(timeout=timeout, cwd=cwd)
        if payload is None:
            return ImmutableTestsResult(res_data=TestsResultItem()), error

        if "status" not in payload:
            msg = "testinfra result has no 'status': is test_infrastructure too old?"
            logger.error(msg)
            return ImmutableTestsResult(res_data=TestsResultItem()), msg

        try:
            item = parse_evaluation(payload)
        except ValueError as e:
            logger.error(str(e))
            return ImmutableTestsResult(res_data=TestsResultItem()), str(e)

        return ImmutableTestsResult(res_data=item), ""

    def evaluate(
        self,
        timeout: float | None = None,
        cwd: Path | None = None,
    ) -> tuple[dict[str, Any] | None, str]:
        """The `EvaluationResult` of the project as testinfra printed it.

        None, together with the reason, when there is no evaluation.
        """
        timeout = timeout or self.timeout

        root = self.root.resolve()
        if not root.exists():
            msg = f"test_infrastructure root not found at {root}"
            logger.error(msg)
            return None, msg

        project_dir = (cwd if cwd else Path.cwd()).resolve()
        if not project_dir.is_dir():
            msg = f"project directory not found: {project_dir}"
            logger.error(msg)
            return None, msg

        cmd = [
            *self.command_prefix,
            "uv",
            "run",
            "--directory",
            str(root),
            "testinfra",
            "run",
            "--project-dir",
            str(project_dir),
            "--json",
        ]
        if self.test_vectors is not None:
            cmd.extend(["--test-vectors", str(self.test_vectors.resolve())])

        try:
            out = run_process(cmd, timeout)
        except Exception as e:
            logger.error("Exception occurred during testinfra run", exc_info=e)
            return None, str(e)

        if out.timed_out:
            msg = f"testinfra timed out after {timeout}s"
            logger.warning(msg)
            return None, msg

        payload = _find_json(out.stdout)
        if payload is None:
            msg = (
                f"testinfra produced no JSON (exit status {out.returncode}):\n"
                f"{out.stdout[-OUTPUT_TAIL_CHARS:].strip()}\n"
                f"{out.stderr[-OUTPUT_TAIL_CHARS:].strip()}"
            )
            logger.warning(msg)
            return None, msg

        return payload, ""


_TESTINFRA_DESCRIPTION = """\
Run the project's test vectors on the current Rust project and return results
and statistics.

Use this tool at the start to detect any pre-existing failures - if failures are
present before any changes, they are inherent to the project and do not need to
be resolved.

After making code changes, use this tool to verify that previously passing tests
still pass. If a change breaks a test, refine the change until it succeeds.

Always invoke this tool one last time at the end to confirm no additional tests
have been broken.

Returns a tuple (results_summary, error_message) where:
  - results_summary: test statistics (total, successes, failures, errors, skipped)
    plus details of any failing test cases, a project that does not build counts
    as an error.

  - error_message: non-empty string if the test runner invocation itself failed.
"""


class TestinfraAction(Action):
    """Input schema for the testinfra tool. No parameters needed."""

    __test__ = False


class TestinfraObservation(Observation):
    """Output schema for the testinfra tool."""

    __test__ = False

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

    def _shown_result(self) -> ImmutableTestsResult:
        """The result with at most `MAX_FAILING_SHOWN` failing test cases."""
        data = self.result.res_data
        failing = data.incorrect_testcases or []
        if len(failing) <= MAX_FAILING_SHOWN:
            return self.result

        hidden = len(failing) - MAX_FAILING_SHOWN
        note = {
            "name": "more",
            "failure": f"... and {hidden} more failing test cases not shown",
        }
        shown = data.model_copy(
            update={"incorrect_testcases": [*failing[:MAX_FAILING_SHOWN], note]}
        )
        return ImmutableTestsResult(res_data=shown)

    @property
    def to_llm_content(self) -> Sequence[TextContent]:
        return [
            TextContent(text=self._shown_result().format_readable() + "\n"),
            TextContent(text=self.error + "\n"),
        ]


class TestinfraExecutor(ToolExecutor):
    __test__ = False

    def __init__(
        self,
        timeout: float,
        test_vectors: Path | None = None,
        root: Path | None = None,
    ):
        self.tests = Testinfra(timeout, test_vectors, root)

    def __call__(self, action: TestinfraAction, conversation: object = None):
        result, error = self.tests.run_tests()
        return TestinfraObservation(result=result, error=error, is_error=bool(error))


class TestinfraTool(ToolDefinition[TestinfraAction, TestinfraObservation]):
    __test__ = False

    @classmethod
    def create(
        cls,
        executor: TestinfraExecutor,
    ) -> Sequence[TestinfraTool]:
        return [
            cls(
                description=_TESTINFRA_DESCRIPTION,
                action_type=TestinfraAction,
                observation_type=TestinfraObservation,
                executor=executor,
            )
        ]


def _make_testinfra_tools(
    conv_state,
    timeout: float,
    test_vectors: Path | None = None,
    root: Path | None = None,
) -> Sequence[ToolDefinition]:
    executor = TestinfraExecutor(timeout, test_vectors, root)
    return [
        *TestinfraTool.create(executor),
    ]


TESTINFRA_TOOLS = "testinfra_tools"
register_tool(TESTINFRA_TOOLS, _make_testinfra_tools)
