# DEPRECATED: superseded by `idm_agent.testinfra`, which runs the project's tests
# through test_infrastructure. Kept for reference and manual use only: it is not
# wired into `init_stage_participants`, `BaseAgent.available_tool_names` or the CLI
# choices.
#
# It wraps the external Test-Corpus `run_tests` script and parses its JUnit XML report.

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from bs4 import BeautifulSoup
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


class RunTestsScript:
    __test__ = False

    def __init__(self, timeout: float):
        self.timeout = timeout

    def _parse_xml(self, xml_path: Path, test_vectors_path: Path) -> TestsResultItem:
        if not xml_path.exists():
            logger.warning(f"File not found: {xml_path}")
            return TestsResultItem()

        with xml_path.open("rt") as fp:
            xmlsoup = BeautifulSoup(fp, "xml")

        tests_attr = "tests"
        known_attrs = ["errors", "failures", "skipped"]
        ignore_test_names = ["configure", "build", "execution"]

        ret_dct = {}

        assert xmlsoup.testsuites is not None

        testsuites = list(xmlsoup.testsuites.find_all("testsuite"))
        assert len(testsuites) == 1, f"Testsuites of len {len(testsuites)}"

        testsuite = xmlsoup.testsuite
        assert testsuite is not None

        ret_dct[tests_attr] = int(str(testsuite[tests_attr]))
        successes = ret_dct[tests_attr]
        for attr in known_attrs:
            val = int(str(testsuite[attr]))
            ret_dct[attr] = val
            successes -= val
        ret_dct["successes"] = successes

        for testcase in xmlsoup.testsuites.find_all("testcase"):
            incorrect_soup = testcase.find("failure")
            if not incorrect_soup:
                continue

            ret_dct.setdefault("incorrect_testcases", [])

            test_name = testcase["name"]
            test_vector_path = test_vectors_path / f"{test_name}.json"

            test_dct = {
                "name": test_name,
                incorrect_soup.name: incorrect_soup["message"],
            }

            if test_name not in ignore_test_names:
                with test_vector_path.open("rt") as fp:
                    test_vector_dct = json.load(fp)
                    test_dct.update(test_vector_dct)

            ret_dct["incorrect_testcases"].append(test_dct)

        return TestsResultItem(**ret_dct)

    def run_tests(
        self,
        timeout: float | None = None,
        cwd: Path | None = None,
    ) -> tuple[ImmutableTestsResult, str]:
        timeout = timeout or self.timeout

        script = "run_tests"
        script_path = shutil.which(script)

        if script_path is None:
            msg = f"Internal error: Script not found in PATH: {script}"
            logger.error(msg)
            return ImmutableTestsResult(res_data=TestsResultItem()), msg

        cwd_path = cwd if cwd else Path.cwd()

        if not (cwd_path / "Cargo.toml").exists():
            msg = f"Cargo.toml not found in {cwd_path}"
            logger.error(msg)
            return ImmutableTestsResult(res_data=TestsResultItem()), msg

        test_vectors_path = cwd_path / "../test_vectors"
        res_xml = ".tests.xml"
        res_xml_path = cwd_path / res_xml
        args = [script_path, ".", res_xml, "--verbose"]

        try:
            subprocess.run(
                args,
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
                cwd=cwd,
            )
            res_item = self._parse_xml(res_xml_path, test_vectors_path)
            error = ""

        except subprocess.CalledProcessError as e:
            logger.warning(f"run_tests terminated with return code: {e.returncode}")
            res_item = TestsResultItem()
            error = f"{e.stdout.strip()}\n{e.stderr.strip()}"

        except Exception as e:
            logger.error("Exception occurred during run_tests", exc_info=e)
            res_item = TestsResultItem()
            error = str(e)

        finally:
            res_xml_path.unlink(missing_ok=True)

        return ImmutableTestsResult(res_data=res_item), error


_RUN_TESTS_DESCRIPTION = """\
Run end-to-end tests on the current Rust project and return results and statistics.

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


class RunTestsScriptAction(Action):
    """Input schema for the run_tests tool. No parameters needed."""


class RunTestsScriptObservation(Observation):
    """Output schema for the run_tests tool."""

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


class RunTestsScriptExecutor(ToolExecutor):
    def __init__(self, timeout: float):
        self.tests = RunTestsScript(timeout)

    def __call__(self, action: RunTestsScriptAction, conversation: object = None):
        result, error = self.tests.run_tests()
        return RunTestsScriptObservation(
            result=result, error=error, is_error=bool(error)
        )


class RunTestsScriptTool(
    ToolDefinition[RunTestsScriptAction, RunTestsScriptObservation]
):
    @classmethod
    def create(
        cls,
        executor: RunTestsScriptExecutor,
    ) -> Sequence[RunTestsScriptTool]:
        return [
            cls(
                description=_RUN_TESTS_DESCRIPTION,
                action_type=RunTestsScriptAction,
                observation_type=RunTestsScriptObservation,
                executor=executor,
            )
        ]


def _make_run_tests_script_tools(
    conv_state,
    timeout: float,
) -> Sequence[ToolDefinition]:
    executor = RunTestsScriptExecutor(timeout)
    return [
        *RunTestsScriptTool.create(executor),
    ]


RUN_TESTS_SCRIPT_TOOLS = "run_tests_script_tools"
register_tool(RUN_TESTS_SCRIPT_TOOLS, _make_run_tests_script_tools)


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options] project_dir",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "project_dir",
        type=str,
        help="the directory of the Rust project",
    )

    parser.add_argument(
        "--timeout",
        default=300,
        help="timeout (sec) of the test invocation",
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


def main():

    from idm_agent.representation import print_exit_on_error
    from idm_agent.utils import setLevel

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    tests = RunTestsScript(args.timeout)

    res_tests, err = tests.run_tests(cwd=args.project_dir)
    print_exit_on_error(res_tests, err)

    print(res_tests.format_readable())


if __name__ == "__main__":
    main()
