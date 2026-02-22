import argparse
import json
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from strands.tools import tool

from agent.representation import TestsResult
from agent.utils import getLogger

logger = getLogger(__name__)


class Tests:
    __test__ = False

    empty_result_dct = {
        "errors": -1,
        "failures": -1,
        "skipped": -1,
        "successes": -1,
        "total": -1,
    }

    def __init__(self, timeout: float):
        self.timeout = timeout

    def _parse_xml(self, xml_path: Path, test_vectors_path: Path) -> dict[str, int]:
        if not xml_path.exists():
            raise FileNotFoundError(xml_path)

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

        return ret_dct

    def run_tests(self, timeout: float | None = None) -> tuple[TestsResult, str]:
        timeout = timeout or self.timeout

        script = "run_tests"
        script_path = shutil.which(script)

        if script_path is None:
            msg = f"Internal error: Script not found in PATH: {script}"
            logger.error(msg)
            return TestsResult(self.empty_result_dct), msg

        test_vectors_path = "../test_vectors"
        res_xml = ".tests.xml"
        args = [script_path, ".", res_xml, "--verbose"]

        try:
            subprocess.run(
                args,
                timeout=timeout,
                check=True,
                capture_output=True,
                text=True,
            )
            res_dct = self._parse_xml(Path(res_xml), Path(test_vectors_path))
            error = ""

        except subprocess.CalledProcessError as e:
            logger.warning(f"run_tests terminated with return code: {e.returncode}")
            res_dct = {"stdout": e.stdout}
            error = str(e.stderr.strip())

        except Exception as e:
            logger.error("Exception occurred during run_tests", exc_info=e)
            res_dct = {}
            error = str(e)

        finally:
            Path(res_xml).unlink(missing_ok=True)

        return TestsResult(res_dct), error


class TestsTools:
    __test__ = False

    def __init__(self, timeout: float):
        self.tests = Tests(timeout)

    run_tests_prompt = """\
    >> run_tests <<

    - Use the `run_tests` tool in the beginning in order to check if there are
    any incorrect test cases. If there are, then you do not have to
    resolve them, because they are inherent to the initial project state.

    - Use the `run_tests` in order to check that the end-to-end
    tests pass. In case you make a change that breaks an already passing test,
    then refine your changes until the test succeeds.

    - In the end, always invoke the `run_tests` one last time, in order
    to verify that there are no additional failing tests."""

    @tool
    def run_tests(self) -> tuple[str, str]:
        """
        Run end-to-end tests on the current Rust project.

        Use this tool to check if the end-to-end tests pass.

        Some failures might exist before in the current project. In order
        to detect those, run this tool once in the beginning before any
        modifications to the project.

        Returns:
            A tuple of two strings:
                1) A string with the dictionary of the run results and statistics.
                Additionally, only the incorrect test cases are provided.

                2) An optional error message indicating that the cargo build
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        res_tests, err = self.tests.run_tests()
        return res_tests.format_readable(), err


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
    from os import chdir

    from agent.representation import print_exit_on_error
    from agent.utils import setLevel

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    tests = Tests(args.timeout)
    chdir(args.project_dir)

    res_tests, err = tests.run_tests()
    print_exit_on_error(res_tests, err)

    print(res_tests.format_readable())


if __name__ == "__main__":
    main()
