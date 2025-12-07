import argparse
import json
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from strands.tools import tool

from utils import format_pair, getLogger, setLevel

logger = getLogger(__name__)


def format(dct: dict) -> str:
    res = json.dumps(dct, indent=2)
    return res.encode().decode("unicode-escape")


def parse_xml(xml_path: str, test_vectors_path: str) -> dict[str, any]:
    xml_path = Path(xml_path)

    if not xml_path.exists():
        return {"error": f"File not found: {xml_path}"}

    with open(xml_path, "rt") as fp:
        xmlsoup = BeautifulSoup(fp, "xml")

    tests_attr = "tests"
    known_attrs = ["errors", "failures", "skipped"]
    ignore_test_names = ["configure", "build", "execution"]

    ret_dct = {}

    testsuites = list(xmlsoup.testsuites.find_all("testsuite"))
    assert len(testsuites) == 1, f"Testsuites of len {len(testsuites)}"
    testsuite = xmlsoup.testsuite

    ret_dct[tests_attr] = int(testsuite[tests_attr])
    successes = ret_dct[tests_attr]
    for attr in known_attrs:
        val = int(testsuite[attr])
        ret_dct[attr] = val
        successes -= val
    ret_dct["successes"] = successes

    for testcase in xmlsoup.testsuites.find_all("testcase"):
        incorrect_soup = testcase.find("failure")
        if not incorrect_soup:
            continue

        ret_dct.setdefault("incorrect_testcases", [])

        test_name = testcase["name"]
        test_vector_path = f"{test_vectors_path}/{test_name}.json"

        test_dct = {
            "name": test_name,
            incorrect_soup.name: incorrect_soup["message"],
        }

        if test_name not in ignore_test_names:
            with open(test_vector_path, "rt") as fp:
                test_vector_dct = json.load(fp)
                test_dct.update(test_vector_dct)

        ret_dct["incorrect_testcases"].append(test_dct)

    return ret_dct


def run_tests(timeout: int = 300) -> tuple[dict[str, any], str]:
    script = "run_tests"
    script_path = shutil.which(script)

    if script_path is None:
        msg = f"Internal error: Script not found in PATH: {script}"
        logger.error(msg)
        return "", msg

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
        return parse_xml(res_xml, test_vectors_path), ""

    except subprocess.CalledProcessError as e:
        logger.warning(f"run_tests terminated with return code: {e.returncode}")
        return {"stdout": e.stdout}, str(e.stderr.strip())

    except Exception as e:
        logger.error("Exception occured during run_tests", exc_info=e)
        return {}, str(e)

    finally:
        Path(res_xml).unlink(missing_ok=True)


def create_tests_tool(
    timeout: int,
):
    @tool
    def tests_tool() -> tuple[str, str]:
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
        dct, err = run_tests(timeout)
        return format(dct), err

    return tests_tool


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
        "--debug",
        action="store_true",
        help="enable debug logging",
    )

    return parser


if __name__ == "__main__":
    from os import chdir

    parser = get_parser()
    args = parser.parse_args()

    if args.debug:
        setLevel(logger, "DEBUG")

    chdir(args.project_dir)

    dct, err = run_tests()

    pair = (format(dct), err)
    print(format_pair(pair))
