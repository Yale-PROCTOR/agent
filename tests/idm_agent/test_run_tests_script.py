from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from idm_agent.run_tests_script import (
    RunTestsScript,
    RunTestsScriptAction,
    RunTestsScriptExecutor,
    RunTestsScriptObservation,
    RunTestsScriptTool,
    _make_run_tests_script_tools,
)


@pytest.fixture
def good_test_xml():
    return """\
<?xml version='1.0' encoding='utf-8'>
<testsuites name="Tests" tests="N" failures="F" errors="E" skipped="S">
  <testsuite name="Public-Tests/foo/bar" tests="N" failures="F" errors="E" skipped="S">
    <testcase name="configure" classname="Public-Tests/foo"/>
    <testcase name="build" classname="Public-Tests/foo"/>
    <testcase name="execution" classname="Public-Tests/foo/bar">
      <!-- Only present if an execution error occurs -->
    </testcase>
    <!-- Passed vectors have no child element -->
    <testcase name="vector_name" classname="Public-Tests/foo/bar"/>
    <testcase name="vector_name" classname="Public-Tests/foo/bar">
      <failure message="...">
      <!-- Only present if a given test vector fails -->
      </failure>
    </testcase>
    <testcase name="vector_name" classname="Public-Tests/foo/bar">
      <!-- Only present if a given test vector is skipped (for instance, due to UB) -->
      <skipped message="..."/>
    </testcase>
  </testsuite>
</testsuites>
"""


@pytest.fixture
def make_test_xml():
    def make_execution_error(idx: int) -> str:
        return f"""\
            <testcase name="execution_{idx}" classname="clsname">
            </testcase>"""

    def make_passed_vector(idx: int) -> str:
        return f"""\
            <testcase name="passed_vector_{idx}" classname="clsname"/>"""

    def make_failed_vector(idx: int) -> str:
        return f"""\
            <testcase name="failed_vector_{idx}" classname="clsname">
              <failure message="failure_message_{idx}">
              </failure>
            </testcase>"""

    def make_skipped_vector(idx: int) -> str:
        return f"""\
            <testcase name="skipped_vector_{idx}" classname="clsname">
              <skipped message="skipped_message_{idx}"/>
            </testcase>"""

    def make_wrapper_template() -> str:
        return """\
        <testsuites name="Tests" tests="{tests}" failures="{failures}" errors="{errors}" skipped="{skipped}">
          <testsuite name="clsname" tests="{tests}" failures="{failures}" errors="{errors}" skipped="{skipped}">
            <testcase name="configure" classname="clsname"/>
            <testcase name="build" classname="clsname"/>
            {inner_content}
          </testsuite>
        </testsuites>
        """  # noqa: E501

    def _make_test_xml(tests: int, failures: int, errors: int, skipped: int) -> str:
        successes = tests - failures - errors - skipped
        assert successes >= 0

        def make_vectors(func, num):
            return "\n".join([func(idx) for idx in range(num)])

        inner_content = ""
        for func, num in [
            (make_passed_vector, successes),
            (make_failed_vector, failures),
            (make_execution_error, errors),
            (make_skipped_vector, skipped),
        ]:
            inner_content += make_vectors(func, num) + "\n"
        inner_content = inner_content.lstrip()

        return make_wrapper_template().format(
            tests=tests,
            failures=failures,
            errors=errors,
            skipped=skipped,
            inner_content=inner_content,
        )

    return _make_test_xml


def test_Tests_init():
    timeout = 300
    tests = RunTestsScript(timeout)
    assert tests.timeout == timeout


@pytest.mark.parametrize(
    ["tests", "failures", "errors", "skipped"],
    [
        (10, 0, 0, 0),
        (10, 1, 0, 0),
        (10, 0, 1, 0),
        (10, 0, 0, 1),
        (10, 3, 3, 3),
        (10, 2, 3, 4),
        (10, 10, 0, 0),
        (10, 0, 10, 0),
        (10, 0, 0, 10),
    ],
)
def test_Tests__parse_xml(tests, failures, errors, skipped, make_test_xml, monkeypatch):
    xml_str = make_test_xml(tests, failures, errors, skipped)
    dummy_xml_path = Path("xml_path")
    dummy_test_vectors_path = Path("test_vectors_path")

    def mock_open(self, *_args, **_kwargs):
        ret = ""
        if self.name == dummy_xml_path.name:
            # mock xml open
            ret = xml_str
        elif self.parent.name == dummy_test_vectors_path.name:
            # mock json open
            ret = json.dumps({"name": self.name, "info": "information"})
        return io.StringIO(ret)

    monkeypatch.setattr(Path, "open", mock_open)
    monkeypatch.setattr(Path, "exists", lambda _: True)

    _tests = RunTestsScript(300)
    item = _tests._parse_xml(dummy_xml_path, dummy_test_vectors_path)

    assert item.tests == tests
    assert item.failures == failures
    assert item.errors == errors
    assert item.skipped == skipped

    if failures <= 0:
        assert item.incorrect_testcases is None

    elif failures > 0:
        assert item.incorrect_testcases is not None
        inc_tests_list = item.incorrect_testcases

        assert isinstance(inc_tests_list, list)
        assert len(inc_tests_list) > 0

        for inc_test in inc_tests_list:
            assert isinstance(inc_test, dict)
            assert "failure" in inc_test


def test_TestsToolSet_create_tools():
    tools = _make_run_tests_script_tools(None, timeout=300)
    assert len(tools) == 1
    assert isinstance(tools[0], RunTestsScriptTool)


def test_TestsToolSet_create_executor():
    tools = _make_run_tests_script_tools(None, timeout=300)
    assert isinstance(tools[0].executor, RunTestsScriptExecutor)


def test_TestsToolSet_create_action_observation_types():
    tools = _make_run_tests_script_tools(None, timeout=300)
    assert tools[0].action_type is RunTestsScriptAction


def test_RunTestsScriptExecutor_init():
    executor = RunTestsScriptExecutor(timeout=300)
    assert isinstance(executor.tests, RunTestsScript)
    assert executor.tests.timeout == 300


@pytest.mark.parametrize(
    ["tests", "failures", "errors", "skipped"],
    [
        (10, 0, 0, 0),
        (10, 1, 0, 0),
        (10, 0, 1, 0),
        (10, 0, 0, 1),
        (10, 3, 3, 3),
        (10, 2, 3, 4),
        (10, 10, 0, 0),
        (10, 0, 10, 0),
        (10, 0, 0, 10),
    ],
)
def test_RunTestsScriptTool_call(
    tests, failures, errors, skipped, make_test_xml, monkeypatch
):
    xml_str = make_test_xml(tests, failures, errors, skipped)
    dummy_xml_path = Path("xml_path")
    dummy_test_vectors_path = Path("test_vectors_path")

    tool_list = _make_run_tests_script_tools(None, timeout=300)
    run_tests_tool = tool_list[0]
    executor: RunTestsScriptExecutor = run_tests_tool.executor  # type: ignore[assignment]

    original_parse_xml = executor.tests._parse_xml

    def wrap_parse_xml(*_):
        return original_parse_xml(dummy_xml_path, dummy_test_vectors_path)

    def mock_open(self, *_args, **_kwargs):
        ret = ""
        if self.name == dummy_xml_path.name:
            ret = xml_str
        elif self.parent.name == dummy_test_vectors_path.name:
            ret = json.dumps({"name": self.name, "info": "information"})
        return io.StringIO(ret)

    monkeypatch.setattr(shutil, "which", lambda _: "script_path")
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(RunTestsScript, "_parse_xml", wrap_parse_xml)
    monkeypatch.setattr(Path, "open", mock_open)
    monkeypatch.setattr(Path, "exists", lambda _: True)

    observation: RunTestsScriptObservation = run_tests_tool(RunTestsScriptAction())  # type: ignore[assignment]

    assert not observation.is_error
    assert observation.error == ""

    expected_res = observation.result.format_readable() + "\n"
    expected_err = "\n"
    llm_content = observation.to_llm_content
    assert len(llm_content) == 2
    assert llm_content[0].text == expected_res
    assert llm_content[1].text == expected_err
