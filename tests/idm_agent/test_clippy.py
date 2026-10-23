from __future__ import annotations

import subprocess

import pytest

from idm_agent.clippy import (
    Clippy,
    ClippyExecutor,
    RefreshClippyLintsAction,
    RefreshClippyLintsObservation,
    RefreshClippyLintsTool,
    ViewClippyLintsAction,
    ViewClippyLintsObservation,
    ViewClippyLintsTool,
    _make_clippy_tools,
)
from idm_agent.representation import CargoResult, CargoResultItemLint
from tests.idm_agent.conftest import (
    get_compiler_log,
    make_clippy_lint,
    make_content,
    make_rustc_error,
    make_rustc_warning,
)


@pytest.fixture(scope="module")
def lint_to_group_dct() -> dict:
    return {
        "lint_g1_1": "group_1",
        "lint_g2_2": "group_2",
    }


@pytest.fixture
def good_compiler_log_tuple() -> tuple[str, list[CargoResultItemLint]]:
    """
    Returns: clippy_process_output, base_list
    """

    log_str = "\n".join(
        [
            get_compiler_log(1, True, True, True, "warning", "warning_1"),
            get_compiler_log(2, True, True, True, "warning", "warning_2"),
            get_compiler_log(1, True, True, True, "error", "error_1"),
            get_compiler_log(1, True, True, True, "group_1", "clippy::lint_g1_1"),
            get_compiler_log(2, True, True, True, "group_1", "clippy::lint_g1_1"),
            get_compiler_log(2, True, True, True, "group_2", "clippy::lint_g2_2"),
        ]
    )

    base_list = [
        make_rustc_warning(1, 1, make_content(1)),
        make_rustc_warning(2, 2, make_content(2)),
        make_rustc_error(1, 1, make_content(1)),
        make_clippy_lint(1, 1, 1, make_content(1)),
        make_clippy_lint(2, 1, 1, make_content(2)),
        make_clippy_lint(2, 2, 2, make_content(2)),
    ]

    return (log_str, base_list)


def test_Clippy_init_and_lint_group_dct(lint_to_group_dct):
    timeout = 300
    clippy = Clippy(lint_to_group_dct, timeout)
    assert clippy.lint_to_group_dct is lint_to_group_dct
    assert clippy.timeout == timeout


@pytest.mark.parametrize(
    "postfix",
    [
        "\n= help: try the following...",
        "\n  = help: try the following...",
        "\n\n  = help: try the following...",
        "\n= note: try the following...",
        "\n  = note: try the following...",
        "\n\n  = note: try the following...",
    ],
)
def test_Clippy__process_rendered_lints(postfix, lint_to_group_dct):
    clippy = Clippy(lint_to_group_dct, 300)

    exp = make_rustc_warning(1, 1, "content").rendered

    before = exp + postfix
    after = clippy._process_rendered_lints(before)
    assert after == exp


def test_Clippy__collect_lints(lint_to_group_dct, good_compiler_log_tuple):
    comp_logs, exp_list = good_compiler_log_tuple
    clippy = Clippy(lint_to_group_dct, 300)

    lst = clippy._collect_lints(comp_logs, lint_to_group_dct)
    assert lst == exp_list


def test_ClippyToolSet_create_tools(lint_to_group_dct):
    tools = _make_clippy_tools(None, lint_to_group_dct=lint_to_group_dct, timeout=300)
    assert len(tools) == 2
    assert isinstance(tools[0], RefreshClippyLintsTool)
    assert isinstance(tools[1], ViewClippyLintsTool)


def test_ClippyToolSet_create_shared_executor(lint_to_group_dct):
    tools = _make_clippy_tools(None, lint_to_group_dct=lint_to_group_dct, timeout=300)
    refresh_tool, view_tool = tools
    assert refresh_tool.executor is view_tool.executor
    assert isinstance(refresh_tool.executor, ClippyExecutor)


def test_ClippyToolSet_create_action_observation_types(lint_to_group_dct):
    tools = _make_clippy_tools(None, lint_to_group_dct=lint_to_group_dct, timeout=300)
    refresh_tool, view_tool = tools
    assert refresh_tool.action_type is RefreshClippyLintsAction
    assert view_tool.action_type is ViewClippyLintsAction


def test_ClippyExecutor_init(lint_to_group_dct):
    filter_keys = ["clippy"]
    executor = ClippyExecutor(
        lint_to_group_dct=lint_to_group_dct,
        timeout=300,
        filter_keys=filter_keys,
    )

    assert executor.clippy is not None
    assert executor.filter_keys == filter_keys
    assert executor.filtered_result is None


@pytest.mark.parametrize(
    "filter_keys",
    [
        [],
        ["file_1"],
        ["file_2"],
        ["file_1", "rustc"],
        ["rustc", "file_1"],
        ["file_1", "rustc", "warning"],
        ["warning", "rustc", "file_1"],
        ["file_1", "rustc", "warning", "unused_mut"],
        ["rustc", "warning"],
        ["rustc"],
    ],
)
def test_RefreshClippyLintsTool_call(
    lint_to_group_dct,
    good_compiler_log_tuple,
    filter_keys,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    tools = _make_clippy_tools(
        None,
        lint_to_group_dct=lint_to_group_dct,
        timeout=300,
        filter_keys=filter_keys,
    )
    refresh_tool = tools[0]
    executor: ClippyExecutor = refresh_tool.executor  # type: ignore[assignment]

    observation: RefreshClippyLintsObservation = refresh_tool(
        RefreshClippyLintsAction()
    )  # type: ignore[assignment]

    filtered_res = CargoResult.from_merged(base_list).filter(filter_keys)

    # executor state updated
    assert executor.filtered_result is not None
    assert executor.filtered_result.res_data_lint == filtered_res.res_data_lint

    # structured fields on the observation
    assert observation.result.res_data_lint == filtered_res.res_data_lint
    assert observation.error == ""
    assert not observation.is_error

    expected_res = filtered_res.format_readable(format="file_count") + "\n"
    expected_err = "\n"

    llm_content = observation.to_llm_content
    assert len(llm_content) == 3
    assert llm_content[0].text == expected_res
    assert llm_content[1].text == expected_err
    assert isinstance(llm_content[2].text, str)


def test_ViewClippyLintsTool_call_before_refresh(lint_to_group_dct):
    tools = _make_clippy_tools(None, lint_to_group_dct=lint_to_group_dct, timeout=300)
    view_tool = tools[1]

    observation: ViewClippyLintsObservation = view_tool(
        ViewClippyLintsAction(offset=0, count=10)
    )  # type: ignore[assignment]

    assert observation.is_error
    assert observation.error == "Nothing to view"


@pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
@pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
def test_ViewClippyLintsTool_call_after_refresh(
    lint_to_group_dct,
    good_compiler_log_tuple,
    offset,
    count,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    tools = _make_clippy_tools(None, lint_to_group_dct=lint_to_group_dct, timeout=300)
    refresh_tool, view_tool = tools

    # Run refresh first to populate executor.res_file_base
    refresh_tool(RefreshClippyLintsAction())

    observation: ViewClippyLintsObservation = view_tool(
        ViewClippyLintsAction(offset=offset, count=count)
    )  # type: ignore[assignment]

    assert not observation.is_error
    assert observation.error == ""

    flt_keys: list[str] = []
    filtered_res = CargoResult.from_merged(base_list).filter(flt_keys, offset, count)

    # structured field
    assert observation.result.res_data_lint == filtered_res.res_data_lint

    expected_res = filtered_res.format_readable(format="file_base") + "\n"
    expected_err = "\n"

    llm_content = observation.to_llm_content
    assert len(llm_content) == 2
    assert llm_content[0].text == expected_res
    assert llm_content[1].text == expected_err
