from __future__ import annotations

import subprocess

import pytest

from idm_agent.compile import (
    Compile,
    CompileExecutor,
    RefreshCompileLintsAction,
    RefreshCompileLintsObservation,
    RefreshCompileLintsTool,
    ViewCompileLintsAction,
    ViewCompileLintsObservation,
    ViewCompileLintsTool,
    _make_compile_tools,
)
from idm_agent.representation import CargoResult, CargoResultItemLint
from tests.idm_agent.conftest import (
    get_compiler_log,
    make_content,
    make_rustc_error,
    make_rustc_warning,
)


@pytest.fixture
def good_compiler_log_tuple() -> tuple[str, list[CargoResultItemLint]]:
    """
    Returns: cargo_process_output, base_list
    """

    log_str = "\n".join(
        [
            get_compiler_log(1, True, True, True, "warning", "warning_1"),
            get_compiler_log(2, True, True, True, "error", "error_1"),
            get_compiler_log(2, True, True, True, "warning", "warning_2"),
            get_compiler_log(1, True, True, True, "error", "error_2"),
            get_compiler_log(1, True, True, True, "warning", "warning_2"),
            get_compiler_log(2, True, True, True, "error", "error_3"),
        ]
    )

    base_list = [
        make_rustc_warning(1, 1, make_content(1)),
        make_rustc_error(2, 1, make_content(2)),
        make_rustc_warning(2, 2, make_content(2)),
        make_rustc_error(1, 2, make_content(1)),
        make_rustc_warning(1, 2, make_content(1)),
        make_rustc_error(2, 3, make_content(2)),
    ]

    return (log_str, base_list)


def test_Compile_init():
    release = True
    timeout = 300
    compile = Compile(release, timeout)
    assert compile.release == release
    assert compile.timeout == timeout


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
def test_compile__process_rendered_lints(postfix):
    compile = Compile(True, 300)

    exp = make_rustc_warning(1, 1, "content").rendered

    before = exp + postfix
    after = compile._process_rendered_lints(before)
    assert after == exp


def test_compile__collect_lints(good_compiler_log_tuple):
    comp_logs, exp_list = good_compiler_log_tuple
    compile = Compile(True, 300)

    lst = compile._collect_lints(comp_logs)
    assert lst == exp_list


def test_CompileToolSet_create_tools():
    tools = _make_compile_tools(None, release=True, timeout=300)
    assert len(tools) == 2
    assert isinstance(tools[0], RefreshCompileLintsTool)
    assert isinstance(tools[1], ViewCompileLintsTool)


def test_CompileToolSet_create_shared_executor():
    tools = _make_compile_tools(None, release=True, timeout=300)
    refresh_tool, view_tool = tools
    assert refresh_tool.executor is view_tool.executor
    assert isinstance(refresh_tool.executor, CompileExecutor)


def test_CompileToolSet_create_action_observation_types():
    tools = _make_compile_tools(None, release=True, timeout=300)
    refresh_tool, view_tool = tools
    assert refresh_tool.action_type is RefreshCompileLintsAction
    assert view_tool.action_type is ViewCompileLintsAction


def test_CompileExecutor_init():
    filter_keys = ["rustc"]
    executor = CompileExecutor(
        release=True,
        timeout=300,
        filter_keys=filter_keys,
    )

    assert executor.compile is not None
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
def test_RefreshCompileLintsTool_call(
    good_compiler_log_tuple,
    filter_keys,
    monkeypatch,
):
    compile_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    tools = _make_compile_tools(
        None,
        release=True,
        timeout=300,
        filter_keys=filter_keys,
    )
    refresh_tool = tools[0]
    executor: CompileExecutor = refresh_tool.executor  # type: ignore[assignment]

    observation: RefreshCompileLintsObservation = refresh_tool(
        RefreshCompileLintsAction()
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


def test_ViewCompileLintsTool_call_before_refresh():
    tools = _make_compile_tools(None, release=True, timeout=300)
    view_tool = tools[1]

    observation: ViewCompileLintsObservation = view_tool(
        ViewCompileLintsAction(offset=0, count=10)
    )  # type: ignore[assignment]

    assert observation.is_error
    assert observation.error == "Nothing to view"


@pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
@pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
def test_ViewCompileLintsTool_call_after_refresh(
    good_compiler_log_tuple,
    offset,
    count,
    monkeypatch,
):
    compile_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    tools = _make_compile_tools(None, release=True, timeout=300)
    refresh_tool, view_tool = tools

    # Run refresh first to populate executor.filtered_result
    refresh_tool(RefreshCompileLintsAction())

    observation: ViewCompileLintsObservation = view_tool(
        ViewCompileLintsAction(offset=offset, count=count)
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
