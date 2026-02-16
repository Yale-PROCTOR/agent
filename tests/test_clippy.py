import subprocess

import pytest

from agent.clippy import Clippy, ClippyTools
from agent.clippy_lint_map import ClippyLintMap
from agent.representation import CargoResultBase


@pytest.fixture(scope="module")
def lint_to_group_dct():
    return ClippyLintMap().load_lint_to_group()


@pytest.fixture
def good_compiler_log_tuple(get_compiler_log, get_parsed_row) -> tuple[str, list[dict]]:
    """
    Returns: clippy_process_output, base_list
    """

    log_str = "\n".join(
        [
            get_compiler_log(True, True, "warning", "unused_mut", "file_1"),
            get_compiler_log(True, True, "warning", "unused_parens", "file_2"),
            get_compiler_log(True, True, "error", "E042", "file_1"),
            get_compiler_log(True, True, "style", "clippy::cmp_null", "file_1"),
            get_compiler_log(True, True, "style", "clippy::cmp_null", "file_2"),
            get_compiler_log(True, True, "perf", "clippy::boxed_local", "file_2"),
        ]
    )

    base_list = [
        get_parsed_row("rustc::warning::unused_mut", "file_1", True),
        get_parsed_row("rustc::warning::unused_parens", "file_2", True),
        get_parsed_row("rustc::error::E042", "file_1", True),
        get_parsed_row("clippy::style::cmp_null", "file_1", True),
        get_parsed_row("clippy::style::cmp_null", "file_2", True),
        get_parsed_row("clippy::perf::boxed_local", "file_2", True),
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
def test_Clippy__process_rendered_lints(postfix, lint_to_group_dct, get_parsed_row):
    clippy = Clippy(lint_to_group_dct, 300)

    exp = get_parsed_row("tag", "file", True)["rendered"]

    before = exp + postfix
    after = clippy._process_rendered_lints(before)
    assert after == exp


def test_Clippy__collect_lints(lint_to_group_dct, good_compiler_log_tuple):
    comp_logs, exp_list = good_compiler_log_tuple
    clippy = Clippy(lint_to_group_dct, 300)

    lst = clippy._collect_lints(comp_logs, lint_to_group_dct)
    assert lst == exp_list


def test_ClippyTools_init(lint_to_group_dct):
    timeout = 300
    clippy_tools = ClippyTools(lint_to_group_dct, timeout)

    assert clippy_tools.clippy is not None
    assert clippy_tools.clippy.lint_to_group_dct is lint_to_group_dct
    assert clippy_tools.clippy.timeout == timeout
    assert clippy_tools.filter_keys == []
    assert clippy_tools.res_file_base is None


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
def test_ClippyTools_refresh_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    filter_keys,
    filter_base_list,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    timeout = 300
    filtered_list = filter_base_list(base_list, filter_keys)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filter_keys)
    dct_str, err = clippy_tools.refresh_clippy_lints()  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_data == filtered_list

    crf = CargoResultBase(filtered_list)
    assert dct_str == crf.format_readable(format="file_count")


@pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
@pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
def test_ClippyTools_view_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    filter_base_list,
    offset,
    count,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    timeout = 300
    flt_keys = []
    filtered_list = filter_base_list(base_list, flt_keys, offset, count)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout)
    v_dct_str, err = clippy_tools.view_clippy_lints(offset=offset, count=count)  # type: ignore
    assert v_dct_str == "" and err == "Nothing to view"

    _, err = clippy_tools.refresh_clippy_lints()  # type: ignore
    assert not err

    v_dct_str, err = clippy_tools.view_clippy_lints(offset=offset, count=count)  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_data == base_list

    crf = CargoResultBase(filtered_list)
    assert v_dct_str == crf.format_readable(format="file_base")
