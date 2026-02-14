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
    filename = "file_1"
    timeout = 300
    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)

    assert clippy_tools.clippy is not None
    assert clippy_tools.clippy.lint_to_group_dct is lint_to_group_dct
    assert clippy_tools.clippy.timeout == timeout
    assert clippy_tools.filename == filename
    assert clippy_tools.res_file_base is None


def test_ClippyTools_refresh_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def filter_list(lst, filename):
        return [item for item in lst if item.get("filename") == filename]

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    filename = "file_1"
    timeout = 300
    filtered_list = filter_list(base_list, filename)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)
    dct_str, err = clippy_tools.refresh_clippy_lints()  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_data == filtered_list

    crf = CargoResultBase(filtered_list)
    assert dct_str == crf.format_readable(format="file_count")


def test_ClippyTools_view_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    monkeypatch,
):
    clippy_out, base_list = good_compiler_log_tuple

    def filter_list(lst, filename):
        return [item for item in lst if item.get("filename") == filename]

    def view_filter(lst, filename, k0, k1, k2):
        tag_match = f"{k0}::{k1}::{k2}"
        return [
            item
            for item in lst
            if item.get("filename") == filename and item.get("tag") == tag_match
        ]

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    k0 = "rustc"
    k1 = "warning"
    k2 = "unused_mut"
    filename = "file_1"
    timeout = 300

    filtered_list = filter_list(base_list, filename)
    view_filtered_list = view_filter(base_list, filename, k0, k1, k2)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)
    v_dct_str, err = clippy_tools.view_clippy_lints(k0=k0, k1=k1, k2=k2)  # type: ignore
    assert v_dct_str == "" and err == "Nothing to view"

    _, err = clippy_tools.refresh_clippy_lints()  # type: ignore
    assert not err

    v_dct_str, err = clippy_tools.view_clippy_lints(k0=k0, k1=k1, k2=k2)  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_data == filtered_list

    crf = CargoResultBase(view_filtered_list)
    assert v_dct_str == crf.format_readable(format="file_base")
