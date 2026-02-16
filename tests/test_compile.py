import subprocess

import pytest

from agent.compile import Compile, CompileTools
from agent.representation import CargoResultBase


@pytest.fixture
def good_compiler_log_tuple(get_compiler_log, get_parsed_row) -> tuple[str, list[dict]]:
    """
    Returns: cargo_process_output, base_list, file_base_list, file_count_list
    """

    log_str = "\n".join(
        [
            get_compiler_log(True, True, "warning", "unused_mut", "file_1"),
            get_compiler_log(True, True, "error", "E017", "file_2"),
            get_compiler_log(True, True, "warning", "unused_parens", "file_2"),
            get_compiler_log(True, True, "error", "E042", "file_1"),
            get_compiler_log(True, True, "warning", "unused_parens", "file_1"),
            get_compiler_log(True, True, "error", "E093", "file_2"),
        ]
    )

    base_list = [
        get_parsed_row("rustc::warning::unused_mut", "file_1", True),
        get_parsed_row("rustc::error::E017", "file_2", True),
        get_parsed_row("rustc::warning::unused_parens", "file_2", True),
        get_parsed_row("rustc::error::E042", "file_1", True),
        get_parsed_row("rustc::warning::unused_parens", "file_1", True),
        get_parsed_row("rustc::error::E093", "file_2", True),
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
def test_compile__process_rendered_lints(postfix, get_parsed_row):
    compile = Compile(True, 300)

    exp = get_parsed_row("tag", "file", True)["rendered"]

    before = exp + postfix
    after = compile._process_rendered_lints(before)
    assert after == exp


def test_compile__collect_lints(good_compiler_log_tuple):
    comp_logs, exp_list = good_compiler_log_tuple
    compile = Compile(True, 300)

    lst = compile._collect_lints(comp_logs)
    assert lst == exp_list


def test_CompileTools_init():
    release = True
    timeout = 300
    compile_tools = CompileTools(release, timeout)

    assert compile_tools.compile is not None
    assert compile_tools.compile.release == release
    assert compile_tools.compile.timeout == timeout
    assert compile_tools.filter_keys == []
    assert compile_tools.res_file_base is None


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
def test_CompileTools_refresh_compile_lints(
    good_compiler_log_tuple,
    filter_keys,
    filter_base_list,
    monkeypatch,
):
    compile_out, base_list = good_compiler_log_tuple

    def filter_list(lst, filename):
        return [item for item in lst if item.get("filename") == filename]

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    release = True
    timeout = 300
    filtered_list = filter_base_list(base_list, filter_keys)

    compile_tools = CompileTools(release, timeout, filter_keys)
    dct_str, err = compile_tools.refresh_compile_lints()  # type: ignore

    assert not err
    assert compile_tools.res_file_base is not None
    assert compile_tools.res_file_base.res_data == filtered_list

    crf = CargoResultBase(filtered_list)
    assert dct_str == crf.format_readable(format="file_count")


@pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
@pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
def test_compileTools_view_compile_lints(
    good_compiler_log_tuple,
    filter_base_list,
    offset,
    count,
    monkeypatch,
):
    compile_out, base_list = good_compiler_log_tuple

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    flt_keys = []
    release = True
    timeout = 300

    filtered_list = filter_base_list(base_list, flt_keys, offset, count)

    compile_tools = CompileTools(release, timeout)
    v_dct_str, err = compile_tools.view_compile_lints(offset=offset, count=count)  # type: ignore
    assert v_dct_str == "" and err == "Nothing to view"

    _, err = compile_tools.refresh_compile_lints()  # type: ignore
    assert not err

    v_dct_str, err = compile_tools.view_compile_lints(offset=offset, count=count)  # type: ignore

    assert not err
    assert compile_tools.res_file_base is not None
    assert compile_tools.res_file_base.res_data == base_list

    crf = CargoResultBase(filtered_list)
    assert v_dct_str == crf.format_readable(format="file_base")
