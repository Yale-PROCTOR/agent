import subprocess

import pytest

from agent.compile import Compile, CompileTools
from agent.representation import CargoResultCount, CargoResultFile


@pytest.fixture
def good_compiler_log_tuple(
    get_compiler_log, get_parsed_row
) -> tuple[str, dict, dict, dict]:
    """
    Returns: cargo_process_output, base_dct, file_base_dct, file_count_dct
    """
    return (
        "\n".join(
            [
                get_compiler_log(True, True, "warning", "unused_mut", "file_1"),
                get_compiler_log(True, True, "error", "E017", "file_2"),
                get_compiler_log(True, True, "warning", "unused_parens", "file_2"),
                get_compiler_log(True, True, "error", "E042", "file_1"),
                get_compiler_log(True, True, "warning", "unused_parens", "file_1"),
                get_compiler_log(True, True, "error", "E093", "file_2"),
            ]
        ),
        {
            "rustc": {
                "warning": {
                    "unused_mut": [get_parsed_row("file_1", True)],
                    "unused_parens": [
                        get_parsed_row("file_2", True),
                        get_parsed_row("file_1", True),
                    ],
                },
                "error": {
                    "E017": [get_parsed_row("file_2", True)],
                    "E042": [get_parsed_row("file_1", True)],
                    "E093": [get_parsed_row("file_2", True)],
                },
            },
        },
        {
            "file_1": {
                "rustc": {
                    "warning": {
                        "unused_mut": [get_parsed_row("file_1", True)],
                        "unused_parens": [get_parsed_row("file_1", True)],
                    },
                    "error": {"E042": [get_parsed_row("file_1", True)]},
                },
            },
            "file_2": {
                "rustc": {
                    "warning": {
                        "unused_parens": [get_parsed_row("file_2", True)],
                    },
                    "error": {
                        "E017": [get_parsed_row("file_2", True)],
                        "E093": [get_parsed_row("file_2", True)],
                    },
                },
            },
        },
        {
            "file_1": {
                "rustc": {
                    "warning": {"unused_mut": 1, "unused_parens": 1},
                    "error": {"E042": 1},
                },
            },
            "file_2": {
                "rustc": {
                    "warning": {"unused_parens": 1},
                    "error": {"E017": 1, "E093": 1},
                },
            },
        },
    )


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

    exp = get_parsed_row("file", True)["rendered"]

    before = exp + postfix
    after = compile._process_rendered_lints(before)
    assert after == exp


def test_compile__collect_clints(good_compiler_log_tuple):
    comp_logs, exp_dct, _, _ = good_compiler_log_tuple
    compile = Compile(True, 300)

    dct = compile._collect_lints(comp_logs)
    assert dct == exp_dct


def test_CompileTools_init():
    filename = "file_1"
    release = True
    timeout = 300
    compile_tools = CompileTools(release, timeout, filename)

    assert compile_tools.compile is not None
    assert compile_tools.compile.release == release
    assert compile_tools.compile.timeout == timeout
    assert compile_tools.filename == filename
    assert compile_tools.res_file_base is None


def test_CompileTools_refresh_compile_lints(good_compiler_log_tuple, monkeypatch):
    compile_out, _, file_base_dct, file_count_dct = good_compiler_log_tuple

    def filter(dct, filename):
        assert filename in dct
        return {filename: dct[filename]}

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    filename = "file_1"
    release = True
    timeout = 300
    filtered_file_base_dct = filter(file_base_dct, filename)
    filtered_file_count_dct = filter(file_count_dct, filename)

    compile_tools = CompileTools(release, timeout, filename)
    dct_str, err = compile_tools.refresh_compile_lints()  # type: ignore

    assert not err
    assert compile_tools.res_file_base is not None
    assert compile_tools.res_file_base.res_dct == filtered_file_base_dct
    crc = CargoResultCount(filtered_file_count_dct)
    assert dct_str == crc.format_readable()


def test_compileTools_view_compile_lints(good_compiler_log_tuple, monkeypatch):
    compile_out, _, file_base_dct, _ = good_compiler_log_tuple

    def r_filter(dct, filename):
        assert filename in dct
        return {filename: dct[filename]}

    def v_filter(dct, filename, k0, k1, k2):
        assert filename in dct
        assert k0 in dct[filename]
        assert k1 in dct[filename][k0]
        assert k2 in dct[filename][k0][k1]
        return {
            filename: {
                k0: {
                    k1: {
                        k2: dct[filename][k0][k1][k2],
                    },
                },
            },
        }

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, compile_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    k0 = "rustc"
    k1 = "warning"
    k2 = "unused_mut"
    filename = "file_1"
    release = True
    timeout = 300
    r_filtered_file_base_dct = r_filter(file_base_dct, filename)
    v_filtered_file_base_dct = v_filter(file_base_dct, filename, k0, k1, k2)

    compile_tools = CompileTools(release, timeout, filename)
    v_dct_str, err = compile_tools.view_compile_lints(k0=k0, k1=k1, k2=k2)  # type: ignore
    assert v_dct_str == "" and err == "Nothing to view"

    _, err = compile_tools.refresh_compile_lints()  # type: ignore
    v_dct_str, err = compile_tools.view_compile_lints(k0=k0, k1=k1, k2=k2)  # type: ignore

    assert not err
    assert compile_tools.res_file_base is not None
    assert compile_tools.res_file_base.res_dct == r_filtered_file_base_dct
    crf = CargoResultFile(v_filtered_file_base_dct, "file_base")
    assert v_dct_str == crf.format_readable()
