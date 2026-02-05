import json
import subprocess

import pytest

from agent.clippy import Clippy, ClippyTools
from agent.clippy_lint_map import ClippyLintMap
from agent.representation import CargoResultCount, CargoResultFile


@pytest.fixture(scope="module")
def lint_to_group_dct():
    return ClippyLintMap().load_lint_to_group()


@pytest.fixture
def get_compiler_log():
    def check_and_add(dct, enable, key, val):
        if enable:
            dct[key] = val

    def _get_compiler_log(
        has_mesage_dct: bool,
        has_code_dct: bool,
        level_content: str | None = "level|group",
        kind_content: str | None = "lint|clippy::lint",
        filename: str = "file",
        has_content: bool = True,
        reason: str = "compiler-message",
    ):
        """
        for rustc:
            - level: warning, error
            - kind: lint

        for clippy:
            - level: group
            - kind: clippy::lint
        """
        clog = {"reason": reason}

        message_dct = {}
        content = "content" if has_content else ""
        rendered_content = f"--> {filename}:17:42\n{content}\n"
        check_and_add(message_dct, has_content, "rendered", rendered_content)
        check_and_add(message_dct, level_content, "level", level_content)

        code_dct = {}
        check_and_add(code_dct, kind_content, "code", kind_content)

        check_and_add(message_dct, has_code_dct, "code", code_dct)
        check_and_add(clog, has_mesage_dct, "message", message_dct)

        return json.dumps(clog)

    return _get_compiler_log


def get_parsed_row(file: str, has_content: bool):
    row = {"filename": file}
    if has_content:
        row["rendered"] = f"--> {file}:17:42\ncontent"
    return row


@pytest.fixture
def good_compiler_log_tuple(get_compiler_log) -> tuple[str, dict, dict, dict]:
    """
    Returns: clippy_process_output, base_dct, file_base_dct, file_count_dct
    """
    return (
        "\n".join(
            [
                get_compiler_log(True, True, "warning", "unused_mut", "file_1"),
                get_compiler_log(True, True, "warning", "unused_parens", "file_2"),
                get_compiler_log(True, True, "error", "E042", "file_1"),
                get_compiler_log(True, True, "style", "clippy::cmp_null", "file_1"),
                get_compiler_log(True, True, "style", "clippy::cmp_null", "file_2"),
                get_compiler_log(True, True, "perf", "clippy::boxed_local", "file_2"),
            ]
        ),
        {
            "rustc": {
                "warning": {
                    "unused_mut": [get_parsed_row("file_1", True)],
                    "unused_parens": [get_parsed_row("file_2", True)],
                },
                "error": {"E042": [get_parsed_row("file_1", True)]},
            },
            "clippy": {
                "style": {
                    "cmp_null": [
                        get_parsed_row("file_1", True),
                        get_parsed_row("file_2", True),
                    ]
                },
                "perf": {"boxed_local": [get_parsed_row("file_2", True)]},
            },
        },
        {
            "file_1": {
                "rustc": {
                    "warning": {
                        "unused_mut": [get_parsed_row("file_1", True)],
                    },
                    "error": {"E042": [get_parsed_row("file_1", True)]},
                },
                "clippy": {
                    "style": {
                        "cmp_null": [
                            get_parsed_row("file_1", True),
                        ]
                    },
                },
            },
            "file_2": {
                "rustc": {
                    "warning": {
                        "unused_parens": [get_parsed_row("file_2", True)],
                    },
                },
                "clippy": {
                    "style": {
                        "cmp_null": [
                            get_parsed_row("file_2", True),
                        ]
                    },
                    "perf": {"boxed_local": [get_parsed_row("file_2", True)]},
                },
            },
        },
        {
            "file_1": {
                "rustc": {
                    "warning": {"unused_mut": 1},
                    "error": {"E042": 1},
                },
                "clippy": {
                    "style": {"cmp_null": 1},
                },
            },
            "file_2": {
                "rustc": {
                    "warning": {"unused_parens": 1},
                },
                "clippy": {
                    "style": {"cmp_null": 1},
                    "perf": {"boxed_local": 1},
                },
            },
        },
    )


def test_Clippy_init_and_lint_group_dct(lint_to_group_dct):
    timeout = 300
    clippy = Clippy(lint_to_group_dct, timeout)
    assert clippy.lint_to_group_dct is lint_to_group_dct
    assert clippy.timeout == timeout


def test_Clippy__collect_clints(lint_to_group_dct, good_compiler_log_tuple):
    comp_logs, exp_dct, _, _ = good_compiler_log_tuple
    clippy = Clippy(lint_to_group_dct, 300)

    dct = clippy._collect_lints(comp_logs, lint_to_group_dct)
    assert dct == exp_dct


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

    exp = get_parsed_row("file", True)["rendered"]

    before = exp + postfix
    after = clippy._process_rendered_lints(before)

    print("before", f"'{before}'")
    print("after", f"'{after}'")
    print("exp", f"'{exp}'")

    assert after == exp


def test_ClippyTools_init(lint_to_group_dct):
    filename = "file_1"
    timeout = 300
    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)

    assert clippy_tools.clippy is not None
    assert clippy_tools.clippy.lint_to_group_dct is lint_to_group_dct
    assert clippy_tools.clippy.timeout == timeout
    assert clippy_tools.filename == filename


def test_ClippyTools_refresh_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    monkeypatch,
):
    clippy_out, _, file_base_dct, file_count_dct = good_compiler_log_tuple

    def filter(dct, filename):
        assert filename in dct
        return {filename: dct[filename]}

    def mock_subprocess_run(*_args, **_kwargs):
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    filename = "file_1"
    timeout = 300
    filtered_file_base_dct = filter(file_base_dct, filename)
    filtered_file_count_dct = filter(file_count_dct, filename)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)
    dct_str, err = clippy_tools.refresh_clippy_lints()  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_dct == filtered_file_base_dct
    crc = CargoResultCount(filtered_file_count_dct)
    assert dct_str == crc.format_readable()


def test_ClippyTools_view_clippy_lints(
    lint_to_group_dct,
    good_compiler_log_tuple,
    monkeypatch,
):
    clippy_out, _, file_base_dct, _ = good_compiler_log_tuple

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
        return subprocess.CompletedProcess("cmd", 0, clippy_out, "")

    monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

    k0 = "rustc"
    k1 = "warning"
    k2 = "unused_mut"
    filename = "file_1"
    timeout = 300
    r_filtered_file_base_dct = r_filter(file_base_dct, filename)
    v_filtered_file_base_dct = v_filter(file_base_dct, filename, k0, k1, k2)

    clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)
    v_dct_str, err = clippy_tools.view_clippy_lints(k0=k0, k1=k1, k2=k2)  # type: ignore
    assert v_dct_str == "" and err == "Nothing to view"

    _, err = clippy_tools.refresh_clippy_lints()  # type: ignore
    v_dct_str, err = clippy_tools.view_clippy_lints(k0=k0, k1=k1, k2=k2)  # type: ignore

    assert not err
    assert clippy_tools.res_file_base is not None
    assert clippy_tools.res_file_base.res_dct == r_filtered_file_base_dct
    crf = CargoResultFile(v_filtered_file_base_dct, "file_base")
    assert v_dct_str == crf.format_readable()
