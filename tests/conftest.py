import json

import pytest

from agent.representation import CargoResultItemLint


def make_content(file_idx: int) -> str:
    return f"--> file_{file_idx}:17:42\ncontent_{file_idx}"


def get_compiler_log(
    file_idx: int,
    has_mesage_dct: bool,
    has_code_dct: bool,
    has_content: bool = True,
    level_content: str | None = "level|group",
    kind_content: str | None = "lint|clippy::lint",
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

    def check_and_add(dct, enable, key, val):
        if enable:
            dct[key] = val

    clog = {"reason": reason}

    message_dct = {}
    rendered_content = make_content(file_idx) if has_content else ""
    check_and_add(message_dct, has_content, "rendered", rendered_content)
    check_and_add(message_dct, level_content, "level", level_content)

    code_dct = {}
    check_and_add(code_dct, kind_content, "code", kind_content)

    check_and_add(message_dct, has_code_dct, "code", code_dct)
    check_and_add(clog, has_mesage_dct, "message", message_dct)

    return json.dumps(clog)


@pytest.fixture
def get_parsed_row():
    def _get_parsed_row(tag: str, filename: str) -> CargoResultItemLint:
        return CargoResultItemLint(
            tag=tag,
            filename=filename,
            rendered=f"--> {filename}:17:42\ncontent",
        )

    return _get_parsed_row


def make_rustc_warning(
    file_idx: int,
    warning_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"rustc::warning::warning_{warning_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
    )


def make_rustc_error(
    file_idx: int,
    error_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"rustc::error::error_{error_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
    )


def make_clippy_lint(
    file_idx: int,
    group_idx: int,
    lint_idx: int,
    rendered: str,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag=f"clippy::group_{group_idx}::lint_g{group_idx}_{lint_idx}",
        filename=f"file_{file_idx}",
        rendered=rendered,
    )


def filter_base_list(base_list, keys, offset=0, count=10):
    res = base_list
    if keys:
        res = []
        for item in base_list:
            if item.tag.startswith("rustc::error"):
                res.append(item)
                continue

            tags = item.tag.split("::")
            filename = item.filename
            searchable = set(tags + [filename])

            if all(k in searchable for k in keys):
                res.append(item)

    offset = max(0, min(offset, len(res) - 1))
    count = max(0, count)

    return res[offset : offset + count]
