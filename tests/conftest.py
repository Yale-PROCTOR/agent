import json

import pytest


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


@pytest.fixture
def get_parsed_row():
    def _get_parsed_row(tag: str, file: str, has_content: bool):
        row = {"tag": tag, "filename": file}
        if has_content:
            row["rendered"] = f"--> {file}:17:42\ncontent"
        return row

    return _get_parsed_row


@pytest.fixture
def filter_base_list():
    def _filter_base_list(base_list, keys, offset=0, count=10):
        res = base_list
        if keys:
            res = []
            for item in base_list:
                tags = item.get("tag", "").split("::")
                filename = item.get("filename", "unknown")
                searchable = set(tags + [filename])

                if all(k in searchable for k in keys):
                    print(" > append:", item)
                    res.append(item)

        offset = max(0, min(offset, len(res) - 1))
        count = max(0, count)

        return res[offset : offset + count]

    return _filter_base_list
