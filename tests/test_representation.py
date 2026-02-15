import json

import pytest

from agent.representation import CargoResultBase, TestsResult, ToolResult


@pytest.fixture
def inp(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def exp_1(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def exp_2(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def base_list() -> list[dict]:
    return [
        {
            "tag": "rustc::warning::warning_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
        {
            "tag": "rustc::error::error_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
        {
            "tag": "rustc::error::error_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_1::lint_g1_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
        {
            "tag": "clippy::group_1::lint_g1_2",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_2::lint_g2_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def base_list_filter_clippy(base_list) -> list[dict]:
    return [
        {
            "tag": "clippy::group_1::lint_g1_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
        {
            "tag": "clippy::group_1::lint_g1_2",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_2::lint_g2_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def base_list_filter_clippy_group_1(base_list) -> list[dict]:
    return [
        {
            "tag": "clippy::group_1::lint_g1_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
        {
            "tag": "clippy::group_1::lint_g1_2",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def base_list_filter_clippy_group_1_lint_g1_1(base_list) -> list[dict]:
    return [
        {
            "tag": "clippy::group_1::lint_g1_1",
            "filename": "file_1",
            "rendered": "content_1",
        },
    ]


@pytest.fixture
def base_list_filter_file_2(base_list) -> list[dict]:
    return [
        {
            "tag": "rustc::error::error_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_1::lint_g1_2",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_2::lint_g2_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def base_list_filter_file_2_clippy(base_list) -> list[dict]:
    return [
        {
            "tag": "clippy::group_1::lint_g1_2",
            "filename": "file_2",
            "rendered": "content_2",
        },
        {
            "tag": "clippy::group_2::lint_g2_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def base_list_filter_file_2_clippy_group_2(base_list) -> list[dict]:
    return [
        {
            "tag": "clippy::group_2::lint_g2_1",
            "filename": "file_2",
            "rendered": "content_2",
        },
    ]


@pytest.fixture
def format_readable_base() -> str:
    return (
        "1) [file_1][rustc][warning][warning_1]\ncontent_1\n\n"
        "2) [file_1][rustc][error][error_1]\ncontent_1\n\n"
        "3) [file_2][rustc][error][error_1]\ncontent_2\n\n"
        "4) [file_1][clippy][group_1][lint_g1_1]\ncontent_1\n\n"
        "5) [file_2][clippy][group_1][lint_g1_2]\ncontent_2\n\n"
        "6) [file_2][clippy][group_2][lint_g2_1]\ncontent_2\n\n"
    )


@pytest.fixture
def format_readable_file_base() -> str:
    return (
        "1) [file_1][rustc][warning][warning_1]\ncontent_1\n\n"
        "2) [file_1][rustc][error][error_1]\ncontent_1\n\n"
        "3) [file_1][clippy][group_1][lint_g1_1]\ncontent_1\n\n"
        "4) [file_2][rustc][error][error_1]\ncontent_2\n\n"
        "5) [file_2][clippy][group_1][lint_g1_2]\ncontent_2\n\n"
        "6) [file_2][clippy][group_2][lint_g2_1]\ncontent_2\n\n"
    )


@pytest.fixture
def count_dct() -> dict:
    return {
        "rustc::warning::warning_1": 1,
        "rustc::error::error_1": 2,
        "clippy::group_1::lint_g1_1": 1,
        "clippy::group_1::lint_g1_2": 1,
        "clippy::group_2::lint_g2_1": 1,
    }


@pytest.fixture
def file_count_dct() -> dict:
    return {
        "file_1": {
            "rustc::warning::warning_1": 1,
            "rustc::error::error_1": 1,
            "clippy::group_1::lint_g1_1": 1,
        },
        "file_2": {
            "rustc::error::error_1": 1,
            "clippy::group_1::lint_g1_2": 1,
            "clippy::group_2::lint_g2_1": 1,
        },
    }


@pytest.fixture
def make_tests_dct():
    def _make_tests_dct(
        errors: int,
        failures: int,
        skipped: int,
        successes: int,
    ) -> dict:
        return {
            "tests": errors + failures + skipped + successes,
            "errors": errors,
            "failures": failures,
            "skipped": skipped,
            "successes": successes,
        }

    return _make_tests_dct


@pytest.mark.parametrize(
    "inp",
    ["base_list", "count_dct"],
    indirect=["inp"],
)
def test_ToolResult_basic(inp):
    tr = ToolResult([])
    assert tr.is_successful()

    tr = ToolResult(inp)
    assert not tr.is_successful()

    with pytest.raises(NotImplementedError):
        tr.format_readable()

    with pytest.raises(NotImplementedError):
        tr.filter([])


def test_CargoResultBase_init(base_list):
    crb = CargoResultBase(base_list)
    assert crb.res_data is base_list


@pytest.mark.parametrize(
    ["inp", "exp_1", "keys"],
    [
        (
            "base_list",
            "base_list_filter_clippy",
            ["clippy"],
        ),
        (
            "base_list",
            "base_list_filter_clippy_group_1",
            ["group_1", "clippy"],
        ),
        (
            "base_list",
            "base_list_filter_clippy_group_1_lint_g1_1",
            ["lint_g1_1", "clippy", "group_1"],
        ),
        (
            "base_list",
            "base_list_filter_file_2",
            ["file_2"],
        ),
        (
            "base_list",
            "base_list_filter_file_2_clippy",
            ["clippy", "file_2"],
        ),
        (
            "base_list",
            "base_list_filter_file_2_clippy_group_2",
            ["group_2", "clippy", "file_2"],
        ),
    ],
    indirect=["inp", "exp_1"],
)
def test_CargoResultBase_filter(inp, exp_1, keys):
    crb = CargoResultBase(inp)
    fcrb = crb.filter(keys)
    assert fcrb.res_data == exp_1


@pytest.mark.parametrize(
    "keys",
    [
        [],
        ["unknown-field"],
        ["unknown-field-1", "unknown-field-2"],
    ],
)
def test_CargoResultBase_filter_nothing(base_list, keys):
    crb = CargoResultBase(base_list)
    fcrb = crb.filter(keys)
    exp_list = base_list if not keys else []
    assert fcrb.res_data == exp_list


@pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
@pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
def test_CargoResultBase_filter_with_offset_count(base_list, offset, count):
    def filter_list(lst, offset, count):
        offset = max(0, min(offset, len(lst) - 1))
        count = max(0, count)
        return lst[offset : offset + count]

    fkeys = []
    crb = CargoResultBase(base_list)
    fcrb = crb.filter(fkeys, offset, count)
    exp_list = filter_list(base_list, offset, count)
    assert fcrb.res_data == exp_list


def test_CargoResultBase_to_count_dct(base_list, count_dct, file_count_dct):
    crb = CargoResultBase(base_list)
    cdct = crb.to_count_dct(by_file=False)
    assert cdct == count_dct

    fcdct = crb.to_count_dct(by_file=True)
    assert fcdct == file_count_dct


def test_CargoResultBase_format_count(base_list, count_dct):
    crb = CargoResultBase(base_list)
    dct_str = crb.format_readable(format="count")
    dct = json.loads(dct_str)
    assert dct == count_dct


def test_CargoResultBase_format_file_count(base_list, file_count_dct):
    crb = CargoResultBase(base_list)
    dct_str = crb.format_readable(format="file_count")
    dct = json.loads(dct_str)
    assert dct == file_count_dct


def test_CargoResultBase_format_base(base_list, format_readable_base):
    crb = CargoResultBase(base_list)
    assert crb.format_readable(format="base") == format_readable_base


def test_CargoResultBase_format_file_base(base_list, format_readable_file_base):
    crb = CargoResultBase(base_list)
    assert crb.format_readable(format="file_base") == format_readable_file_base


def test_TestsResult_init(make_tests_dct):
    tests_dct = make_tests_dct(2, 2, 2, 2)
    tr = TestsResult(tests_dct)
    assert tr.res_data is tests_dct


@pytest.mark.parametrize(
    ["errors", "failures", "skipped", "successes", "is_successful"],
    [
        (0, 0, 0, 0, True),
        (0, 0, 1, 0, True),
        (0, 0, 0, 1, True),
        (0, 0, 2, 2, True),
        (1, 0, 0, 0, False),
        (0, 1, 0, 0, False),
        (1, 1, 0, 0, False),
    ],
)
def test_TestsResult_basic(
    errors,
    failures,
    skipped,
    successes,
    is_successful,
    make_tests_dct,
):
    tests_dct = make_tests_dct(errors, failures, skipped, successes)
    tr = TestsResult(tests_dct)
    assert tr.is_successful() == is_successful


@pytest.mark.parametrize(
    ["errors", "failures", "skipped", "successes"],
    [
        (0, 0, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (0, 0, 2, 2),
        (1, 0, 0, 0),
        (0, 1, 0, 0),
        (1, 1, 0, 0),
    ],
)
def test_TestsResult_format_readable(
    errors, failures, skipped, successes, make_tests_dct
):
    tests_dct = make_tests_dct(errors, failures, skipped, successes)
    tr = TestsResult(tests_dct)
    assert tr.format_readable() == json.dumps(tests_dct, indent=2)
