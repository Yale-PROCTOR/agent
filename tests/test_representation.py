import json

import pytest

from agent.representation import (
    CargoResultBase,
    CargoResultCount,
    CargoResultFile,
    TestsResult,
    ToolResult,
)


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
def exp_3(request):
    return request.getfixturevalue(request.param)


@pytest.fixture
def base_dct() -> dict:
    return {
        "rustc": {
            "warning": {
                "warning_1": [
                    {"rendered": "content_1", "filename": "file_1"},
                ],
            },
            "error": {
                "error_1": [
                    {"rendered": "content_1", "filename": "file_1"},
                    {"rendered": "content_2", "filename": "file_2"},
                ],
            },
        },
        "clippy": {
            "group_1": {
                "lint_g1_1": [
                    {"rendered": "content_1", "filename": "file_1"},
                ],
                "lint_g1_2": [
                    {"rendered": "content_2", "filename": "file_2"},
                ],
            },
            "group_2": {
                "lint_g2_1": [
                    {"rendered": "content_2", "filename": "file_2"},
                ],
            },
        },
    }


@pytest.fixture
def base_dct_filter_clippy(base_dct) -> dict:
    return {"clippy": base_dct["clippy"]}


@pytest.fixture
def base_dct_filter_clippy_group_1(base_dct) -> dict:
    return {
        "clippy": {
            "group_1": base_dct["clippy"]["group_1"],
        },
    }


@pytest.fixture
def base_dct_filter_clippy_group_1_lint_g1_1(base_dct) -> dict:
    return {
        "clippy": {
            "group_1": {
                "lint_g1_1": base_dct["clippy"]["group_1"]["lint_g1_1"],
            },
        },
    }


@pytest.fixture
def base_dct_readable() -> str:
    return (
        "1) [rustc][warning][warning_1]\ncontent_1\n\n"
        "2) [rustc][error][error_1]\ncontent_1\n\n"
        "3) [rustc][error][error_1]\ncontent_2\n\n"
        "4) [clippy][group_1][lint_g1_1]\ncontent_1\n\n"
        "5) [clippy][group_1][lint_g1_2]\ncontent_2\n\n"
        "6) [clippy][group_2][lint_g2_1]\ncontent_2\n\n"
    )


@pytest.fixture
def count_dct() -> dict:
    return {
        "rustc": {
            "warning": {
                "warning_1": 1,
            },
            "error": {
                "error_1": 2,
            },
        },
        "clippy": {
            "group_1": {
                "lint_g1_1": 1,
                "lint_g1_2": 1,
            },
            "group_2": {
                "lint_g2_1": 1,
            },
        },
    }


@pytest.fixture
def count_dct_filter_clippy(count_dct) -> dict:
    return {"clippy": count_dct["clippy"]}


@pytest.fixture
def count_dct_filter_clippy_group_1(count_dct) -> dict:
    return {
        "clippy": {
            "group_1": count_dct["clippy"]["group_1"],
        },
    }


@pytest.fixture
def count_dct_filter_clippy_group_1_lint_g1_1(count_dct) -> dict:
    return {
        "clippy": {
            "group_1": {
                "lint_g1_1": count_dct["clippy"]["group_1"]["lint_g1_1"],
            },
        },
    }


@pytest.fixture
def count_dct_readable(count_dct) -> str:
    return json.dumps(count_dct, indent=2)


@pytest.fixture
def file_base_dct() -> dict:
    return {
        "file_1": {
            "rustc": {
                "warning": {
                    "warning_1": [
                        {"rendered": "content_1", "filename": "file_1"},
                    ],
                },
                "error": {
                    "error_1": [
                        {"rendered": "content_1", "filename": "file_1"},
                    ],
                },
            },
            "clippy": {
                "group_1": {
                    "lint_g1_1": [
                        {"rendered": "content_1", "filename": "file_1"},
                    ],
                },
            },
        },
        "file_2": {
            "rustc": {
                "error": {
                    "error_1": [
                        {"rendered": "content_2", "filename": "file_2"},
                    ],
                },
            },
            "clippy": {
                "group_1": {
                    "lint_g1_2": [
                        {"rendered": "content_2", "filename": "file_2"},
                    ],
                },
                "group_2": {
                    "lint_g2_1": [
                        {"rendered": "content_2", "filename": "file_2"},
                    ],
                },
            },
        },
    }


@pytest.fixture
def file_base_dct_filter_file_2(file_base_dct) -> dict:
    return {"file_2": file_base_dct["file_2"]}


@pytest.fixture
def file_base_dct_filter_file_2_clippy(file_base_dct) -> dict:
    return {
        "file_2": {
            "clippy": file_base_dct["file_2"]["clippy"],
        },
    }


@pytest.fixture
def file_base_dct_filter_file_2_clippy_group_1(file_base_dct) -> dict:
    return {
        "file_2": {
            "clippy": {
                "group_1": file_base_dct["file_2"]["clippy"]["group_1"],
            },
        },
    }


@pytest.fixture
def file_base_dct_filter_file_2_clippy_group_1_lint_g1_2(file_base_dct) -> dict:
    return {
        "file_2": {
            "clippy": {
                "group_1": {
                    "lint_g1_2": (
                        file_base_dct["file_2"]["clippy"]["group_1"]["lint_g1_2"]
                    ),
                }
            },
        },
    }


@pytest.fixture
def file_base_dct_readable() -> str:
    return (
        "1) [file_1][rustc][warning][warning_1]\ncontent_1\n\n"
        "2) [file_1][rustc][error][error_1]\ncontent_1\n\n"
        "3) [file_1][clippy][group_1][lint_g1_1]\ncontent_1\n\n"
        "1) [file_2][rustc][error][error_1]\ncontent_2\n\n"
        "2) [file_2][clippy][group_1][lint_g1_2]\ncontent_2\n\n"
        "3) [file_2][clippy][group_2][lint_g2_1]\ncontent_2\n\n"
    )


@pytest.fixture
def file_count_dct() -> dict:
    return {
        "file_1": {
            "rustc": {
                "warning": {
                    "warning_1": 1,
                },
                "error": {
                    "error_1": 1,
                },
            },
            "clippy": {
                "group_1": {
                    "lint_g1_1": 1,
                },
            },
        },
        "file_2": {
            "rustc": {
                "error": {
                    "error_1": 1,
                },
            },
            "clippy": {
                "group_1": {
                    "lint_g1_2": 1,
                },
                "group_2": {
                    "lint_g2_1": 1,
                },
            },
        },
    }


@pytest.fixture
def file_count_dct_filter_file_2(file_count_dct) -> dict:
    return {"file_2": file_count_dct["file_2"]}


@pytest.fixture
def file_count_dct_filter_file_2_clippy(file_count_dct) -> dict:
    return {
        "file_2": {
            "clippy": file_count_dct["file_2"]["clippy"],
        },
    }


@pytest.fixture
def file_count_dct_filter_file_2_clippy_group_1(file_count_dct) -> dict:
    return {
        "file_2": {
            "clippy": {
                "group_1": file_count_dct["file_2"]["clippy"]["group_1"],
            },
        },
    }


@pytest.fixture
def file_count_dct_filter_file_2_clippy_group_1_lint_g1_2(file_count_dct) -> dict:
    return {
        "file_2": {
            "clippy": {
                "group_1": {
                    "lint_g1_2": (
                        file_count_dct["file_2"]["clippy"]["group_1"]["lint_g1_2"]
                    ),
                }
            },
        },
    }


@pytest.fixture
def file_count_dct_readable(file_count_dct) -> str:
    return json.dumps(file_count_dct, indent=2)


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
    ["base_dct", "count_dct", "file_base_dct"],
    indirect=["inp"],
)
def test_ToolResult_basic(inp):
    tr = ToolResult(inp)
    assert not tr.is_successful()

    with pytest.raises(NotImplementedError):
        tr.format_readable()

    with pytest.raises(NotImplementedError):
        tr.filter([])


@pytest.mark.parametrize(
    ["inp", "exp_1", "keys"],
    [
        (
            "base_dct",
            "base_dct_filter_clippy",
            ["clippy"],
        ),
        (
            "base_dct",
            "base_dct_filter_clippy_group_1",
            ["clippy", "group_1"],
        ),
        (
            "base_dct",
            "base_dct_filter_clippy_group_1_lint_g1_1",
            ["clippy", "group_1", "lint_g1_1"],
        ),
    ],
    indirect=["inp", "exp_1"],
)
def test_ToolResult__filter_dct_with_base_dct_filter(inp, exp_1, keys):
    tr = ToolResult(inp)
    dct_0, err_0 = tr._filter_dct(keys)

    assert not err_0
    assert dct_0 == exp_1


def test_CargoResultBase_init(base_dct):
    crb = CargoResultBase(base_dct)
    assert crb.res_dct is base_dct
    assert crb.res_count is None
    assert crb.res_file_count is None
    assert crb.res_file_base is None


@pytest.mark.parametrize(
    ["inp", "exp_1", "keys"],
    [
        (
            "base_dct",
            "base_dct_filter_clippy",
            ["clippy"],
        ),
        (
            "base_dct",
            "base_dct_filter_clippy_group_1",
            ["clippy", "group_1"],
        ),
        (
            "base_dct",
            "base_dct_filter_clippy_group_1_lint_g1_1",
            ["clippy", "group_1", "lint_g1_1"],
        ),
    ],
    indirect=["inp", "exp_1"],
)
def test_CargoResultBase_filter(inp, exp_1, keys):
    crb = CargoResultBase(inp)
    fcrb, err = crb.filter(keys)

    assert not err
    assert fcrb.res_dct == exp_1


def test_CargoResultBase_convert_to_count(base_dct, count_dct):
    crb = CargoResultBase(base_dct)
    assert crb.res_count is None

    crc = crb.convert_to_count()
    assert crb.res_count is not None

    assert isinstance(crc, CargoResultCount)
    assert crc.res_dct == count_dct

    crc_cached = crb.convert_to_count()
    assert crc_cached is crc


def test_CargoResultBase_convert_to_file_base(base_dct, file_base_dct):
    crb = CargoResultBase(base_dct)
    assert crb.res_file_base is None

    cfb = crb.convert_to_file_base()
    assert crb.res_file_base is not None

    assert isinstance(cfb, CargoResultFile)
    assert cfb.res_dct == file_base_dct
    assert cfb.proc_res_dct == file_base_dct
    assert cfb.format == "file_base"

    cfb_cached = crb.convert_to_file_base()
    assert cfb_cached is cfb


def test_CargoResultBase_convert_to_file_count(base_dct, file_base_dct, file_count_dct):
    crb = CargoResultBase(base_dct)
    assert crb.res_file_count is None

    cfc = crb.convert_to_file_count()
    assert crb.res_file_count is not None

    assert isinstance(cfc, CargoResultFile)
    assert cfc.res_dct == file_base_dct
    assert cfc.proc_res_dct == file_count_dct
    assert cfc.format == "file_count"

    cfc_cached = crb.convert_to_file_count()
    assert cfc_cached is cfc


def test_CargoResultBase_format_readable(base_dct, base_dct_readable):
    crb = CargoResultBase(base_dct)
    assert crb.format_readable() == base_dct_readable


def test_CargoResultCount_init(count_dct):
    crc = CargoResultCount(count_dct)
    assert crc.res_dct is count_dct


def test_CargoResultCount__to_count_dct(base_dct, count_dct):
    crc_dct = CargoResultCount._to_count_dct(base_dct)
    assert crc_dct == count_dct


def test_CargoResultCount_from_res_base(base_dct, count_dct):
    crb = CargoResultBase(base_dct)
    crc = CargoResultCount.from_res_base(crb)
    assert crc.res_dct == count_dct


@pytest.mark.parametrize(
    ["inp", "exp_1", "keys"],
    [
        (
            "count_dct",
            "count_dct_filter_clippy",
            ["clippy"],
        ),
        (
            "count_dct",
            "count_dct_filter_clippy_group_1",
            ["clippy", "group_1"],
        ),
        (
            "count_dct",
            "count_dct_filter_clippy_group_1_lint_g1_1",
            ["clippy", "group_1", "lint_g1_1"],
        ),
    ],
    indirect=["inp", "exp_1"],
)
def test_CargoResultCount_filter(inp, exp_1, keys):
    crc = CargoResultCount(inp)
    fcrc, err = crc.filter(keys)

    assert not err
    assert fcrc.res_dct == exp_1


def test_CargoResultCount_format_readable(count_dct, count_dct_readable):
    crc = CargoResultCount(count_dct)
    assert crc.format_readable() == count_dct_readable


@pytest.mark.parametrize(
    ["inp", "exp_1", "format"],
    [
        ("file_base_dct", "file_base_dct", "file_base"),
        ("file_base_dct", "file_count_dct", "file_count"),
    ],
    indirect=["inp", "exp_1"],
)
def test_CargoResultFile_init(inp, exp_1, format):
    crf = CargoResultFile(inp, format)
    assert crf.res_dct is inp
    assert crf.format == format
    assert crf.proc_res_dct == exp_1


def test_CargoResultFile__to_file_dct(base_dct, file_base_dct):
    crf_dct = CargoResultFile._to_file_dct(base_dct)
    assert crf_dct == file_base_dct


@pytest.mark.parametrize(
    ["inp", "exp_1", "exp_2", "format"],
    [
        ("base_dct", "file_base_dct", "file_base_dct", "file_base"),
        ("base_dct", "file_base_dct", "file_count_dct", "file_count"),
    ],
    indirect=["inp", "exp_1", "exp_2"],
)
def test_CargoResultFile_from_res_base(inp, exp_1, exp_2, format):
    crb = CargoResultBase(inp)
    crc = CargoResultFile.from_res_base(crb, format)
    assert crc.res_dct == exp_1
    assert crc.proc_res_dct == exp_2


@pytest.mark.parametrize(
    ["inp", "format", "exp_1", "exp_2", "keys"],
    [
        (
            "file_base_dct",
            "file_base",
            "file_base_dct_filter_file_2",
            "file_base_dct_filter_file_2",
            ["file_2"],
        ),
        (
            "file_base_dct",
            "file_count",
            "file_base_dct_filter_file_2",
            "file_count_dct_filter_file_2",
            ["file_2"],
        ),
        (
            "file_base_dct",
            "file_base",
            "file_base_dct_filter_file_2_clippy",
            "file_base_dct_filter_file_2_clippy",
            ["file_2", "clippy"],
        ),
        (
            "file_base_dct",
            "file_count",
            "file_base_dct_filter_file_2_clippy",
            "file_count_dct_filter_file_2_clippy",
            ["file_2", "clippy"],
        ),
        (
            "file_base_dct",
            "file_base",
            "file_base_dct_filter_file_2_clippy_group_1",
            "file_base_dct_filter_file_2_clippy_group_1",
            ["file_2", "clippy", "group_1"],
        ),
        (
            "file_base_dct",
            "file_count",
            "file_base_dct_filter_file_2_clippy_group_1",
            "file_count_dct_filter_file_2_clippy_group_1",
            ["file_2", "clippy", "group_1"],
        ),
        (
            "file_base_dct",
            "file_base",
            "file_base_dct_filter_file_2_clippy_group_1_lint_g1_2",
            "file_base_dct_filter_file_2_clippy_group_1_lint_g1_2",
            ["file_2", "clippy", "group_1", "lint_g1_2"],
        ),
        (
            "file_base_dct",
            "file_count",
            "file_base_dct_filter_file_2_clippy_group_1_lint_g1_2",
            "file_count_dct_filter_file_2_clippy_group_1_lint_g1_2",
            ["file_2", "clippy", "group_1", "lint_g1_2"],
        ),
    ],
    indirect=["inp", "exp_1", "exp_2"],
)
def test_CargoResultFile_filter(inp, format, exp_1, exp_2, keys):
    crc = CargoResultFile(inp, format)
    fcrc, err = crc.filter(keys)

    assert not err
    assert fcrc.res_dct == exp_1
    assert fcrc.proc_res_dct == exp_2


@pytest.mark.parametrize(
    ["inp", "format", "is_file_base", "is_file_count"],
    [
        ("file_base_dct", "file_base", True, False),
        ("file_base_dct", "file_count", False, True),
    ],
    indirect=["inp"],
)
def test_CargoResultFile_is_file_base_or_count(
    inp,
    format,
    is_file_base,
    is_file_count,
):
    crf = CargoResultFile(inp, format)
    assert crf.is_file_base() == is_file_base
    assert crf.is_file_count() == is_file_count


@pytest.mark.parametrize(
    ["inp", "exp_1", "format"],
    [
        ("file_base_dct", "file_base_dct_readable", "file_base"),
        ("file_base_dct", "file_count_dct_readable", "file_count"),
    ],
    indirect=["inp", "exp_1"],
)
def test_CargoResultFile_format_readable(inp, exp_1, format):
    crf = CargoResultFile(inp, format)
    assert crf.format_readable() == exp_1


def test_TestsResult_init(make_tests_dct):
    tests_dct = make_tests_dct(2, 2, 2, 2)
    tr = TestsResult(tests_dct)
    assert tr.res_dct is tests_dct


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
