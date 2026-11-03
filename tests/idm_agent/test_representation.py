import json

import pytest

from idm_agent.representation import (
    CargoResult,
    CargoResultItemLint,
    ImmutableTestsResult,
    MutableTestsResult,
    TestsResultItem,
)
from tests.idm_agent.conftest import (
    make_clippy_lint,
    make_rustc_error,
    make_rustc_warning,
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
def base_list() -> list[CargoResultItemLint]:
    return [
        make_rustc_warning(1, 1, "content_1"),
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(1, 1, 1, "content_1"),
        make_clippy_lint(2, 1, 2, "content_2"),
        make_clippy_lint(2, 2, 1, "content_2"),
    ]


@pytest.fixture
def base_list_filter_clippy() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(1, 1, 1, "content_1"),
        make_clippy_lint(2, 1, 2, "content_2"),
        make_clippy_lint(2, 2, 1, "content_2"),
    ]


@pytest.fixture
def base_list_filter_clippy_group_1() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(1, 1, 1, "content_1"),
        make_clippy_lint(2, 1, 2, "content_2"),
    ]


@pytest.fixture
def base_list_filter_clippy_group_1_lint_g1_1() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(1, 1, 1, "content_1"),
    ]


@pytest.fixture
def base_list_filter_file_2() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(2, 1, 2, "content_2"),
        make_clippy_lint(2, 2, 1, "content_2"),
    ]


@pytest.fixture
def base_list_filter_file_2_clippy() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(2, 1, 2, "content_2"),
        make_clippy_lint(2, 2, 1, "content_2"),
    ]


@pytest.fixture
def base_list_filter_file_2_clippy_group_2() -> list[CargoResultItemLint]:
    return [
        make_rustc_error(1, 1, "content_1"),
        make_rustc_error(2, 1, "content_2"),
        make_clippy_lint(2, 2, 1, "content_2"),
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
    ) -> TestsResultItem:
        return TestsResultItem(
            tests=errors + failures + skipped + successes,
            errors=errors,
            failures=failures,
            skipped=skipped,
            successes=successes,
        )

    return _make_tests_dct


class TestModels:
    def test_hashable_CargoResultItemLint(self):
        c1 = CargoResultItemLint(
            tag="tag1", filename="f1", rendered="r1", machine_applicable=False
        )
        c1_other = CargoResultItemLint(
            tag="tag1", filename="f1", rendered="r1", machine_applicable=False
        )
        c2 = CargoResultItemLint(
            tag="tag2", filename="f2", rendered="r2", machine_applicable=False
        )

        assert hash(c1) == hash(c1_other)
        assert hash(c1) != hash(c2)

    def test_set_of_CargoResultItemLint(self):
        item_set: set[CargoResultItemLint] = set()

        c1 = CargoResultItemLint(
            tag="tag1", filename="f1", rendered="r1", machine_applicable=False
        )
        c1_other = CargoResultItemLint(
            tag="tag1", filename="f1", rendered="r1", machine_applicable=False
        )
        c2 = CargoResultItemLint(
            tag="tag2", filename="f2", rendered="r2", machine_applicable=False
        )

        item_set.add(c1)
        item_set.add(c2)

        assert c1 in item_set
        assert c2 in item_set
        assert c1_other in item_set


class TestCargoResult:
    def test_CargoResultBase_init(self, base_list):
        crb = CargoResult(res_data_lint=base_list, res_data_ccc=[])
        assert crb.res_data_lint == base_list
        assert len(crb.res_data_ccc) == 0

        crb = CargoResult.from_merged(base_list)
        assert crb.res_data_lint == base_list
        assert len(crb.res_data_ccc) == 0

    def test_CargoResultBase_is_successful_no_initial_result(self, base_list):
        crb = CargoResult.from_merged(base_list)
        assert not crb.is_successful()

        crb = CargoResult.from_merged([])
        assert crb.is_successful()

    @pytest.mark.parametrize(
        ["initial_res_data", "res_data", "success"],
        [
            (
                [],
                [make_clippy_lint(1, 1, 1, "no initial - any content")],
                False,
            ),
            (
                [],
                [],
                True,
            ),
            (
                [
                    make_rustc_warning(1, 1, "content_1"),
                    make_clippy_lint(1, 1, 1, "content_1"),
                ],
                [],
                True,
            ),
            (
                [
                    make_rustc_warning(1, 1, "content_1"),
                    make_clippy_lint(2, 1, 1, "content_2"),
                ],
                [
                    make_rustc_warning(1, 1, "reduced known tags"),
                ],
                True,
            ),
            (
                [
                    make_rustc_warning(1, 1, "content_1"),
                    make_rustc_warning(2, 1, "content_2"),
                    make_clippy_lint(1, 1, 1, "content_1"),
                ],
                [
                    make_rustc_warning(1, 1, "reduced known lints of tag"),
                    make_clippy_lint(2, 1, 1, "reduced known lints of tag"),
                ],
                True,
            ),
            (
                [make_clippy_lint(1, 1, 1, "content_1")],
                [make_clippy_lint(1, 1, 2, "introduced new lint same group")],
                False,
            ),
            (
                [make_clippy_lint(1, 1, 1, "content_1")],
                [make_clippy_lint(1, 2, 1, "introduced new lint new group")],
                False,
            ),
            (
                [make_clippy_lint(1, 1, 1, "content_1")],
                [make_rustc_error(1, 1, "introduced rustc error")],
                False,
            ),
            (
                [make_clippy_lint(1, 1, 1, "content_1")],
                [
                    make_clippy_lint(1, 1, 1, "increased known lint"),
                    make_clippy_lint(1, 1, 1, "increased known lint"),
                ],
                False,
            ),
            (
                [make_rustc_warning(1, 1, "no change")],
                [make_rustc_warning(1, 1, "no change")],
                False,
            ),
        ],
    )
    def test_CargoResultBase_is_successful(self, initial_res_data, res_data, success):
        initial_crb = CargoResult.from_merged(initial_res_data)
        crb = CargoResult.from_merged(res_data)
        assert crb.is_successful(initial_crb) == success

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
    def test_CargoResultBase_filter(self, inp, exp_1, keys):
        crb = CargoResult.from_merged(inp)
        fcrb = crb.filter(keys)
        assert fcrb.res_data_lint == exp_1

    @pytest.mark.parametrize(
        "unknown_keys",
        [
            [],
            ["unknown-field"],
            ["unknown-field-1", "unknown-field-2"],
        ],
    )
    def test_CargoResultBase_filter_nothing(self, base_list, unknown_keys):
        crb = CargoResult.from_merged(base_list)
        fcrb = crb.filter(unknown_keys)
        if not unknown_keys:
            exp_list = base_list
            assert fcrb.res_data_lint == exp_list
        else:
            assert all(
                item.tag.startswith("rustc::error") for item in fcrb.res_data_lint
            )

    @pytest.mark.parametrize("offset", [-2, 0, 2, 4, 6, 8])
    @pytest.mark.parametrize("count", [-2, 0, 2, 4, 6, 8])
    def test_CargoResultBase_filter_with_offset_count(self, base_list, offset, count):
        def filter_list(lst, offset, count):
            offset = max(0, min(offset, len(lst) - 1))
            count = min(count, len(lst)) if count > 0 else len(lst)
            return lst[offset : offset + count]

        fkeys = []
        crb = CargoResult.from_merged(base_list)
        fcrb = crb.filter(fkeys, offset, count)
        exp_list = filter_list(base_list, offset, count)
        assert fcrb.res_data_lint == exp_list

    def test_CargoResultBase_to_count_dct(self, base_list, count_dct, file_count_dct):
        crb = CargoResult.from_merged(base_list)
        cdct = crb.to_count_dct(by_file=False)
        assert cdct == count_dct

        fcdct = crb.to_count_dct(by_file=True)
        assert fcdct == file_count_dct

    def test_CargoResultBase_format_count(self, base_list, count_dct):
        crb = CargoResult.from_merged(base_list)
        dct_str = crb.format_readable(format="count")
        dct = json.loads(dct_str)
        assert dct == count_dct

    def test_CargoResultBase_format_file_count(self, base_list, file_count_dct):
        crb = CargoResult.from_merged(base_list)
        dct_str = crb.format_readable(format="file_count")
        dct = json.loads(dct_str)
        assert dct == file_count_dct

    def test_CargoResultBase_format_base(self, base_list, format_readable_base):
        crb = CargoResult.from_merged(base_list)
        assert crb.format_readable(format="base") == format_readable_base

    def test_CargoResultBase_format_file_base(
        self,
        base_list,
        format_readable_file_base,
    ):
        crb = CargoResult.from_merged(base_list)
        assert crb.format_readable(format="file_base") == format_readable_file_base

    def test_CargoResultBase_format_raw(self, base_list):
        crb = CargoResult.from_merged(base_list)
        assert isinstance(json.loads(crb.format_raw()), list)


class TestTestsResult:
    def test_TestsResult_init(self, make_tests_dct):
        tests_dct = make_tests_dct(2, 2, 2, 2)
        tr = ImmutableTestsResult(res_data=tests_dct)
        assert tr.res_data is tests_dct

    @pytest.mark.parametrize("cls", [ImmutableTestsResult, MutableTestsResult])
    @pytest.mark.parametrize(
        ["errors", "failures", "skipped", "successes", "is_successful"],
        [
            # Zero tests run (non-existence) should now be successful
            (0, 0, 0, 0, True),
            (0, 0, 1, 0, True),
            (0, 0, 0, 1, True),
            (0, 0, 2, 2, True),
            (1, 0, 0, 0, False),
            (0, 1, 0, 0, False),
            (1, 1, 0, 0, False),
        ],
    )
    def test_TestsResult_is_successful_no_initial_result(
        self,
        cls,
        errors,
        failures,
        skipped,
        successes,
        is_successful,
        make_tests_dct,
    ):
        tests_dct = make_tests_dct(errors, failures, skipped, successes)
        tr = cls(res_data=tests_dct)
        assert tr.is_successful() == is_successful

    @pytest.mark.parametrize(
        ["initial_er_fa_sk_su_args", "found_er_fa_sk_su_args", "is_successful"],
        [
            ((0, 0, 0, 0), (0, 0, 0, 0), True),
            ((1, 0, 0, 0), (1, 0, 0, 0), True),
            ((1, 0, 0, 0), (0, 0, 0, 1), True),
            ((0, 1, 0, 0), (0, 1, 0, 0), True),
            ((0, 1, 0, 0), (0, 0, 1, 0), True),
            ((1, 1, 0, 0), (1, 1, 0, 0), True),
            ((1, 1, 0, 0), (0, 1, 1, 0), True),
            ((1, 1, 0, 0), (1, 0, 0, 1), True),
            ((1, 1, 0, 0), (0, 0, 1, 1), True),
            # Test count decrease should fail
            ((0, 0, 0, 2), (0, 0, 0, 1), False),
            # Test count increase should fail (immutable suite)
            ((0, 0, 0, 1), (0, 0, 0, 2), False),
        ],
    )
    def test_ImmutableTestsResult_is_successful(
        self,
        initial_er_fa_sk_su_args,
        found_er_fa_sk_su_args,
        is_successful,
        make_tests_dct,
    ):
        initial_tests_dct = make_tests_dct(*initial_er_fa_sk_su_args)
        initial_tr = ImmutableTestsResult(res_data=initial_tests_dct)

        tests_dct = make_tests_dct(*found_er_fa_sk_su_args)
        tr = ImmutableTestsResult(res_data=tests_dct)
        assert tr.is_successful(initial_tr) == is_successful

    @pytest.mark.parametrize(
        ["initial_er_fa_sk_su_args", "found_er_fa_sk_su_args", "is_successful"],
        [
            ((0, 0, 0, 0), (0, 0, 0, 0), True),
            ((1, 0, 0, 0), (1, 0, 0, 0), True),
            ((1, 0, 0, 0), (0, 0, 0, 1), True),
            ((0, 1, 0, 0), (0, 1, 0, 0), True),
            ((0, 1, 0, 0), (0, 0, 1, 0), True),
            # Test count decrease should fail
            ((0, 0, 0, 2), (0, 0, 0, 1), False),
            # Test count increase is OK for agent-generated tests
            ((0, 0, 0, 1), (0, 0, 0, 2), True),
        ],
    )
    def test_MutableTestsResult_is_successful(
        self,
        initial_er_fa_sk_su_args,
        found_er_fa_sk_su_args,
        is_successful,
        make_tests_dct,
    ):
        initial_tests_dct = make_tests_dct(*initial_er_fa_sk_su_args)
        initial_tr = MutableTestsResult(res_data=initial_tests_dct)

        tests_dct = make_tests_dct(*found_er_fa_sk_su_args)
        tr = MutableTestsResult(res_data=tests_dct)
        assert tr.is_successful(initial_tr) == is_successful

    @pytest.mark.parametrize("cls", [ImmutableTestsResult, MutableTestsResult])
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
        self,
        cls,
        errors,
        failures,
        skipped,
        successes,
        make_tests_dct,
    ):
        tests_dct = make_tests_dct(errors, failures, skipped, successes)
        tr = cls(res_data=tests_dct)
        assert json.loads(tr.format_readable()) == tests_dct.model_dump()

    @pytest.mark.parametrize("cls", [ImmutableTestsResult, MutableTestsResult])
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
    def test_TestsResult_format_raw(
        self,
        cls,
        errors,
        failures,
        skipped,
        successes,
        make_tests_dct,
    ):
        tests_dct = make_tests_dct(errors, failures, skipped, successes)
        tr = cls(res_data=tests_dct)
        assert json.loads(tr.format_raw()) == tests_dct.model_dump()
