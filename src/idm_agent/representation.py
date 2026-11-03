from __future__ import annotations

import json
from abc import abstractmethod
from queue import Queue
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from idm_agent.utils import getLogger

logger = getLogger(__name__)


def print_exit_on_error(res: ToolResult, error: str):
    if error:
        pair = (res.format_readable(), error)
        print(str(pair).encode().decode("unicode-escape"))
        exit(1)


FORMAT = Literal["base", "count", "file_base", "file_count"]
FILTER_KEY_OPT = Literal["tool", "group", "lint", "filename", "machine_applicable"]


class ToolResult(BaseModel):
    @abstractmethod
    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        raise NotImplementedError()

    @abstractmethod
    def format_readable(self, format: FORMAT = "base") -> str:
        raise NotImplementedError()

    @abstractmethod
    def format_raw(self) -> str:
        raise NotImplementedError()

    @abstractmethod
    def filter(self, keys: list[str], offset: int = 0, count: int = 0) -> ToolResult:
        raise NotImplementedError()


class CargoResultItem(BaseModel):
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    tag: str


class CargoResultItemLint(CargoResultItem):
    filename: str
    rendered: str
    machine_applicable: bool

    def __str__(self) -> str:
        tag_brackets = "".join([f"[{p}]" for p in self.tag.split("::")])
        mappl_bracket = "[machine_applicable]" if self.machine_applicable else ""
        return f"{mappl_bracket}[{self.filename}]{tag_brackets}\n{self.rendered}"


class CargoResultItemCCC(CargoResultItem):
    complexity: int
    count: int


class CargoResult(ToolResult):
    res_data_lint: list[CargoResultItemLint] = Field(default_factory=list)
    res_data_ccc: list[CargoResultItemCCC] = Field(default_factory=list)

    @staticmethod
    def from_merged(res_data: list[CargoResultItem]) -> CargoResult:
        res_data_lint = []
        res_data_ccc = []

        for item in res_data:
            if isinstance(item, CargoResultItemLint):
                res_data_lint.append(item)
            elif isinstance(item, CargoResultItemCCC):
                res_data_ccc.append(item)
            else:
                raise ValueError(f"Found invalid CargoResultItem: {item}")

        return CargoResult(res_data_lint=res_data_lint, res_data_ccc=res_data_ccc)

    def is_error_tag(self, tag: str):
        return tag.startswith(("rustc::error", "clippy::correctness"))

    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        found_res_count_dct = self.to_count_dct()
        if not found_res_count_dct:
            return True

        if initial_result:
            assert isinstance(initial_result, CargoResult)

            initial_res_count_dct = initial_result.to_count_dct()
            less_known_tags = False
            less_known_lints_of_tag = False

            less_known_tags = len(found_res_count_dct) < len(initial_res_count_dct)

            for tag in found_res_count_dct:
                if tag not in initial_res_count_dct:
                    logger.warning(f"unsuccessful: introduced new lint: {tag}")
                    return False

                if self.is_error_tag(tag):
                    logger.warning(f"unsuccessful: found error tag: {tag}")
                    return False

                if found_res_count_dct[tag] > initial_res_count_dct[tag]:
                    logger.warning(f"unsuccessful: increased known lint: {tag}")
                    return False

                if found_res_count_dct[tag] < initial_res_count_dct[tag]:
                    less_known_lints_of_tag = True

            return less_known_tags or less_known_lints_of_tag

        # be strict and disallow everything
        return not found_res_count_dct

    def has_machine_applicable_lint(self) -> bool:
        return any(item.machine_applicable for item in self.res_data_lint)

    @staticmethod
    def filter_keys_from_opts(
        item: CargoResultItemLint,
        opts: list[FILTER_KEY_OPT],
    ) -> list[str]:
        tag_parts = item.tag.split("::")
        assert len(tag_parts) == 3
        filename = item.filename
        mappl = item.machine_applicable

        opt2part = {
            "tool": tag_parts[0],
            "group": tag_parts[1],
            "lint": tag_parts[2],
            "filename": filename,
        }

        if mappl:
            opt2part["machine_applicable"] = "machine_applicable"

        return [opt2part[opt] for opt in opts]

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = -1,
    ) -> CargoResult:
        """Filters only the lints list"""

        filtered_items = self.res_data_lint

        if keys:
            filtered_items = []
            for item in self.res_data_lint:
                # always add existing errors
                if self.is_error_tag(item.tag):
                    filtered_items.append(item)
                    continue

                tag_parts = item.tag.split("::")
                filename = item.filename

                searchable = {*tag_parts, filename}
                if item.machine_applicable:
                    searchable.add("machine_applicable")

                if all(k in searchable for k in keys):
                    filtered_items.append(item)

        # Apply offset and count
        max_offset = len(self.res_data_lint) - 1
        offset = max(0, min(offset, max_offset))

        max_count = max_offset + 1
        count = min(count, max_count) if count > 0 else max_count
        filtered_items = filtered_items[offset : offset + count]

        return CargoResult(res_data_lint=filtered_items, res_data_ccc=self.res_data_ccc)

    def to_queue(self) -> Queue[CargoResultItemLint]:
        results = set(self.res_data_lint)

        queue = Queue()
        for item in results:
            queue.put(item)

        return queue

    def to_count_dct(self, by_file: bool = False) -> dict[str, Any]:
        counts = {}
        for item in self.res_data_lint:
            dct = counts
            if by_file:
                counts.setdefault(item.filename, {})
                dct = counts[item.filename]

            dct.setdefault(item.tag, 0)
            dct[item.tag] += 1

        return counts

    def sort_by_file(self) -> CargoResult:
        """Sorts in-place the underlying lint results"""
        self.res_data_lint.sort(key=lambda x: x.filename)
        return self

    def format_raw(self) -> str:
        all_data = self.res_data_lint + self.res_data_ccc
        return json.dumps([item.model_dump() for item in all_data], indent=2)

    def format_readable(self, format: FORMAT = "base") -> str:
        if format in ["count", "file_count"]:
            by_file = format == "file_count"
            counts = self.to_count_dct(by_file=by_file)
            return json.dumps(counts, indent=2)

        if format in ["base", "file_base"]:
            if format == "file_base":
                self.sort_by_file()

            ret_items = self.res_data_lint

            res = ""
            for idx, item in enumerate(ret_items, 1):
                res += f"{idx}) {item}\n\n"

            return res

        return f"Unknown format: {format}"


class TestsResultItem(BaseModel):
    __test__ = False

    tests: int = 0
    errors: int = 0
    failures: int = 0
    skipped: int = 0
    successes: int = 0
    incorrect_testcases: list[dict] | None = None
    warnings: list[str] = Field(default_factory=list)


class TestsResultBase(ToolResult):
    __test__ = False
    res_data: TestsResultItem = Field(default=TestsResultItem())

    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        keys = ["errors", "failures"]
        exp_error_count = 0

        if initial_result:
            assert isinstance(initial_result, TestsResultBase)
            initial_res_data = initial_result.res_data
            assert isinstance(initial_res_data, TestsResultItem)

            for key in keys:
                exp_error_count += initial_res_data.model_dump().get(key, 0)

        found_error_count = 0
        for key in keys:
            found_error_count += self.res_data.model_dump().get(key, 0)

        return found_error_count <= exp_error_count

    def filter(
        self,
        *_,
    ) -> TestsResultBase:
        return self

    def format_raw(self) -> str:
        return self.res_data.model_dump_json(indent=2)

    def format_readable(self, format: FORMAT = "base") -> str:
        return self.format_raw()


class ImmutableTestsResult(TestsResultBase):
    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        if not super().is_successful(initial_result):
            return False

        if initial_result:
            assert isinstance(initial_result, ImmutableTestsResult)
            # Immutable test suite: test count must not change
            if self.res_data.tests != initial_result.res_data.tests:
                logger.warning(
                    "unsuccessful: test count changed from %d to %d",
                    initial_result.res_data.tests,
                    self.res_data.tests,
                )
                return False

        return True


class MutableTestsResult(TestsResultBase):
    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        # Base check for errors
        if not super().is_successful(initial_result):
            return False

        if initial_result:
            assert isinstance(initial_result, MutableTestsResult)
            # Agent-generated test suite: test count must not decrease
            if self.res_data.tests < initial_result.res_data.tests:
                logger.warning(
                    "unsuccessful: test count decreased from %d to %d",
                    initial_result.res_data.tests,
                    self.res_data.tests,
                )
                return False

        return True
