from __future__ import annotations

import json
from abc import abstractmethod
from dataclasses import asdict, dataclass
from queue import Queue
from typing import Any, Literal

from agent.utils import getLogger

logger = getLogger(__name__)


def print_exit_on_error(res: ToolResult, error: str):
    if error:
        pair = (res.format_readable(), error)
        print(str(pair).encode().decode("unicode-escape"))
        exit(1)


FORMAT = Literal["base", "count", "file_base", "file_count"]


class ToolResult:
    def __init__(self, res_data: Any):
        self.res_data = res_data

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


@dataclass(frozen=True)
class CargoResultItem:
    tag: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CargoResultItemLint(CargoResultItem):
    filename: str
    rendered: str


@dataclass(frozen=True)
class CargoResultItemCCC(CargoResultItem):
    complexity: int
    count: int


class CargoResult(ToolResult):
    def __init__(self, res_data: list[CargoResultItem]):
        super().__init__(res_data)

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

                if tag.startswith("rustc::error"):
                    logger.warning(f"unsuccessful: found rustc::error: {tag}")
                    return False

                if found_res_count_dct[tag] > initial_res_count_dct[tag]:
                    logger.warning(f"unsuccessful: increased known lint: {tag}")
                    return False

                if found_res_count_dct[tag] < initial_res_count_dct[tag]:
                    less_known_lints_of_tag = True

            return less_known_tags or less_known_lints_of_tag

        # be strict and disallow everything
        return not found_res_count_dct

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 10,
    ) -> CargoResult:
        filtered_items = self.res_data

        if keys:
            filtered_items = []
            for item in self.res_data:
                # always add existing errors
                if item.tag.startswith("rustc::error"):
                    filtered_items.append(item)
                    continue

                tag_parts = item.tag.split("::")
                filename = item.filename
                searchable = set(tag_parts + [filename])

                if all(k in searchable for k in keys):
                    filtered_items.append(item)

        # Apply offset and count
        offset = max(0, min(offset, len(self.res_data) - 1))
        count = max(0, count)
        filtered_items = filtered_items[offset : offset + count]

        return CargoResult(filtered_items)

    def to_queue(self) -> Queue[CargoResultItemLint]:
        results = set(self.res_data)

        queue = Queue()
        for item in results:
            if isinstance(item, CargoResultItemCCC):
                continue

            queue.put(item)

        return queue

    def to_count_dct(self, by_file: bool = False) -> dict:
        counts = {}
        for item in self.res_data:
            if isinstance(item, CargoResultItemCCC):
                continue

            dct = counts
            if by_file:
                counts.setdefault(item.filename, {})
                dct = counts[item.filename]

            dct.setdefault(item.tag, 0)
            dct[item.tag] += 1

        return counts

    def sort_by_file(self) -> CargoResult:
        """Sorts in-place the underlying results"""
        self.res_data = sorted(self.res_data, key=lambda x: x.filename)
        return self

    def format_raw(self) -> str:
        return json.dumps([item.to_dict() for item in self.res_data], indent=2)

    def format_readable(self, format: FORMAT = "base") -> str:
        if format in ["count", "file_count"]:
            by_file = format == "file_count"
            counts = self.to_count_dct(by_file=by_file)
            return json.dumps(counts, indent=2)

        if format in ["base", "file_base"]:
            if format == "file_base":
                self.sort_by_file()

            ret_items = self.res_data

            res = ""
            for idx, item in enumerate(ret_items, 1):
                if isinstance(item, CargoResultItemCCC):
                    continue

                tag_brackets = "".join([f"[{p}]" for p in item.tag.split("::")])
                header = f"[{item.filename}]{tag_brackets}"
                res += f"{idx}) {header}\n{item.rendered}\n\n"

            return res

        return f"Unknown format: {format}"


@dataclass(frozen=True)
class TestsResultItem:
    __test__ = False

    tests: int = -1
    errors: int = -1
    failures: int = -1
    skipped: int = -1
    successes: int = -1
    incorrect_testcases: list[dict] | None = None

    def to_dict(self) -> dict:
        return asdict(self)


class TestsResult(ToolResult):
    __test__ = False

    def __init__(self, res_data: TestsResultItem):
        super().__init__(res_data)

    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        keys = ["errors", "failures"]
        exp_error_count = 0

        if initial_result:
            assert isinstance(initial_result, TestsResult)
            initial_res_data = initial_result.res_data
            assert isinstance(initial_res_data, TestsResultItem)

            for key in keys:
                exp_error_count += initial_res_data.to_dict().get(key, 0)

        found_error_count = 0
        for key in keys:
            found_error_count += self.res_data.to_dict().get(key, 0)

        return found_error_count <= exp_error_count

    def filter(
        self,
        *_,
    ) -> TestsResult:
        return self

    def format_raw(self) -> str:
        return json.dumps(self.res_data.to_dict(), indent=2)

    def format_readable(self, format: FORMAT = "base") -> str:
        return self.format_raw()
