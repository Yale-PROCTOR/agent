from __future__ import annotations

import json
from abc import abstractmethod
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

    def format_raw(self) -> str:
        return json.dumps(self.res_data, indent=2)

    @abstractmethod
    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> ToolResult:
        raise NotImplementedError()


class CargoResultBase(ToolResult):
    def __init__(self, res_data: list[dict]):
        super().__init__(res_data)

    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        found_res_count_dct = self.to_count_dct()
        if not found_res_count_dct:
            return True

        if initial_result:
            assert isinstance(initial_result, CargoResultBase)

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
    ) -> CargoResultBase:
        filtered_items = self.res_data

        if keys:
            filtered_items = []
            for item in self.res_data:
                tag_parts = item["tag"].split("::")
                filename = item.get("filename", "unknown")
                searchable = set(tag_parts + [filename])

                if all(k in searchable for k in keys):
                    filtered_items.append(item)

        # Apply offset and count
        offset = max(0, min(offset, len(self.res_data) - 1))
        count = max(0, count)
        filtered_items = filtered_items[offset : offset + count]

        return CargoResultBase(filtered_items)

    def to_count_dct(self, by_file: bool = False) -> dict:
        counts = {}
        for item in self.res_data:
            tag = str(item["tag"])
            if tag.startswith("ccc"):
                continue

            dct = counts
            filename = item.get("filename", "unknown")
            if by_file:
                counts.setdefault(filename, {})
                dct = counts[filename]

            dct.setdefault(tag, 0)
            dct[tag] += 1

        return counts

    def format_readable(self, format: FORMAT = "base") -> str:
        if format in ["count", "file_count"]:
            by_file = format == "file_count"
            counts = self.to_count_dct(by_file=by_file)
            return json.dumps(counts, indent=2)

        if format in ["base", "file_base"]:
            items_to_print = self.res_data
            if format == "file_base":
                items_to_print = sorted(
                    self.res_data, key=lambda x: x.get("filename", "unknown")
                )

            res = ""
            idx = 1
            for idx, item in enumerate(items_to_print, 1):
                tag = str(item["tag"])
                if tag.startswith("ccc"):
                    continue

                content = item["rendered"]
                filename = item.get("filename", "unknown")
                tag_brackets = "".join([f"[{p}]" for p in tag.split("::")])

                header = f"[{filename}]{tag_brackets}"
                res += f"{idx}) {header}\n{content}\n\n"
            return res

        raise ValueError(f"Unknown format: {format}")


class TestsResult(ToolResult):
    __test__ = False

    def __init__(self, res_data: dict):
        super().__init__(res_data)

    def is_successful(self, initial_result: ToolResult | None = None) -> bool:
        keys = ["errors", "failures"]
        exp_error_count = 0

        if initial_result:
            assert isinstance(initial_result, TestsResult)
            initial_res_data = initial_result.res_data

            for key in keys:
                assert key in initial_res_data
                exp_error_count += initial_res_data[key]

        found_error_count = 0
        for key in keys:
            assert key in self.res_data
            found_error_count += self.res_data[key]

        return found_error_count <= exp_error_count

    def filter(
        self,
        *_,
    ) -> TestsResult:
        return self

    def format_readable(self, format: FORMAT = "base") -> str:
        return json.dumps(self.res_data, indent=2)
