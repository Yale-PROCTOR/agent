from __future__ import annotations

import json
from abc import abstractmethod
from typing import Any


def print_exit_on_error(res: ToolResult, error: str):
    if error:
        pair = (res.format_readable(), error)
        print(str(pair).encode().decode("unicode-escape"))
        exit(1)


class ToolResult:
    def __init__(self, res_data: Any):
        self.res_data = res_data

    def is_successful(self) -> bool:
        return not self.res_data

    @abstractmethod
    def format_readable(self, format: str = "base") -> str:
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

    def format_readable(self, format: str = "base") -> str:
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

    def __init__(self, res_dct: dict):
        super().__init__(res_dct)

    def is_successful(self) -> bool:
        assert "errors" in self.res_data and "failures" in self.res_data
        return self.res_data["errors"] + self.res_data["failures"] == 0

    def filter(
        self,
        *_,
    ) -> TestsResult:
        return self

    def format_readable(self, format: str = "base") -> str:
        return json.dumps(self.res_data, indent=2)
