from __future__ import annotations
from collections.abc import Iterable
import json
from itertools import islice


def print_exit_on_error(res: ToolResult, error: str):
    if error:
        pair = (res.format_readable(), error)
        print(str(pair).encode().decode("unicode-escape"))
        exit(1)


class ToolResult:
    def __init__(self, res_dct: dict):
        self.res_dct = res_dct

    def is_successful(self) -> bool:
        return not self.res_dct

    def format_readable(self, prefix: str = "") -> str:
        raise NotImplementedError()

    def format_raw(self) -> str:
        return json.dumps(self.res_dct, indent=2)

    def filter(
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[ToolResult, str]:
        raise NotImplementedError()

    def _filter_dct(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[dict, str]:
        """
        Filters the own dictionary based on the ordering of the provided keys.
        If `count > 0` then only `count` elements are returned from the innermost value
        starting from the element at `offset`.

        Returns the new dictionary and an optional error message.
        If the keys are incompatible, an empty dictionary is returned with the
        corresponding error message.
        """
        if not self.res_dct or not keys:
            return self.res_dct, ""

        out_dct = {}

        dct_ptr = self.res_dct
        out_dct_ptr = out_dct

        key_chain = []
        key_len = len(keys)
        for idx, key in enumerate(keys):
            if key not in dct_ptr:
                if idx == 0:
                    # top-most not found is positive
                    return {}, ""
                else:
                    key_chain_str = ".".join(key_chain)
                    return {}, f"Found keys `{key_chain_str}`, but failed at {key}"

            key_chain.append(key)

            values = {}
            if idx == key_len - 1:
                values = dct_ptr[key]
                if isinstance(values, Iterable) and count > 0:
                    start = min(len(values), max(0, offset))
                    slice_len = max(0, count)

                    if isinstance(values, dict):
                        values = dict(islice(values.items(), start, slice_len))
                    elif isinstance(values, list):
                        values = list(islice(values, start, slice_len))

            out_dct_ptr[key] = values

            dct_ptr = dct_ptr[key]
            out_dct_ptr = out_dct_ptr[key]

        return out_dct, ""


class CargoResultBase(ToolResult):
    def __init__(self, base_dct: dict):
        super().__init__(base_dct)
        self.res_count = None
        self.res_file_count = None
        self.res_file_base = None

    def convert_to_count(self) -> CargoResultCount:
        # use cached version
        if self.res_count is None:
            self.res_count = CargoResultCount.from_res_base(self)

        return self.res_count

    def convert_to_file_base(self) -> CargoResultFile:
        # use cached version
        if self.res_file_base is None:
            self.res_file_base = CargoResultFile.from_res_base(self, "file_base")

        return self.res_file_base

    def convert_to_file_count(self) -> CargoResultFile:
        # use cached version
        if self.res_file_count is None:
            self.res_file_count = CargoResultFile.from_res_base(self, "file_count")

        return self.res_file_count

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[CargoResultBase, str]:
        new_res_dct, err = self._filter_dct(keys, offset, count)
        return CargoResultBase(new_res_dct), err

    def format_readable(self, prefix: str = "") -> str:
        """
        Formats a dictionary to a readable format based only on lints and errors.
        """
        res = ""
        idx = 1

        for key_0, dict_0 in self.res_dct.items():
            if key_0 == "cyclomatic_complexity_counts":
                continue

            for key_1, dict_1 in dict_0.items():
                for key_2, list_2 in dict_1.items():
                    for dict_3 in list_2:
                        content = dict_3["rendered"]
                        res += (
                            f"{idx}) {prefix}[{key_0}][{key_1}][{key_2}]\n{content}\n\n"
                        )
                        idx += 1

        return res.encode().decode("unicode-escape")


class CargoResultCount(ToolResult):
    def __init__(self, count_dct: dict):
        super().__init__(count_dct)

    @staticmethod
    def from_res_base(res_base: CargoResultBase) -> CargoResultCount:
        count_dct = CargoResultCount._to_count_dct(res_base.res_dct)
        return CargoResultCount(count_dct)

    @staticmethod
    def _to_count_dct(base_dct: dict) -> dict:
        """
        Converts the dictionary from base format to count format.
        The new dictionary contains number of lints encountered without details:
        {
            "rustc": {
                "level": {
                    "code": occurence_count,
                }
            },
            "clippy": {
                "group": {
                    "lint": occurence_count,
                }
            },
        }
        """
        res_dct = {}

        for key_0, dict_0 in base_dct.items():
            if key_0 == "cyclomatic_complexity_counts":
                res_dct[key_0] = dict(dict_0)
                continue

            res_dct.setdefault(key_0, {})

            for key_1, dict_1 in dict_0.items():
                res_dct[key_0].setdefault(key_1, {})

                for key_2, list_2 in dict_1.items():
                    cnt_2 = len(list_2)
                    res_dct[key_0][key_1].setdefault(key_2, cnt_2)

        return res_dct

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[CargoResultCount, str]:
        new_count_dct, err = self._filter_dct(keys, offset, count)
        return CargoResultCount(new_count_dct), err

    def format_readable(self, prefix: str = "") -> str:
        dct = self.res_dct
        target_str = " : "

        if target_str in prefix:
            pre_key, pre_val = prefix.split(target_str)
            dct = {
                pre_key.strip(): pre_val.strip(),
                **self.res_dct,
            }

        return json.dumps(dct, indent=2)


class CargoResultFile(ToolResult):
    def __init__(self, file_dct: dict, format: str):
        super().__init__(file_dct)
        self.format = format

        if format not in ["file_base", "file_count"]:
            raise ValueError(f"Invalid file format: {format}")

        self.proc_res_dct = {}
        for filename, base_dct in self.res_dct.items():
            prefix = f"[{filename}]"
            inner_res = CargoResultBase(base_dct)

            if format == "file_count":
                prefix = f"filename : {filename}"
                inner_res = inner_res.convert_to_count()

            self.prefix = prefix
            self.proc_res_dct[filename] = inner_res.res_dct

    @staticmethod
    def from_res_base(res_base: CargoResultBase, format: str) -> CargoResultFile:
        file_dct = CargoResultFile._to_file_dct(res_base.res_dct)
        return CargoResultFile(file_dct, format)

    @staticmethod
    def _to_file_dct(base_dct: dict) -> dict:
        """
        Converts the dictionary from base format to file format.
        The new dictionary groups lints by filename:
        {
            filename: {
                "rustc": {
                    "level": {
                        "code": [{}, ...],
                    }
                },
                "clippy": {
                    "group": {
                        "lint": [{}, ...],
                    }
                },
            }
        }
        """
        res_dct = {}

        for key_0, dict_0 in base_dct.items():
            if key_0 == "cyclomatic_complexity_counts":
                continue

            for key_1, dict_1 in dict_0.items():
                for key_2, dict_list_2 in dict_1.items():
                    for dct in dict_list_2:
                        filename = dct.get("filename", "unknown")
                        res_dct.setdefault(filename, {})
                        res_dct[filename].setdefault(key_0, {})
                        res_dct[filename][key_0].setdefault(key_1, {})
                        res_dct[filename][key_0][key_1].setdefault(key_2, [])

                        res_dct[filename][key_0][key_1][key_2].append(dct)

        return res_dct

    def is_file_base(self):
        return self.format == "file_base"

    def is_file_count(self):
        return self.format == "file_count"

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[CargoResultFile, str]:
        new_file_dct, err = self._filter_dct(keys, offset, count)
        return CargoResultFile(new_file_dct, self.format), err

    def format_readable(self, prefix: str = "") -> str:
        if self.format == "file_base":
            res = ""
            for filename, inner_dct in self.proc_res_dct.items():
                res += CargoResultBase(inner_dct).format_readable(self.prefix)
            return res

        elif self.format == "file_count":
            return json.dumps(self.proc_res_dct, indent=2)

        else:
            return "<None>"


class TestsResult(ToolResult):
    def __init__(self, res_dct: dict):
        super().__init__(res_dct)

    def is_successful(self) -> bool:
        assert "errors" in self.res_dct and "failures" in self.res_dct
        return self.res_dct["errors"] + self.res_dct["failures"] == 0

    def filter(
        self,
        keys: list[str],
        offset: int = 0,
        count: int = 0,
    ) -> tuple[TestsResult, str]:
        return self, ""

    def format_readable(self, prefix: str = "") -> str:
        res = json.dumps(self.res_dct, indent=2)
        return res.encode().decode("unicode-escape")
