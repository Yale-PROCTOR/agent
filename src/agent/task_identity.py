from __future__ import annotations


def build_group_signature(filter_keys: list[str]) -> str:
    normalized = [key.strip().replace("/", ".") for key in filter_keys if key.strip()]
    if not normalized:
        return "all"
    return "-".join(normalized)


def build_proc_id(group_signature: str, attempt: int) -> str:
    return f"{group_signature}-a{attempt}"
