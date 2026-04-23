from agent.task_identity import build_group_signature, build_proc_id


def test_build_group_signature_normalizes():
    got = build_group_signature(["clippy", "style", "needless_return", "src/lib.rs"])
    assert got == "clippy-style-needless_return-src.lib.rs"


def test_build_group_signature_empty_fallback():
    got = build_group_signature(["", "   "])
    assert got == "all"


def test_build_proc_id_short_attempt_suffix():
    got = build_proc_id("clippy-style-needless_return-src.lib.rs", 3)
    assert got == "clippy-style-needless_return-src.lib.rs-a3"
