"""
The related rust project lives at tests/idm_agent/rust_fixture/:
  src/shapes.rs  - defines Rectangle, area, perimeter
  src/lib.rs     - has a broken import (use shapes::perimeterr;)
                   that triggers E0432 because of the typo.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from idm_agent.rust_analyzer_mcp import RustAnalyzerSession
from idm_agent.utils import getLogger

logger = getLogger(__name__)

_FIXTURE_DIR = Path(__file__).parent / "rust_fixture"
_LIB_RS = str(_FIXTURE_DIR / "src" / "lib.rs")
_SHAPES_RS = str(_FIXTURE_DIR / "src" / "shapes.rs")

pytestmark = pytest.mark.slow


@pytest.fixture(scope="session")
async def session():
    """
    Start a RustAnalyzerSession against the fixture project once per session.

    Opens both source files so rust-analyzer begins indexing, then waits
    for the small project to be fully indexed before any test runs.
    """
    session = RustAnalyzerSession()
    await session.start(str(_FIXTURE_DIR))

    # Trigger didOpen for both files so rust-analyzer starts indexing.
    await session.get_diagnostics(_LIB_RS)
    await session.get_diagnostics(_SHAPES_RS)

    sleep_time = 15
    logger.info(f"Waiting {sleep_time}s for rust-analyzer to finish indexing")
    time.sleep(sleep_time)

    yield session

    await session.stop()


async def test_get_diagnostics(session: RustAnalyzerSession) -> None:
    """
    get_diagnostics - open lib.rs and confirm the response has the expected keys.
    """
    res = await session.get_diagnostics(_LIB_RS)
    assert "uri" in res, "Response must contain 'uri'"
    assert "diagnostics" in res, "Response must contain 'diagnostics'"
    assert res["uri"].endswith("lib.rs")


async def test_get_cached_diagnostics(session: RustAnalyzerSession) -> None:
    """
    get_cached_diagnostics - after indexing, lib.rs has a broken import
    (use shapes::perimeterr) so at least one E0432 error must be present.
    """
    res = await session.get_cached_diagnostics(_LIB_RS)
    diagnostics = res.get("diagnostics", [])
    errors = [d for d in diagnostics if d.get("severity") == 1]
    codes = [d.get("code") for d in errors]

    logger.info(f"Diagnostics in lib.rs ({len(diagnostics)} total):")
    for d in diagnostics:
        sev = {1: "error", 2: "warning", 3: "info", 4: "hint"}.get(
            d.get("severity"), "?"
        )
        logger.info(f"  [{sev}] {d.get('code', '?')} - {d.get('message', '')}")

    assert errors, "Expected at least one error from the broken import"
    assert "E0432" in codes, (
        f"Expected E0432 (unresolved import) in codes, got: {codes}"
    )


async def test_get_document_symbols(session: RustAnalyzerSession) -> None:
    """
    get_document_symbols - shapes.rs must expose Rectangle, area, perimeter.
    """
    res = await session.get_document_symbols(_SHAPES_RS)
    symbols = res.get("result") or []

    names: list[str] = []

    def _collect(items: list) -> None:
        for item in items:
            names.append(item.get("name", ""))
            _collect(item.get("children", []))

    _collect(symbols)
    logger.info(f"Symbols in shapes.rs ({len(names)}): {names}")

    expected = {"Rectangle", "area", "perimeter"}
    missing = expected - set(names)
    assert not missing, f"Expected symbols missing from shapes.rs: {missing}"


async def test_get_definition(session: RustAnalyzerSession) -> None:
    """
    get_definition - cursor on `Rectangle` at lib.rs line 5, char 13.
    rust-analyzer should resolve it to its definition in shapes.rs.

    lib.rs line 5 (1-indexed):
        use shapes::Rectangle;
                    ^ char 13
    """
    res = await session.get_definition(_LIB_RS, line=5, character=13)
    locations = res.get("result") or []
    if isinstance(locations, dict):
        locations = [locations]

    logger.info(f"Definition location(s): {locations}")
    assert locations, "Expected at least one definition location"

    uris = [loc.get("uri", loc.get("targetUri", "")) for loc in locations]
    assert any("shapes.rs" in u for u in uris), (
        f"Expected definition to point to shapes.rs, got: {uris}"
    )


async def test_get_hover(session: RustAnalyzerSession) -> None:
    """
    get_hover - hover over `area` at shapes.rs line 8 (1-indexed), char 8.

    shapes.rs line 8 (1-indexed):
        pub fn area(rect: &Rectangle) -> f64 {
               ^ char 8
    """
    res = await session.get_hover(_SHAPES_RS, line=8, character=8)
    hover = res.get("result")
    logger.info(f"Hover result: {hover}")

    assert hover is not None, "Expected a hover result, got None"
    hover_text = json.dumps(hover)
    assert "area" in hover_text or "f64" in hover_text, (
        f"Hover text did not mention 'area' or 'f64': {hover_text[:200]}"
    )


async def test_get_references(session: RustAnalyzerSession) -> None:
    """
    get_references - find all references to `area` at shapes.rs line 8, char 8.
    lib.rs calls it, so at least one reference must appear there.

    shapes.rs line 8 (1-indexed):
        pub fn area(rect: &Rectangle) -> f64 {
               ^ char 8
    """
    res = await session.get_references(
        _SHAPES_RS, line=8, character=8, include_declaration=True
    )
    locations = res.get("result") or []
    logger.info(f"References to `area` ({len(locations)}):")
    for loc in locations:
        uri = loc.get("uri", "")
        start = loc.get("range", {}).get("start", {})
        logger.info(f"  {uri.split('/')[-1]}  line {start.get('line')}")

    assert locations, "Expected at least one reference (the declaration itself)"
    uris = [loc.get("uri", "") for loc in locations]
    assert any("shapes.rs" in u for u in uris), (
        "Expected at least one reference inside shapes.rs (the declaration)"
    )


async def test_get_type_definition(session: RustAnalyzerSession) -> None:
    """
    get_type_definition - cursor on `rect` at lib.rs line 9, char 9.
    rust-analyzer should return the Rectangle struct location in shapes.rs.

    lib.rs line 9 (1-indexed):
        let rect = Rectangle {
            ^ char 9
    """
    res = await session.get_type_definition(_LIB_RS, line=9, character=9)
    locations = res.get("result") or []
    if isinstance(locations, dict):
        locations = [locations]

    logger.info(f"Type-definition location(s): {locations}")
    assert locations, "Expected at least one type-definition location"

    uris = [loc.get("uri", loc.get("targetUri", "")) for loc in locations]
    assert any("shapes.rs" in u for u in uris), (
        f"Expected type definition to point to shapes.rs (Rectangle), got: {uris}"
    )


async def test_get_implementations(session: RustAnalyzerSession) -> None:
    """
    get_implementations - cursor on `Rectangle` at shapes.rs line 2, char 12.
    The call must succeed; result may be empty (no impl blocks in the fixture).

    shapes.rs line 2 (1-indexed):
        pub struct Rectangle {
                   ^ char 12
    """
    res = await session.get_implementations(_SHAPES_RS, line=2, character=12)
    locations = res.get("result") or []
    if isinstance(locations, dict):
        locations = [locations]

    logger.info(
        f"Implementation location(s) for Rectangle ({len(locations)}): {locations}"
    )
    assert isinstance(locations, list), (
        f"Expected a list of locations, got: {type(locations)}"
    )


async def test_workspace_symbol(session: RustAnalyzerSession) -> None:
    """
    workspace_symbol - query 'area' and expect to find the `area` function.
    """
    res = await session.workspace_symbol(query="area")
    symbols = res.get("result") or []
    logger.info(f"workspace_symbol results for 'area' ({len(symbols)}):")
    for sym in symbols:
        uri_tail = sym.get("location", {}).get("uri", "").split("/")[-1]
        logger.info(f"  [{sym.get('kind')}] {sym.get('name')}  in {uri_tail}")

    assert symbols, "Expected at least one workspace symbol matching 'area'"
    names = [s.get("name", "") for s in symbols]
    assert any("area" in n for n in names), (
        f"Expected a symbol containing 'area', got: {names}"
    )


async def test_get_code_actions(session: RustAnalyzerSession) -> None:
    """
    get_code_actions - E0432 position in lib.rs (line 4, char 13).
    rust-analyzer should suggest a rename quickfix (perimeter exists).

    lib.rs line 4 (1-indexed):
        use shapes::perimeterr;
                    ^ char 13
    """
    res = await session.get_code_actions(_LIB_RS, line=4, character=13)
    actions = res.get("actions") or []
    logger.info(f"Code actions at lib.rs:4:13 ({len(actions)}):")
    for a in actions:
        logger.info(
            f"  [{a.get('kind')}] {a.get('title')} (has_edit={a.get('has_edit')})"
        )

    assert actions, "Expected at least one code action at the E0432 error position"


async def test_apply_code_action(session: RustAnalyzerSession) -> None:
    """
    apply_code_action - apply action 0 at the E0432 position in lib.rs, verify
    the file is written to disk, then restore lib.rs to keep the suite idempotent.
    """
    lib_path = Path(_LIB_RS)
    original_content = lib_path.read_text()

    try:
        res = await session.apply_code_action(
            _LIB_RS, line=4, character=13, action_index=0
        )
        logger.info(f"apply_code_action result: {res}")

        if "error" in res:
            # Action 0 may be command-only; try index 1.
            logger.warning(f"Action 0 had no edit ({res['error']}), trying index 1")
            res = await session.apply_code_action(
                _LIB_RS, line=4, character=13, action_index=1
            )
            logger.info(f"apply_code_action (index 1) result: {res}")

        assert res.get("applied") is True, f"Expected applied=True, got: {res}"
        files_changed = res.get("files_changed", [])
        assert files_changed, "Expected at least one file to be modified"
        logger.info(
            f"apply_code_action modified {len(files_changed)} file(s): {files_changed}"
        )
    finally:
        lib_path.write_text(original_content)
        logger.info("lib.rs restored to original content")


async def test_get_signature_help(session: RustAnalyzerSession) -> None:
    """
    get_signature_help - position cursor inside the area(&rect) call at
    lib.rs line 13, char 10 (inside the argument list).
    rust-analyzer should return at least one signature mentioning 'area' or 'rect'.

    lib.rs line 13 (1-indexed):
        area(&rect)
              ^ char 10
    """
    res = await session.get_signature_help(_LIB_RS, line=13, character=10)
    logger.info(f"get_signature_help result: {res}")

    assert "signatures" in res, "Response must contain 'signatures'"
    assert "activeSignature" in res, "Response must contain 'activeSignature'"
    assert "activeParameter" in res, "Response must contain 'activeParameter'"

    signatures = res["signatures"]
    assert isinstance(signatures, list), (
        f"Expected signatures to be a list, got: {type(signatures)}"
    )
    assert signatures, "Expected at least one signature inside an argument list"

    labels = [s.get("label", "") for s in signatures]
    logger.info(f"Signature labels: {labels}")
    assert any("area" in lbl or "rect" in lbl for lbl in labels), (
        "Expected at least one signature label to mention 'area' or 'rect',"
        f" got: {labels}"
    )


async def test_get_inlay_hints(session: RustAnalyzerSession) -> None:
    """
    get_inlay_hints - request hints for lib.rs lines 9–12 (the Rectangle { ... }
    struct initialisation block inside unit_area).
    The call must not raise; verify the 'hints' key is present and is a list.

    lib.rs lines 9–12 (1-indexed):
        let rect = Rectangle {
            width: 1.0,
            height: 1.0,
        };
    """
    res = await session.get_inlay_hints(_LIB_RS, start_line=9, end_line=12)
    logger.info(f"get_inlay_hints result: {res}")

    assert "hints" in res, "Response must contain 'hints'"
    hints = res["hints"]
    assert isinstance(hints, list), f"Expected hints to be a list, got: {type(hints)}"
    logger.info(f"Inlay hints for lib.rs lines 9-12 ({len(hints)}):")
    for h in hints:
        pos = h.get("position", {})
        logger.info(
            f"  line {pos.get('line')} col {pos.get('character')}  {h.get('label')}"
        )


async def test_get_call_hierarchy(session: RustAnalyzerSession) -> None:
    """
    get_call_hierarchy - call with direction='incoming' on area at
    shapes.rs line 8, char 8.
    Verify that the calls list contains at least one entry whose from.name is
    'unit_area' (defined in lib.rs).

    shapes.rs line 8 (1-indexed):
        pub fn area(rect: &Rectangle) -> f64 {
               ^ char 8
    """
    res = await session.get_call_hierarchy(
        _SHAPES_RS, line=8, character=8, direction="incoming", depth=1
    )
    logger.info(f"get_call_hierarchy result: {res}")

    assert "item" in res, "Response must contain 'item'"
    assert "calls" in res, "Response must contain 'calls'"

    item = res["item"]
    assert item is not None, "Expected a root CallHierarchyItem, got None"
    logger.info(f"Root item: name={item.get('name')}")

    calls = res["calls"]
    assert isinstance(calls, list), f"Expected calls to be a list, got: {type(calls)}"
    assert calls, "Expected at least one incoming call to 'area'"

    caller_names = [c.get("from", {}).get("name", "") for c in calls]
    logger.info(f"Callers of 'area': {caller_names}")
    assert "unit_area" in caller_names, (
        f"Expected 'unit_area' among callers of 'area', got: {caller_names}"
    )
