from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

from idm_agent.clippy_lint_map import ClippyLintMap, main

SAMPLE_HTML = """
<!DOCTYPE html>
<html>
<body>
<article id="needless_return">
  <span class="lint-group">complexity</span>
</article>
<article id="ptr_arg">
  <span class="lint-group">style</span>
  <h3>Past names</h3>
  <ul>
    <li>bad_ptr</li>
  </ul>
</article>
</body>
</html>
"""


def test_clippy_lint_map_create_and_load(tmp_path: Path, monkeypatch) -> None:
    group_file = tmp_path / "clippy_group_to_lint.json"
    lint_file = tmp_path / "clippy_lint_to_group.json"

    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_HTML
    mock_resp.raise_for_status.return_value = None

    monkeypatch.setattr("idm_agent.clippy_lint_map.requests.get", lambda url: mock_resp)

    mapper = ClippyLintMap(
        group_to_lint_file=group_file,
        lint_to_group_file=lint_file,
    )
    assert mapper.create_clippy_maps() is True

    assert group_file.exists()
    assert lint_file.exists()

    lint_to_group = json.loads(lint_file.read_text(encoding="utf-8"))
    assert lint_to_group["needless_return"] == "complexity"
    assert lint_to_group["ptr_arg"] == "style"
    assert lint_to_group["bad_ptr"] == "style"

    group_to_lint = json.loads(group_file.read_text(encoding="utf-8"))
    assert "needless_return" in group_to_lint["complexity"]
    assert "ptr_arg" in group_to_lint["style"]
    assert "bad_ptr" in group_to_lint["style"]

    # Verify loading uses files without calling network
    monkeypatch.setattr(
        "idm_agent.clippy_lint_map.requests.get",
        MagicMock(side_effect=AssertionError("Network should not be called")),
    )
    loaded_lint_to_group = mapper.load_lint_to_group()
    assert loaded_lint_to_group["needless_return"] == "complexity"

    loaded_group_to_lint = mapper.load_group_to_lint()
    assert "ptr_arg" in loaded_group_to_lint["style"]


def test_clippy_lint_map_main_skip_when_cached(tmp_path: Path, monkeypatch) -> None:
    group_file = tmp_path / "clippy_group_to_lint.json"
    lint_file = tmp_path / "clippy_lint_to_group.json"
    group_file.write_text("{}", encoding="utf-8")
    lint_file.write_text("{}", encoding="utf-8")

    mock_get = MagicMock(side_effect=AssertionError("Network called when files exist"))
    monkeypatch.setattr("idm_agent.clippy_lint_map.requests.get", mock_get)

    code = main(["--output-dir", str(tmp_path)])
    assert code == 0
    mock_get.assert_not_called()


def test_clippy_lint_map_main_force_refetch(tmp_path: Path, monkeypatch) -> None:
    group_file = tmp_path / "clippy_group_to_lint.json"
    lint_file = tmp_path / "clippy_lint_to_group.json"
    group_file.write_text("{}", encoding="utf-8")
    lint_file.write_text("{}", encoding="utf-8")

    mock_resp = MagicMock()
    mock_resp.text = SAMPLE_HTML
    mock_resp.raise_for_status.return_value = None
    mock_get = MagicMock(return_value=mock_resp)
    monkeypatch.setattr("idm_agent.clippy_lint_map.requests.get", mock_get)

    code = main(["--output-dir", str(tmp_path), "--force"])
    assert code == 0
    mock_get.assert_called_once()

    data = json.loads(lint_file.read_text(encoding="utf-8"))
    assert "needless_return" in data


def test_clippy_lint_map_main_network_failure(tmp_path: Path, monkeypatch) -> None:
    mock_get = MagicMock(side_effect=Exception("Connection refused"))
    monkeypatch.setattr("idm_agent.clippy_lint_map.requests.get", mock_get)

    code = main(["--output-dir", str(tmp_path)])
    assert code == 1
