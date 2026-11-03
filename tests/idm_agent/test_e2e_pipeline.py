from __future__ import annotations

import shutil
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from git import Repo

from idm_agent import main
from idm_agent.envelope import StageInput, StageOutput
from idm_agent.runner import STAGE_ID
from idm_agent.stage import run_stage
from idm_agent.translate import get_parser as translate_get_parser
from idm_agent.translate import main as translate_main
from tests.idm_agent.conftest import FakeAgent

RUST_FIXTURE_DIR = Path(__file__).parent / "rust_fixture"


def setup_rust_fixture(
    dest_dir: Path,
    *,
    fix_import: bool = True,
    make_clean: bool = False,
) -> Path:
    shutil.copytree(RUST_FIXTURE_DIR, dest_dir)
    lib_rs = dest_dir / "src" / "lib.rs"
    shapes_rs = dest_dir / "src" / "shapes.rs"

    if fix_import or make_clean:
        content = lib_rs.read_text(encoding="utf-8")
        lib_rs.write_text(content.replace("perimeterr", "perimeter"), encoding="utf-8")

    if make_clean:
        s_content = shapes_rs.read_text(encoding="utf-8")
        shapes_rs.write_text(
            s_content.replace("&Vec<Rectangle>", "&[Rectangle]"),
            encoding="utf-8",
        )

    repo = Repo.init(dest_dir)
    with repo.config_writer() as config:
        config.set_value("user", "name", "Test User")
        config.set_value("user", "email", "test@example.com")
    repo.git.add(all=True)
    repo.index.commit("Initial commit")
    return dest_dir


def fix_shapes_ptr_arg(prompt: str, workspace: Path | None) -> None:
    target_dir = workspace if workspace else Path.cwd()
    shapes_rs = target_dir / "src" / "shapes.rs"
    if shapes_rs.exists():
        content = shapes_rs.read_text(encoding="utf-8")
        if "&Vec<Rectangle>" in content:
            shapes_rs.write_text(
                content.replace("&Vec<Rectangle>", "&[Rectangle]"),
                encoding="utf-8",
            )


def test_e2e_stage_execution_with_fake_agent(tmp_path: Path, monkeypatch) -> None:
    in_rust = setup_rust_fixture(tmp_path / "in" / "rust")
    out_rust = tmp_path / "out" / "rust"
    artifacts_dir = tmp_path / "out" / "artifacts"

    stage_input = StageInput.model_validate(
        {
            "run_id": "run-e2e-1",
            "stage_id": STAGE_ID,
            "stage_index": 0,
            "inputs": {"rust_project": str(in_rust), "test_package": None},
            "outputs": {
                "rust_project": str(out_rust),
                "artifacts_dir": str(artifacts_dir),
            },
            "config": {
                "agent_type": "openai",
                "model_id": "test-fake-model",
                "workers": 2,
                "tool_timeout": 30.0,
                "llm_timeout": 30.0,
                "disable_participants": ["testinfra"],
            },
        }
    )

    fake_agent = FakeAgent(
        handler=fix_shapes_ptr_arg,
        response_text="Fake agent fixed ptr_arg in shapes.rs",
    )
    monkeypatch.setattr(
        "idm_agent.translate.get_agent",
        lambda config: fake_agent,
    )

    input_path = tmp_path / "stage_input.json"
    output_path = tmp_path / "stage_output.json"
    stage_input.write(input_path)

    exit_code = run_stage(input_path, output_path)
    assert exit_code == 0

    result = StageOutput.read(output_path)

    assert result.status == "success"
    assert result.metrics["changed"] is True
    assert result.metrics["initial_lints"] >= 1
    assert result.metrics["final_lints"] == 0

    # 1. Verify finalized project is delivered to out/rust
    delivered_shapes = out_rust / "src" / "shapes.rs"
    assert delivered_shapes.exists()
    assert "&Vec<Rectangle>" not in delivered_shapes.read_text(encoding="utf-8")
    assert "&[Rectangle]" in delivered_shapes.read_text(encoding="utf-8")

    # 2. Verify work/ directory is cleaned up
    work_dir = tmp_path / "work"
    if work_dir.exists():
        assert list(work_dir.iterdir()) == []

    # 3. Verify idiomaticity.log exists and has interleaved logs
    log_file = artifacts_dir / "idiomaticity.log"
    assert log_file.exists()
    log_content = log_file.read_text(encoding="utf-8")
    assert "MainProcess" in log_content
    assert "Process-" in log_content

    # 4. Verify no worker_{worker_id}.log files exist
    llm_logs_dir = artifacts_dir / "llm_response_logs"
    assert llm_logs_dir.exists()
    worker_logs = list(llm_logs_dir.glob("worker_*.log"))
    assert worker_logs == []

    # 5. Verify process-{proc_id}.txt exists and captures agent response
    process_logs = list(llm_logs_dir.glob("process-*.txt"))
    assert len(process_logs) >= 1
    proc_text = process_logs[0].read_text(encoding="utf-8")
    assert "Fake agent fixed ptr_arg in shapes.rs" in proc_text


def test_e2e_native_execution_with_fake_agent(tmp_path: Path, monkeypatch) -> None:
    source_project = setup_rust_fixture(tmp_path / "in_rust")

    fake_agent = FakeAgent(
        handler=fix_shapes_ptr_arg,
        response_text="Fake agent fixed ptr_arg in shapes.rs",
    )
    monkeypatch.setattr(
        "idm_agent.translate.get_agent",
        lambda config: fake_agent,
    )
    import subprocess

    orig_run = subprocess.run

    def fake_subprocess_run(cmd, *a, **kw):
        if "idm-translate" in cmd:
            idx = cmd.index("idm-translate")
            parsed = translate_get_parser().parse_args(cmd[idx + 1 :])
            translate_main(parsed)
            return MagicMock(returncode=0)
        return orig_run(cmd, *a, **kw)

    monkeypatch.setattr("idm_agent.main.subprocess.run", fake_subprocess_run)
    monkeypatch.setattr(main.Unsafety, "run_single", lambda *a, **k: None)
    monkeypatch.setattr(main.Idiomaticity, "run_single", lambda *a, **k: None)
    monkeypatch.setattr(main.Tests, "run_single", lambda *a, **k: None)

    from argparse import Namespace

    args = Namespace(
        mode="translation",
        source_project_dirs=[source_project],
        postfix="_fixed",
        model_id="test-fake-model",
        agent_host="remote_openai",
        test_vectors=None,
        testinfra_root=None,
    )
    translate_args = [
        "--workers",
        "2",
        "--tool_timeout",
        "30.0",
        "--llm_timeout",
        "30.0",
        "--disable_participants",
        "testinfra",
    ]

    main.Translation.run(args, translate_args, [])

    dest_root = tmp_path / f"{source_project.name}_test-fake-model_fixed"
    out_rust = dest_root / "out" / "rust"
    artifacts_dir = dest_root / "artifacts"

    # 1. Verify finalized project is delivered to out/rust
    delivered_shapes = out_rust / "src" / "shapes.rs"
    assert delivered_shapes.exists()
    assert "&Vec<Rectangle>" not in delivered_shapes.read_text(encoding="utf-8")
    assert "&[Rectangle]" in delivered_shapes.read_text(encoding="utf-8")

    # 2. Verify work/ directory is cleaned up
    work_dir = dest_root / "work"
    assert work_dir.exists()
    assert list(work_dir.iterdir()) == []

    # 3. Verify idiomaticity.log exists and has interleaved logs
    log_file = artifacts_dir / "idiomaticity.log"
    assert log_file.exists()
    log_content = log_file.read_text(encoding="utf-8")
    assert "MainProcess" in log_content
    assert "Process-" in log_content

    # 4. Verify no worker_{worker_id}.log files exist
    llm_logs_dir = artifacts_dir / "llm_response_logs"
    assert llm_logs_dir.exists()
    worker_logs = list(llm_logs_dir.glob("worker_*.log"))
    assert worker_logs == []

    # 5. Verify process-{proc_id}.txt exists and captures agent response
    process_logs = list(llm_logs_dir.glob("process-*.txt"))
    assert len(process_logs) >= 1
    proc_text = process_logs[0].read_text(encoding="utf-8")
    assert "Fake agent fixed ptr_arg in shapes.rs" in proc_text


def test_e2e_stage_already_clean_project_early_exits(
    tmp_path: Path, monkeypatch
) -> None:
    in_rust = setup_rust_fixture(tmp_path / "in" / "rust", make_clean=True)
    out_rust = tmp_path / "out" / "rust"
    artifacts_dir = tmp_path / "out" / "artifacts"

    stage_input = StageInput.model_validate(
        {
            "run_id": "run-e2e-clean",
            "stage_id": STAGE_ID,
            "stage_index": 0,
            "inputs": {"rust_project": str(in_rust), "test_package": None},
            "outputs": {
                "rust_project": str(out_rust),
                "artifacts_dir": str(artifacts_dir),
            },
            "config": {
                "agent_type": "openai",
                "model_id": "test-fake-model",
                "workers": 2,
                "tool_timeout": 30.0,
                "llm_timeout": 30.0,
                "disable_participants": ["testinfra"],
            },
        }
    )

    fake_agent = FakeAgent()
    monkeypatch.setattr(
        "idm_agent.translate.get_agent",
        lambda config: fake_agent,
    )

    input_path = tmp_path / "stage_input.json"
    output_path = tmp_path / "stage_output.json"
    stage_input.write(input_path)

    exit_code = run_stage(input_path, output_path)
    assert exit_code == 0

    result = StageOutput.read(output_path)
    assert result.status == "success"
    assert result.metrics["early_exit"] is True
    assert result.metrics["changed"] is False
    assert result.metrics["initial_lints"] == 0

    # Project delivered to out/rust
    assert (out_rust / "src" / "shapes.rs").exists()

    # work/ cleaned
    work_dir = tmp_path / "work"
    if work_dir.exists():
        assert list(work_dir.iterdir()) == []

    # idiomaticity.log exists
    log_file = artifacts_dir / "idiomaticity.log"
    assert log_file.exists()
    assert "MainProcess" in log_file.read_text(encoding="utf-8")


@pytest.mark.slow
def test_e2e_stage_agent_failure_and_retry(tmp_path: Path, monkeypatch) -> None:
    in_rust = setup_rust_fixture(tmp_path / "in" / "rust")
    out_rust = tmp_path / "out" / "rust"
    artifacts_dir = tmp_path / "out" / "artifacts"

    stage_input = StageInput.model_validate(
        {
            "run_id": "run-e2e-fail",
            "stage_id": STAGE_ID,
            "stage_index": 0,
            "inputs": {"rust_project": str(in_rust), "test_package": None},
            "outputs": {
                "rust_project": str(out_rust),
                "artifacts_dir": str(artifacts_dir),
            },
            "config": {
                "agent_type": "openai",
                "model_id": "test-fake-model",
                "workers": 1,
                "max_attempts": 2,
                "tool_timeout": 30.0,
                "llm_timeout": 30.0,
                "disable_participants": ["testinfra"],
            },
        }
    )

    # Handler does nothing, so the lint is never fixed
    fake_agent = FakeAgent(
        handler=lambda prompt, ws: None,
        response_text="Fake agent failed to fix",
    )
    monkeypatch.setattr(
        "idm_agent.translate.get_agent",
        lambda config: fake_agent,
    )

    input_path = tmp_path / "stage_input.json"
    output_path = tmp_path / "stage_output.json"
    stage_input.write(input_path)

    exit_code = run_stage(input_path, output_path)
    assert exit_code == 0

    result = StageOutput.read(output_path)
    assert result.status == "success"
    assert result.metrics["changed"] is False
    assert result.metrics["initial_lints"] == 1
    assert result.metrics["final_lints"] == 1
    assert result.metrics["lints_failed"] == 1
    assert result.metrics["tasks_semantic_failure"] >= 1

    # Original project delivered unmodified (reverted)
    delivered_shapes = out_rust / "src" / "shapes.rs"
    assert delivered_shapes.exists()
    assert "&Vec<Rectangle>" in delivered_shapes.read_text(encoding="utf-8")

    # work/ cleaned
    work_dir = tmp_path / "work"
    if work_dir.exists():
        assert list(work_dir.iterdir()) == []


@pytest.mark.slow
def test_e2e_stage_multi_file_concurrent_fixes(tmp_path: Path, monkeypatch) -> None:
    in_rust = setup_rust_fixture(tmp_path / "in" / "rust")
    lib_rs = in_rust / "src" / "lib.rs"
    lib_rs.write_text(
        lib_rs.read_text(encoding="utf-8")
        + "\npub fn extra_check(v: &Vec<i32>) -> usize {\n    v.len()\n}\n",
        encoding="utf-8",
    )
    repo = Repo(in_rust)
    repo.git.add(all=True)
    repo.index.commit("Add extra check lint in lib.rs")

    out_rust = tmp_path / "out" / "rust"
    artifacts_dir = tmp_path / "out" / "artifacts"

    stage_input = StageInput.model_validate(
        {
            "run_id": "run-e2e-multi",
            "stage_id": STAGE_ID,
            "stage_index": 0,
            "inputs": {"rust_project": str(in_rust), "test_package": None},
            "outputs": {
                "rust_project": str(out_rust),
                "artifacts_dir": str(artifacts_dir),
            },
            "config": {
                "agent_type": "openai",
                "model_id": "test-fake-model",
                "workers": 2,
                "tool_timeout": 30.0,
                "llm_timeout": 30.0,
                "disable_participants": ["testinfra"],
            },
        }
    )

    def fix_both_files(prompt: str, workspace: Path | None) -> None:
        target_dir = workspace if workspace else Path.cwd()
        shapes_file = target_dir / "src" / "shapes.rs"
        if shapes_file.exists():
            s = shapes_file.read_text(encoding="utf-8")
            if "&Vec<Rectangle>" in s:
                shapes_file.write_text(
                    s.replace("&Vec<Rectangle>", "&[Rectangle]"),
                    encoding="utf-8",
                )

        lib_file = target_dir / "src" / "lib.rs"
        if lib_file.exists():
            l_txt = lib_file.read_text(encoding="utf-8")
            if "&Vec<i32>" in l_txt:
                lib_file.write_text(
                    l_txt.replace("&Vec<i32>", "&[i32]"),
                    encoding="utf-8",
                )

    fake_agent = FakeAgent(
        handler=fix_both_files,
        response_text="Fake agent fixed ptr_arg across shapes and lib",
    )
    monkeypatch.setattr(
        "idm_agent.translate.get_agent",
        lambda config: fake_agent,
    )

    input_path = tmp_path / "stage_input.json"
    output_path = tmp_path / "stage_output.json"
    stage_input.write(input_path)

    exit_code = run_stage(input_path, output_path)
    assert exit_code == 0

    result = StageOutput.read(output_path)
    assert result.status == "success"
    assert result.metrics["changed"] is True
    assert result.metrics["initial_lints"] == 2
    assert result.metrics["final_lints"] == 0
    assert result.metrics["lints_solved"] == 2

    # Both files delivered fixed
    shapes_text = (out_rust / "src" / "shapes.rs").read_text(encoding="utf-8")
    lib_text = (out_rust / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "&Vec<Rectangle>" not in shapes_text and "&[Rectangle]" in shapes_text
    assert "&Vec<i32>" not in lib_text and "&[i32]" in lib_text

    # work/ cleaned
    work_dir = tmp_path / "work"
    if work_dir.exists():
        assert list(work_dir.iterdir()) == []
