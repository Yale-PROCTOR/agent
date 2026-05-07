from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

from agent.participants import StageParticipant
from agent.representation import CargoResult, CargoResultItemLint
from agent.task import TASK_MODE, Task, TaskTracker, build_proc_id
from agent.translate import Translate
from agent.worktree import TaskOutcome
from tests.conftest import DummyAgent


def make_translate(tmp_path: Path, manager: Any | None = None) -> Translate:
    t = Translate(
        project_dir=tmp_path,
        res_dir=tmp_path / "res",
        agent=DummyAgent(),
        custom_tools=[],
        mcp_tools=[],
        tool_timeout=1.0,
        llm_timeout=1.0,
        filter_key_opts=["tool", "group", "lint", "filename"],
        lint_to_group_dct={},
        release=True,
        disable_participants=["tests"],
        max_attempts=3,
        workers=1,
    )
    if manager:
        # Re-initialize shared components with the provided manager for testing
        from agent.queue import QueueManager

        t.tracker = TaskTracker(max_attempts=3, manager=manager)
        t.queue_manager = QueueManager(
            workers=1, filter_key_opts=t.filter_key_opts, manager=manager
        )
    return t


def make_item(
    filename: str = "src/lib.rs",
    *,
    machine_applicable: bool = False,
) -> CargoResultItemLint:
    return CargoResultItemLint(
        tag="clippy::style::needless_return",
        filename=filename,
        rendered=f"--> {filename}:1:1\nwarning",
        machine_applicable=machine_applicable,
    )


def make_task(
    item: CargoResultItemLint,
    *,
    mode: TASK_MODE = "agent",
    source: str = "compile",
    generation: int = 0,
) -> Task:
    filter_keys = (
        ["machine_applicable"]
        if mode == "mappl"
        else ["clippy", "style", "needless_return", item.filename]
    )
    group_signature = (
        "machine_applicable"
        if mode == "mappl"
        else f"clippy-style-needless_return-{item.filename.replace('/', '.')}"
    )
    return Task(
        source=source,
        mode=mode,
        items={item},
        filter_keys=filter_keys,
        group_signature=group_signature,
        generation=generation,
    )


def test_Translate_registry_set_get_roundtrip(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])

        translate.tracker.set_current_results({"compile": compile_result})

        assert (
            translate.tracker.get_current_results_snapshot().get("compile")
            == compile_result
        )
    finally:
        translate.manager.shutdown()


def test_Translate_registry_unknown_source_returns_none(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        assert translate.tracker.get_current_results_snapshot().get("unknown") is None
    finally:
        translate.manager.shutdown()


def test_Translate_registry_sets_multiple_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        compile_result = CargoResult(res_data_lint=[make_item("src/main.rs")])
        clippy_result = CargoResult(res_data_lint=[make_item("src/lib.rs")])

        translate.tracker.set_current_results(
            {
                "compile": compile_result,
                "clippy": clippy_result,
            }
        )

        results = translate.tracker.get_current_results_snapshot()
        assert results.get("compile") == compile_result
        assert results.get("clippy") == clippy_result
    finally:
        translate.manager.shutdown()


def test_Translate_build_proc_id_uses_generation(tmp_path: Path):
    filter_keys = ["clippy", "style", "needless_return", "src/lib.rs"]

    proc_id = build_proc_id(filter_keys, 0)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-g0"

    proc_id = build_proc_id(filter_keys, 2)
    assert proc_id == "clippy-style-needless_return-src.lib.rs-g2"


def test_Translate_enqueue_generation_requires_all_sources(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        compile_item = make_item("src/main.rs")
        clippy_item = make_item("src/lib.rs", machine_applicable=True)

        translate.tracker.set_current_results(
            {"compile": CargoResult(res_data_lint=[compile_item])}
        )
        translate._enqueue_generation_tasks()
        assert translate.queue_manager.agent_queue.empty()

        translate.tracker.set_current_results(
            {
                "compile": CargoResult(res_data_lint=[compile_item]),
                "clippy": CargoResult(res_data_lint=[clippy_item]),
            }
        )
        translate._enqueue_generation_tasks()
        assert not translate.queue_manager.agent_queue.empty()
    finally:
        translate.manager.shutdown()


def test_Translate_enqueue_generation_uses_descriptor_modes(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        compile_item = CargoResultItemLint(
            tag="rustc::warning::unused_mut",
            filename="src/main.rs",
            rendered="--> src/main.rs:1:1\nwarning",
            machine_applicable=True,
        )
        clippy_item = make_item("src/lib.rs", machine_applicable=True)

        translate.tracker.set_current_results(
            {
                "compile": CargoResult(res_data_lint=[compile_item]),
                "clippy": CargoResult(res_data_lint=[clippy_item]),
            }
        )

        translate._enqueue_generation_tasks()

        first_pass = []
        while not translate.queue_manager.agent_queue.empty():
            task = translate.queue_manager.agent_queue.get_nowait()
            first_pass.append((task.source, task.mode))

        mappl_pass = []
        while not translate.queue_manager.mappl_queue.empty():
            task = translate.queue_manager.mappl_queue.get_nowait()
            mappl_pass.append((task.source, task.mode))

        assert first_pass.count(("compile", "agent")) == 2
        assert first_pass.count(("clippy", "agent")) == 0
        assert mappl_pass.count(("compile", "mappl")) == 1
        assert mappl_pass.count(("clippy", "mappl")) == 0

        translate._enqueue_generation_tasks()
        second_pass = []
        while not translate.queue_manager.agent_queue.empty():
            task = translate.queue_manager.agent_queue.get_nowait()
            second_pass.append((task.source, task.mode))

        assert second_pass.count(("compile", "agent")) == 2
        assert second_pass.count(("clippy", "agent")) == 0
    finally:
        translate.manager.shutdown()


def test_Translate_enqueue_generation_allows_compile_mappl_only(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        compile_item = CargoResultItemLint(
            tag="rustc::warning::unused_mut",
            filename="src/main.rs",
            rendered="--> src/main.rs:1:1\nwarning",
            machine_applicable=True,
        )

        translate.tracker.set_current_results(
            {
                "compile": CargoResult(res_data_lint=[compile_item]),
                "clippy": CargoResult(res_data_lint=[]),
            }
        )

        translate._enqueue_generation_tasks()

        tasks = []
        while not translate.queue_manager.mappl_queue.empty():
            task = translate.queue_manager.mappl_queue.get_nowait()
            tasks.append((task.source, task.mode))

        assert ("compile", "mappl") in tasks
    finally:
        translate.manager.shutdown()


def test_Translate_refresh_state_from_main_uses_source_descriptors(tmp_path: Path):
    from tests.conftest import make_participant_pair

    translate = make_translate(tmp_path)
    try:
        compile_item = CargoResultItemLint(
            tag="clippy::style::test",
            filename="src/main.rs",
            rendered="test lint",
            machine_applicable=False,
        )
        clippy_item = CargoResultItemLint(
            tag="clippy::style::test2",
            filename="src/lib.rs",
            rendered="test lint 2",
            machine_applicable=False,
        )
        calls = {"compile": 0, "clippy": 0}

        def _compile_refresh(_fix: bool):
            calls["compile"] += 1
            return CargoResult(res_data_lint=[compile_item]), ""

        def _clippy_refresh(_fix: bool):
            calls["clippy"] += 1
            return CargoResult(res_data_lint=[clippy_item]), ""

        translate.stage_participants = make_participant_pair(
            compile_refresh_fn=_compile_refresh,
            clippy_refresh_fn=_clippy_refresh,
            compile_modes=("agent",),
            clippy_modes=("mappl", "agent"),
        )

        refreshed = translate._refresh_state_from_main()

        assert calls == {"compile": 1, "clippy": 1}
        compile_result = refreshed.get("compile")
        clippy_result = refreshed.get("clippy")
        assert compile_result is not None
        assert clippy_result is not None
        assert cast(CargoResult, compile_result).res_data_lint == [compile_item]
        assert cast(CargoResult, clippy_result).res_data_lint == [clippy_item]
    finally:
        translate.manager.shutdown()


def test_Translate_dispatch_task_fails_for_source_not_in_descriptors(tmp_path: Path):
    translate = make_translate(tmp_path)
    try:
        item = make_item()
        task = make_task(item, source="clippy")

        translate.stage_participants = {
            "compile": StageParticipant(
                name="compile",
                schedulable=True,
                enqueue_modes=("agent",),
                result_key="compile_lints_success",
                result_type="cargo",
                setup_fn=lambda: (CargoResult(), ""),
                refresh_fn=lambda _fix: (CargoResult(res_data_lint=[]), ""),
                check_fn=lambda _: (CargoResult(), ""),
                post_process_fn=None,
                exit_early_fn=None,
            )
        }
        translate.tracker.set_current_results(
            {"clippy": CargoResult(res_data_lint=[item])}
        )

        baseline = {"compile": CargoResult(res_data_lint=[])}
        assert translate._dispatch_task(task, baseline).success is False

    finally:
        translate.manager.shutdown()


def test_process_single_task_drops_stale(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Bump generation to 1
        t.tracker.increment_generation()

        t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["stale_dropped"] == 1
        assert metrics["dispatched"] == 0


def test_process_single_task_drops_on_collision(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Acquire in flight
        t.tracker.try_acquire_in_flight("sig")

        t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["inflight_collision"] == 1
        assert metrics["dispatched"] == 0


def test_process_single_task_requeues_on_failure(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        outcome = TaskOutcome(
            proc_id="p", branch="b", success=False, reason="task_failed"
        )
        with patch.object(t, "_dispatch_task", return_value=outcome):
            t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["dispatched"] == 1
        assert metrics["semantic_failure"] == 1

        # Should be back in the queue
        requeued = t.queue_manager.get()
        assert requeued is not None
        assert requeued.generation == 0
        assert requeued.items == {item}


def test_process_single_task_filters_exhausted_lints(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item1 = make_item("src/1.rs")
        item2 = make_item("src/2.rs")
        task = Task(
            source="compile",
            mode="agent",
            items={item1, item2},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Mark item1 as solved
        t.tracker.mark_solved({item1}, unsolved_items=set())

        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with (
            patch.object(t, "_dispatch_task", return_value=outcome) as mock_dispatch,
            patch.object(t, "_refresh_state_from_main", return_value={}),
        ):
            t._process_single_task(0, task)

            # mock_dispatch should have been called with ONLY item2
            args, _ = mock_dispatch.call_args
            dispatched_task = args[0]
            assert dispatched_task.items == {item2}


def test_process_single_task_drops_if_generation_bumps_during_processing(
    tmp_path: Path,
):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Simulate generation bump during _dispatch_task
        def mock_dispatch(task, baseline):
            t.tracker.increment_generation()  # Bump to 1
            return TaskOutcome(
                proc_id="p", branch="b", success=False, reason="task_failed"
            )

        with patch.object(t, "_dispatch_task", side_effect=mock_dispatch):
            t._process_single_task(0, task)

        # Task should be requeued with gen 1 (bumped)
        requeued = t.queue_manager.get()
        assert requeued is not None
        assert requeued.generation == 1

        # Next worker picks it up and does NOT drop it
        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with patch.object(t, "_dispatch_task", return_value=outcome):
            t._process_single_task(1, requeued)

        metrics = t.tracker.get_metrics_dict()
        assert metrics.get("stale_dropped", 0) == 0


def test_process_single_task_respects_max_attempts(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Set attempts to 2 (max is 3)
        with t.tracker.processed_lock:
            t.tracker.processed_items[item] = {"attempts": 2, "solved": False}

        outcome = TaskOutcome(
            proc_id="p", branch="b", success=False, reason="task_failed"
        )
        with patch.object(t, "_dispatch_task", return_value=outcome):
            t._process_single_task(0, task)
        # Should be back in the queue (attempts becomes 3)
        requeued = t.queue_manager.get()
        assert requeued is not None

        # Now it has 3 attempts
        outcome = TaskOutcome(
            proc_id="p", branch="b", success=False, reason="task_failed"
        )
        with patch.object(t, "_dispatch_task", return_value=outcome):
            t._process_single_task(1, requeued)

        # Should NOT be back in the queue (attempts becomes 4 > max)
        assert t.queue_manager.agent_queue.empty()


def test_process_single_task_partial_success_filtering(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item1 = make_item("src/1.rs")
        item2 = make_item("src/2.rs")
        task = Task(
            source="compile",
            mode="agent",
            items={item1, item2},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Dispatch succeeds, but merge finds only item1 solved
        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with patch.object(t, "_dispatch_task", return_value=outcome):

            def mock_refresh():
                # Simulate item1 solved, item2 still there
                t.tracker.mark_solved({item1, item2}, unsolved_items={item2})
                return {"compile": CargoResult(res_data_lint=[item2])}

            with patch.object(t, "_refresh_state_from_main", side_effect=mock_refresh):
                t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["success"] == 1

        # Task tracker should have item1 solved, item2 unsolved
        with t.tracker.processed_lock:
            assert t.tracker.processed_items[item1]["solved"] is True
            assert t.tracker.processed_items[item2]["solved"] is False


def test_mark_solved_from_results(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item1 = make_item("src/1.rs")
        item2 = make_item("src/2.rs")
        task = Task(
            source="compile",
            mode="agent",
            items={item1, item2},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # New results only contain item2
        refreshed = {"compile": CargoResult(res_data_lint=[item2])}

        t._mark_solved_from_results(task, refreshed)

        with t.tracker.processed_lock:
            assert t.tracker.processed_items[item1]["solved"] is True
            assert t.tracker.processed_items[item2]["solved"] is False


def test_process_mappl_task(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        # Create a new item since it's frozen
        item = CargoResultItemLint(
            tag=item.tag,
            filename=item.filename,
            rendered=item.rendered,
            machine_applicable=True,
        )
        task = Task(
            source="compile",
            mode="mappl",
            items={item},
            filter_keys=["machine_applicable"],
            group_signature="machine_applicable",
            generation=0,
        )

        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with (
            patch.object(
                t, "_process_machine_applicable_items_in_worktree", return_value=outcome
            ) as mock_mappl,
            patch.object(t, "_refresh_state_from_main", return_value={}),
        ):
            t._process_single_task(0, task)
            assert mock_mappl.called


def test_process_single_task_requeues_on_refresh_failure(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            source="compile",
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )
        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with (
            patch.object(t, "_dispatch_task", return_value=outcome),
            # Refresh fails (throws exception)
            patch.object(
                t, "_refresh_state_from_main", side_effect=Exception("refresh error")
            ),
        ):
            t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["integration_failure"] == 1

        # Task should be requeued
        requeued = t.queue_manager.get()
        assert requeued is not None
        assert requeued.items == {item}


def test_resolve_conflict_success_increments_metric(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        t.status_logs_dir.mkdir(parents=True, exist_ok=True)

        # Mock git and agent behavior
        t.git = MagicMock()
        t.git.git_get_unmerged_files.return_value = ["src/lib.rs"]
        t.agent = MagicMock()

        # Mock reading file content to not find conflict markers
        with (
            patch("pathlib.Path.read_text", return_value="no markers here"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            success = t._resolve_conflict(tmp_path, "proc_id", ["key"])

            assert success is True
            metrics = t.tracker.get_metrics_dict()
            assert metrics["conflict_resolved"] == 1
            assert metrics["conflict_failed"] == 0


def test_resolve_conflict_failure_increments_metric(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        t.status_logs_dir.mkdir(parents=True, exist_ok=True)

        # Mock git and agent behavior
        t.git = MagicMock()
        t.git.git_get_unmerged_files.return_value = ["src/lib.rs"]
        t.agent = MagicMock()

        # Mock reading file content to FIND conflict markers
        with (
            patch(
                "pathlib.Path.read_text",
                return_value="<<<<<<< HEAD\n=======\n>>>>>>> branch",
            ),
            patch("pathlib.Path.exists", return_value=True),
        ):
            success = t._resolve_conflict(tmp_path, "proc_id", ["key"])

            assert success is False
            metrics = t.tracker.get_metrics_dict()
            assert metrics["conflict_resolved"] == 0
            assert metrics["conflict_failed"] == 1


def test_resolve_conflict_exception_increments_metric(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        t.status_logs_dir.mkdir(parents=True, exist_ok=True)

        # Mock git and agent behavior
        t.git = MagicMock()
        t.git.git_get_unmerged_files.return_value = ["src/lib.rs"]
        # git_rebase_continue raises exception
        t.git.git_rebase_continue.side_effect = Exception("rebase error")
        t.agent = MagicMock()

        # Mock reading file content to not find conflict markers
        with (
            patch("pathlib.Path.read_text", return_value="no markers here"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            success = t._resolve_conflict(tmp_path, "proc_id", ["key"])

            assert success is False
            metrics = t.tracker.get_metrics_dict()
            assert metrics["conflict_resolved"] == 0
            assert metrics["conflict_failed"] == 1
