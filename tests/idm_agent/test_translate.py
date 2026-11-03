from __future__ import annotations

import multiprocessing
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

from idm_agent.representation import CargoResult, CargoResultItemLint
from idm_agent.task import TASK_MODE, Task, TaskTracker, build_proc_id
from idm_agent.translate import Translate
from idm_agent.worktree import TaskOutcome
from tests.idm_agent.conftest import DummyAgent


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
        disable_participants=[],
        max_attempts=3,
        workers=1,
    )
    if manager:
        # Re-initialize shared components with the provided manager for testing
        from idm_agent.queue import QueueManager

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
            first_pass.append(task.mode)

        mappl_pass = []
        while not translate.queue_manager.mappl_queue.empty():
            task = translate.queue_manager.mappl_queue.get_nowait()
            mappl_pass.append(task.mode)

        assert first_pass.count("agent") == 0
        assert mappl_pass.count("mappl") == 1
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
            tasks.append(task.mode)

        assert "mappl" in tasks
    finally:
        translate.manager.shutdown()


def test_Translate_refresh_main_state_uses_source_descriptors(tmp_path: Path):
    from tests.idm_agent.conftest import make_participant_pair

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

        refreshed = translate._refresh_main_state()

        assert calls == {"compile": 1, "clippy": 1}
        compile_result = refreshed.get("compile")
        clippy_result = refreshed.get("clippy")
        assert compile_result is not None
        assert clippy_result is not None
        assert cast(CargoResult, compile_result).res_data_lint == [compile_item]
        assert cast(CargoResult, clippy_result).res_data_lint == [clippy_item]
    finally:
        translate.manager.shutdown()


def test_process_single_task_drops_stale(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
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
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # Acquire in flight
        t.tracker.try_acquire_in_flight("sig", generation=0)

        t._process_single_task(0, task)

        metrics = t.tracker.get_metrics_dict()
        assert metrics["inflight_collision"] == 1
        assert metrics["dispatched"] == 0


def test_process_single_task_requeues_on_failure(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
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
            mode="agent",
            items={item1, item2},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        t.tracker.register_items({item1, item2})

        # Mark item1 as solved
        t.tracker.mark_solved(unsolved_items={item2})

        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        with (
            patch.object(t, "_dispatch_task", return_value=outcome) as mock_dispatch,
            patch.object(t, "_refresh_main_state", return_value={}),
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

        # Task should NOT be requeued (it's stale now, and the optimization drops it)
        assert t.queue_manager.agent_queue.empty()

        metrics = t.tracker.get_metrics_dict()
        assert metrics.get("stale_dropped", 0) == 0


def test_process_single_task_respects_max_attempts(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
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
                t.tracker.mark_solved(unsolved_items={item2})
                return {"compile": CargoResult(res_data_lint=[item2])}

            with patch.object(t, "_refresh_main_state", side_effect=mock_refresh):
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
            mode="agent",
            items={item1, item2},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        t.tracker.register_items({item1, item2})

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
            patch.object(t, "_refresh_main_state", return_value={}),
        ):
            t._process_single_task(0, task)
            assert mock_mappl.called


def test_process_single_task_requeues_on_refresh_failure(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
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
                t, "_refresh_main_state", side_effect=Exception("refresh error")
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


def test_process_single_task_requeues_on_new_gen_collision(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        sig = "collision-sig"
        task_new = Task(
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature=sig,
            generation=1,
        )

        # 1. Simulate a task being in-flight (implicitly gen 0)
        t.tracker.try_acquire_in_flight(sig, generation=0)

        # 2. Advance tracker generation to 1
        t.tracker.increment_generation()

        # 3. Attempt to process task_new (same sig, current gen)
        t._process_single_task(0, task_new)

        # 4. Verify task_new items were buffered instead of immediately re-queued
        assert t.queue_manager.agent_queue.empty()
        assert sig in t.tracker.deferred_items
        assert item in t.tracker.deferred_items[sig]

        # 5. Simulate the first worker finishing and releasing the lock
        # This should trigger the re-enqueue of buffered items
        outcome = TaskOutcome(proc_id="p", branch="b", success=True, reason="success")
        task_old = Task(
            mode="agent",
            items=set(),
            filter_keys=["k"],
            group_signature=sig,
            generation=1,
        )
        # We need to manually release and handle as _process_single_task would,
        # or mock try_acquire to succeed for this finishing task.
        with (
            patch.object(t.tracker, "try_acquire_in_flight", return_value="acquired"),
            patch.object(t, "_dispatch_task", return_value=outcome),
            patch.object(t, "_refresh_main_state", return_value={}),
        ):
            t._process_single_task(1, task_old)

        # 6. Now verify the deferred task was enqueued
        requeued = t.queue_manager.get()
        assert requeued is not None, "Task should have been enqueued"
        assert requeued.group_signature == sig
        assert item in requeued.items


def test_process_single_task_collision_does_not_release_lock(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        sig = "collision-sig"
        task_new = Task(
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature=sig,
            generation=1,
        )

        # 1. Simulate task being in-flight for Gen 0
        t.tracker.try_acquire_in_flight(sig, generation=0)

        # 2. Attempt to process task_new (collides)
        t._process_single_task(0, task_new)

        # 3. Verify lock is STILL HELD for Gen 0
        status = t.tracker.try_acquire_in_flight(sig, generation=1)
        assert status == "collision_new_gen"


def test_process_single_task_drops_redundant_fail_requeue(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        item = make_item()
        task = Task(
            mode="agent",
            items={item},
            filter_keys=["k"],
            group_signature="sig",
            generation=0,
        )

        # 1. Simulate generation advance while worker is processing
        def mock_dispatch(task, baseline):
            t.tracker.increment_generation()  # Move to gen 1
            return TaskOutcome(
                proc_id="p", branch="b", success=False, reason="task_failed"
            )

        with patch.object(t, "_dispatch_task", side_effect=mock_dispatch):
            t._process_single_task(0, task)

        # 2. Verify task was NOT re-queued (because it's now stale)
        assert t.queue_manager.agent_queue.empty()


def test_worktree_runner_uses_the_worktree_dir(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.worktree_dir = tmp_path / "work"
        t.main_git = MagicMock()

        runner = t._ensure_worktree_runner()

        assert runner.worktree_parent == tmp_path / "work"


def test_setup_commits_the_dirty_baseline(tmp_path: Path):
    (tmp_path / "Cargo.toml").write_text("[package]\nname = 'p'\n")

    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.stage_participants = {}

        with patch("idm_agent.translate.Git") as git_cls:
            assert t._setup() is True

        git_cls.return_value.commit_all.assert_called_once()
        assert t.main_git is git_cls.return_value


def test_worker_loop_does_not_create_worker_log_files(tmp_path: Path):
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)

        task = make_task(make_item())
        t.queue_manager.put(task)

        called = []

        def mock_process(worker_id: int, task: Any) -> None:
            called.append(worker_id)
            t.queue_manager.is_shutdown = True
            with t.queue_manager.condition:
                t.queue_manager.condition.notify_all()

        with patch.object(t, "_process_single_task", side_effect=mock_process):
            t._worker_loop(0)

        assert called == [0]
        worker_log = t.llm_file_log_dir / "worker_0.log"
        assert not worker_log.exists()


def test_openai_agent_silences_visualizer():
    from idm_agent.openai_agent import OpenAIAgent

    agent = OpenAIAgent(
        model_id="test-model",
        base_url="https://example.com",
        api_key="secret",
    )

    with (
        patch("idm_agent.openai_agent.LocalConversation") as mock_conv_cls,
        patch("idm_agent.openai_agent.LLM"),
        patch("idm_agent.openai_agent.Agent"),
    ):
        mock_instance = mock_conv_cls.return_value
        mock_instance.state.events = []
        mock_instance.state.execution_status.value = "completed"
        mock_instance.conversation_stats = MagicMock()

        agent.query("hello world")

        mock_conv_cls.assert_called_once()
        _, kwargs = mock_conv_cls.call_args
        assert kwargs.get("visualizer") is None
