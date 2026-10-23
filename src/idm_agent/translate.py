import json
import multiprocessing
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from contextlib import contextmanager
from os import chdir, cpu_count, environ
from pathlib import Path
from time import monotonic, time
from typing import Any, get_args

from idm_agent.base_agent import AgentResponse, BaseAgent
from idm_agent.clippy_lint_map import ClippyLintMap
from idm_agent.config import PARTICIPANTS, RunConfig
from idm_agent.editor import EDITOR_TOOLS
from idm_agent.git_ops import GIT_TOOLS, Git
from idm_agent.glob import GlobTool
from idm_agent.grep import GrepTool
from idm_agent.openai_agent import OpenAIAgent
from idm_agent.participants import (
    StageParticipant,
    init_stage_participants,
)
from idm_agent.post_check import post_check_and_update
from idm_agent.prompts import (
    create_conflict_resolution_prompt,
    create_instructions_prompt,
)
from idm_agent.queue import QueueManager
from idm_agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    ToolResult,
)
from idm_agent.result import RunResult, Usage
from idm_agent.task import (
    Task,
    TaskTracker,
    build_generation_tasks,
    build_proc_id,
    transform_mappl_to_agent_tasks,
)
from idm_agent.utils import getLogger, setLevelOH
from idm_agent.worktree import TaskOutcome, WorktreeTaskRunner

logger = getLogger(__name__)


class Translate:
    def __init__(
        self,
        project_dir: Path,
        res_dir: Path,
        agent: BaseAgent,
        custom_tools: list[str],
        mcp_tools: list[str],
        tool_timeout: float,
        llm_timeout: float,
        filter_key_opts: list[FILTER_KEY_OPT],
        lint_to_group_dct: dict,
        release: bool,
        disable_participants: list[str],
        max_attempts: int,
        workers: int,
        test_package: Path | None = None,
        testinfra_root: Path | None = None,
        worktree_dir: Path | None = None,
    ):
        self.project_id = project_dir.as_posix()
        self.project_dir = project_dir.resolve()
        self.res_dir = res_dir
        self.agent = agent
        self.custom_tools = custom_tools or []
        self.mcp_tools = mcp_tools or []
        self.tool_timeout = tool_timeout
        self.llm_timeout = llm_timeout
        self.filter_key_opts = filter_key_opts
        self.lint_to_group_dct = lint_to_group_dct
        self.release = release
        self.disable_participants = disable_participants
        self.max_attempts = max_attempts
        self.manager = multiprocessing.Manager()

        self.llm_file_log_dir = res_dir / "llm_response_logs"
        self.status_logs_dir = res_dir / "status_logs"

        self.git: Git
        self.main_git: Git
        self.merge_lock = self.manager.Lock()

        self.stage_participants: dict[str, StageParticipant] = init_stage_participants(
            release=release,
            lint_to_group_dct=lint_to_group_dct,
            tool_timeout=tool_timeout,
            disable_participants=disable_participants,
            test_package=test_package,
            testinfra_root=testinfra_root,
        )

        self.tracker = TaskTracker(max_attempts=max_attempts, manager=self.manager)
        self.queue_manager = QueueManager(
            workers=workers,
            filter_key_opts=filter_key_opts,
            manager=self.manager,
        )
        self.workers = workers
        self.worktree_runner: WorktreeTaskRunner | None = None
        self.worktree_dir = worktree_dir
        self.initial_lints = 0
        self.setup_error: str | None = None

    @contextmanager
    def _worktree_scope(self, worktree_path: Path):
        previous_project_dir = self.project_dir
        previous_project_id = self.project_id
        previous_git = self.git
        try:
            chdir(worktree_path)
            logger.info(f"{previous_project_dir} -> {worktree_path}")
            self.project_dir = worktree_path.resolve()
            self.project_id = self.project_dir.as_posix()
            self.git = Git(self.project_dir)
            yield
        finally:
            chdir(previous_project_dir)
            logger.info(f"{previous_project_dir} <- {worktree_path}")
            self.project_dir = previous_project_dir
            self.project_id = previous_project_id
            self.git = previous_git

    def _results_read_lock(self):
        return self.tracker.results_read_lock()

    def _results_write_lock(self):
        return self.tracker.results_write_lock()

    def _setup(self) -> bool:
        cargo_toml = self.project_dir / "Cargo.toml"
        if not cargo_toml.exists():
            self.setup_error = f"{cargo_toml} does not exist"
            logger.critical(self.setup_error)
            return False

        self.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        self.status_logs_dir.mkdir(parents=True, exist_ok=True)

        chdir(self.project_dir)

        for name, participant in self.stage_participants.items():
            result, err = participant.setup()
            if err:
                logger.warning(f"Error during initial {name}: {err}")

            with self._results_write_lock():
                self.tracker.current_results[name] = result

            if isinstance(result, CargoResult):
                self.tracker.register_items(result.res_data_lint)

            lint_count = (
                len(result.res_data_lint) if isinstance(result, CargoResult) else 0
            )
            logger.info(
                f"Initial {name} result ({lint_count}):\n"
                f"{result.format_readable('file_count')}"
            )
            participant.post_process(result)

        self.initial_lints = self._count_lints()

        for p in self.stage_participants.values():
            if p.schedulable:
                with self._results_read_lock():
                    result = self.tracker.current_results.get(p.name)
                if result and p.should_exit_early(result):
                    logger.info(f"Initial {p.name} resolved everything")
                    return False

        self._enqueue_generation_tasks()

        self.git = Git(self.project_dir)
        self.main_git = self.git
        self.git.commit_all("Baseline before the idiomaticity run")
        self._ensure_worktree_runner()

        return True

    def _refresh_main_state(self) -> dict[str, ToolResult]:
        refreshed_results: dict[str, ToolResult] = {}
        for name, participant in self.stage_participants.items():
            result, err = participant.refresh(fix=False)
            if err:
                logger.warning(f"Error refreshing {name} state: {err}")
            refreshed_results[name] = result

        return refreshed_results

    def _ensure_worktree_runner(self) -> WorktreeTaskRunner:
        if self.worktree_runner is None:
            self.worktree_runner = WorktreeTaskRunner(
                main_git=self.main_git,
                merge_lock=self.merge_lock,
                worktree_parent=self.worktree_dir,
            )
        return self.worktree_runner

    def _run_task_in_worktree(
        self,
        proc_id: str,
        task_fn,
        conflict_resolution_fn=None,
        post_rebase_check_fn=None,
    ) -> TaskOutcome:
        return self._ensure_worktree_runner().run_task(
            proc_id=proc_id,
            task_fn=task_fn,
            worktree_scope_factory=self._worktree_scope,
            conflict_resolution_fn=conflict_resolution_fn,
            post_rebase_check_fn=post_rebase_check_fn,
        )

    def _missing_required_sources(self) -> list[str]:
        with self._results_read_lock():
            return [
                name
                for name, p in self.stage_participants.items()
                if p.schedulable and name not in self.tracker.current_results
            ]

    def _enqueue_generation_tasks(self):
        missing_sources = self._missing_required_sources()
        if missing_sources:
            logger.warning(
                "Cannot enqueue generation tasks without required sources: "
                f"{missing_sources}"
            )
            return

        generation = self.tracker.get_generation()
        current_results = self.tracker.get_current_results_snapshot()

        all_lints = set()
        for result in current_results.values():
            if isinstance(result, CargoResult):
                all_lints.update(result.res_data_lint)
        self.tracker.register_items(all_lints)

        tasks = build_generation_tasks(
            stage_participants=self.stage_participants,
            current_results=current_results,
            generation=generation,
            filter_key_opts=self.filter_key_opts,
        )

        for task in tasks:
            self.queue_manager.put(task)

    def _query_agent(self, **kwargs: Any) -> AgentResponse:
        """Query the agent and account for the LLM usage of the conversation."""
        response = self.agent.query(**kwargs)

        try:
            self.tracker.add_usage(response.usage())
        except Exception as e:
            # accounting must never fail a translation
            logger.warning(f"Could not record the LLM usage: {e}")

        return response

    def usage_summary(self) -> Usage:
        return self.tracker.get_usage()

    def _count_lints(self) -> int:
        count = 0
        for result in self.tracker.get_current_results_snapshot().values():
            if isinstance(result, CargoResult):
                count += len(result.res_data_lint)
        return count

    def _build_result(self, early_exit: bool = False) -> RunResult:
        return RunResult(
            early_exit=early_exit,
            error=self.setup_error,
            initial_lints=self.initial_lints,
            final_lints=self._count_lints(),
            lints=self.tracker.get_lint_metrics_dict(),
            tasks=self.tracker.get_metrics_dict(),
            usage=self.usage_summary(),
        )

    def _log_worker_metrics(self):
        metrics_dct = self.tracker.get_metrics_dict()
        lint_metrics_dct = self.tracker.get_lint_metrics_dict()
        logger.info(f"TaskMetrics:\n{json.dumps(metrics_dct, indent=2)}")
        logger.info(f"LintMetrics:\n{json.dumps(lint_metrics_dct, indent=2)}")

    def _log_processed_items(self):
        solved = []
        unsolved = []

        with self.tracker.processed_lock:
            for item, info_dct in self.tracker.processed_items.items():
                if info_dct.get("solved", False):
                    solved.append(item)
                else:
                    unsolved.append(item)

        solved_str = CargoResult.from_merged(solved).format_readable("count")
        unsolved_str = CargoResult.from_merged(unsolved).format_readable("count")

        logger.info(f"Solved items ({len(solved)}):\n{solved_str}")
        logger.info(f"Unsolved items ({len(unsolved)}):\n{unsolved_str}")

    def _build_mcp_config(self) -> dict:
        servers: dict = {}
        for name in self.mcp_tools:
            if name not in self.agent.mcp_server_configs:
                logger.warning(f"Provided unavailable mcp tool: {name}")
                continue

            server_config = self.agent.mcp_server_configs[name]
            if name == "rust_analyzer_mcp":
                server_config["args"][-1] = self.project_dir.as_posix()

            servers[name] = server_config
            logger.info(f"MCP server '{name}' added to config")

        return {"mcpServers": servers} if servers else {}

    def _get_prompt_and_tools_specs(
        self,
        filter_keys: list[str] | None = None,
        is_conflict_resolution: bool = False,
    ) -> tuple[str, list[tuple[str, dict]]]:

        available_tool_specs: dict[str, dict] = {}
        filter_keys = filter_keys or []

        for participant in self.stage_participants.values():
            spec = participant.get_tool_spec(filter_keys)
            if spec:
                available_tool_specs[participant.tool_name] = spec

        available_tool_specs[GIT_TOOLS] = {"project_dir": self.project_dir}
        available_tool_specs[EDITOR_TOOLS] = {}
        available_tool_specs[GlobTool.name] = {}
        available_tool_specs[GrepTool.name] = {}

        for name in available_tool_specs:
            assert name in BaseAgent.available_tool_names

        tool_specs: list[tuple[str, dict]] = []
        custom_tool_names: list[str] = []
        for name in self.custom_tools:
            if name not in available_tool_specs:
                logger.warning(f"Provided unavailable custom tool: {name}")
                continue
            custom_tool_names.append(name)
            tool_specs.append((name, available_tool_specs[name]))

        if is_conflict_resolution:
            prompt = create_conflict_resolution_prompt()
        else:
            prompt = create_instructions_prompt(custom_tool_names)

        return prompt, tool_specs

    def _post_check(
        self,
        status_json: Path,
        filter_keys: list[str],
        use_fix: bool,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        return post_check_and_update(
            git=self.git,
            stage_participants=self.stage_participants,
            model_id=self.agent.model_id,
            tracker=self.tracker,
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=use_fix,
            baseline_results=baseline_results,
        )

    def _resolve_conflict(
        self,
        worktree_path: Path,
        proc_id: str,
        filter_keys: list[str] | None = None,
    ) -> bool:
        logger.info(f"Resolving rebase conflict in {worktree_path}")

        unmerged_files = self.git.git_get_unmerged_files()
        if not unmerged_files:
            logger.info("No unmerged files found, assuming conflict already resolved.")
            return True

        logger.info(f"Unmerged files to resolve: {unmerged_files}")

        prompt, tool_specs = self._get_prompt_and_tools_specs(
            filter_keys=filter_keys,
            is_conflict_resolution=True,
        )

        mcp_config = self._build_mcp_config()

        st = time()
        response_str = "No response"
        try:
            response_str = self._query_agent(
                prompt=prompt,
                tool_specs=tool_specs,
                mcp_config=mcp_config,
                workspace=worktree_path,
                timeout_sec=self.llm_timeout,
                temperature=0,
            ).to_string()

        except RuntimeError as e:
            # do not log the traceback for the runtime error
            logger.error(
                f"RuntimeError during conflict resolution for {self.project_id}: {e}"
            )

        except Exception as e:
            logger.error(
                f"Exception found during conflict resolution for {self.project_id}",
                exc_info=e,
            )

        finally:
            took_time = time() - st
            logger.info(f"Conflict resolution took time: {took_time:.2f}s")

            llm_out = self.llm_file_log_dir / f"rebase-{proc_id}.txt"
            with llm_out.open("wt") as fp:
                fp.write(f"{response_str}\n\n")
                fp.write(f"Took time: {took_time:.2f}s\n")
                logger.info(f"LLM response stored in {llm_out}")

        # Verify conflict markers are gone
        conflict_markers = ["<" * 7, "=" * 7, ">" * 7]
        still_conflicted = []
        for file_path_str in unmerged_files:
            file_path = worktree_path / file_path_str
            if not file_path.exists():
                continue
            content = file_path.read_text(encoding="utf-8")
            if any(marker in content for marker in conflict_markers):
                still_conflicted.append(file_path_str)

        if still_conflicted:
            logger.error(f"Conflict markers still present in: {still_conflicted}")
            self.tracker.increment_metric("conflict_failed")
            return False

        try:
            self.git.git_add(unmerged_files)
            self.git.git_rebase_continue(worktree_path)
            logger.info("Conflict resolved and rebase continued successfully.")
            self.tracker.increment_metric("conflict_resolved")
            return True
        except Exception as e:
            logger.error(f"Failed to stage or continue rebase in {worktree_path}: {e}")
            self.tracker.increment_metric("conflict_failed")
            return False

    def _process_item(
        self,
        task: Task,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        filter_keys = task.filter_keys
        proc_id = build_proc_id(filter_keys, task.generation)

        target_items = set(task.items)

        prompt, tool_specs = self._get_prompt_and_tools_specs(
            filter_keys=filter_keys,
        )

        mcp_config = self._build_mcp_config()

        logger.info(
            f"Starting processing using filter keys: {filter_keys}\n"
            f"Lints to process ({len(target_items)}):\n"
            f"{CargoResult.from_merged(list(target_items)).format_readable('file_count')}\n"
        )

        st = time()
        response_str = "No response"
        success = False
        try:
            response_str = self._query_agent(
                prompt=prompt,
                tool_specs=tool_specs,
                mcp_config=mcp_config,
                timeout_sec=self.llm_timeout,
                temperature=0,
            ).to_string()

        except RuntimeError as e:
            # do not log the traceback for the runtime error
            logger.error(f"RuntimeError found processing {self.project_id}: {e}")

        except Exception as e:
            logger.error(f"Exception found processing {self.project_id}", exc_info=e)

        finally:
            took_time = time() - st
            logger.info(f"Processing took time: {took_time:.2f}s")

            llm_out = self.llm_file_log_dir / f"process-{proc_id}.txt"
            with llm_out.open("wt") as fp:
                fp.write(f"{response_str}\n\n")
                fp.write(f"Took time: {took_time:.2f}s\n")
                logger.info(f"LLM response stored in {llm_out}")

            status_json = self.status_logs_dir / f"status-{proc_id}.json"
            success = self._post_check(
                status_json=status_json,
                filter_keys=filter_keys,
                use_fix=False,
                baseline_results=baseline_results,
            )

        return success

    def _process_item_in_worktree(
        self,
        task: Task,
        baseline_results: dict[str, ToolResult],
    ) -> TaskOutcome:
        proc_id = build_proc_id(task.filter_keys, task.generation)
        filter_keys = task.filter_keys
        status_json = self.status_logs_dir / f"status-rebase-{proc_id}.json"

        def post_rebase_check():
            return self._post_check(
                status_json=status_json,
                filter_keys=filter_keys,
                use_fix=False,
                baseline_results=baseline_results,
            )

        def resolve_conflict(worktree_path: Path) -> bool:
            return self._resolve_conflict(worktree_path, proc_id, filter_keys)

        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_item(task, baseline_results),
            conflict_resolution_fn=resolve_conflict,
            post_rebase_check_fn=post_rebase_check,
        )

    def _process_machine_applicable_items(
        self,
        task: Task,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        mappl_calls = int(self.tracker.get_metrics_dict().get("mappl_attempts", 1))
        logger.info(f"Processing machine_applicable items: attempt #{mappl_calls} ")

        filter_keys = task.filter_keys

        status_json = self.status_logs_dir / f"status-mappl-{mappl_calls}.json"
        return self._post_check(
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=True,
            baseline_results=baseline_results,
        )

    def _process_machine_applicable_items_in_worktree(
        self,
        task: Task,
        baseline_results: dict[str, ToolResult],
    ) -> TaskOutcome:
        proc_id = build_proc_id(task.filter_keys, task.generation)
        filter_keys = task.filter_keys

        def post_rebase_check():
            # For machine applicable items, we use a unique name for the
            # rebase status log. We don't have easy access to mappl_calls
            # here, so we use proc_id.
            status_json = self.status_logs_dir / f"status-rebase-mappl-{proc_id}.json"
            return self._post_check(
                status_json=status_json,
                filter_keys=filter_keys,
                use_fix=True,
                baseline_results=baseline_results,
            )

        def resolve_conflict(worktree_path: Path) -> bool:
            return self._resolve_conflict(worktree_path, proc_id, filter_keys)

        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_machine_applicable_items(task, baseline_results),
            conflict_resolution_fn=resolve_conflict,
            post_rebase_check_fn=post_rebase_check,
        )

    def _dispatch_task(
        self,
        task: Task,
        baseline_results: dict[str, ToolResult],
    ) -> TaskOutcome:
        if task.mode == "mappl":
            return self._process_machine_applicable_items_in_worktree(
                task,
                baseline_results,
            )
        return self._process_item_in_worktree(task, baseline_results)

    def _mark_solved_from_results(
        self,
        task: Task,
        refreshed_results: dict[str, ToolResult],
    ):
        new_result_data: set[CargoResultItemLint] = set()
        for p in self.stage_participants.values():
            if p.result_type == "cargo":
                result = refreshed_results.get(p.name)
                if isinstance(result, CargoResult):
                    new_result_data.update(result.res_data_lint)

        self.tracker.mark_solved(new_result_data, solve_mode=task.mode)

    def _process_single_task(self, worker_id: int, task: Task):
        current_gen = self.tracker.get_generation()
        if task.generation < current_gen:
            self.tracker.increment_metric("stale_dropped")
            logger.info(f"Skipping stale task: {task!r}")
            return

        collision_status = self.tracker.try_acquire_in_flight(
            task.group_signature,
            task.generation,
        )
        if collision_status != "acquired":
            self.tracker.increment_metric("inflight_collision")
            if collision_status == "collision_new_gen":
                logger.info(f"Deferring items for inflight_collision task: {task!r}")
                self.tracker.buffer_deferred_items(task.group_signature, task.items)
            else:
                logger.info(f"Skipping redundant inflight_collision task: {task!r}")

            return

        try:
            # Initial filter to avoid starting work on already solved/exhausted lints
            eligible_items = self.tracker.filter_eligible_items(task.items)
            if not eligible_items:
                return

            task = task.model_copy(update={"items": eligible_items})
            baseline = self.tracker.get_current_results_snapshot()

            start_task = monotonic()
            outcome = self._dispatch_task(task, baseline)
            duration_task = monotonic() - start_task

            self.tracker.add_metric_value("total_task_duration_sec", duration_task)
            self.tracker.increment_metric("dispatched")
            if task.mode == "mappl":
                self.tracker.increment_metric("mappl_attempts")
            elif task.mode == "agent":
                self.tracker.increment_attempts(task)

            if outcome.success:
                # Refresh the global state from the main branch
                refresh_success = False
                refreshed_results: dict[str, ToolResult] | None = None
                start_merge = monotonic()
                with self.merge_lock:
                    duration_merge_wait = monotonic() - start_merge
                    self.tracker.add_metric_value(
                        "total_merge_wait_sec", duration_merge_wait
                    )
                    try:
                        refreshed_results = self._refresh_main_state()
                        refresh_success = True
                    except Exception as e:
                        logger.error(
                            f"Refresh main state failed in worker {worker_id}",
                            exc_info=e,
                        )

                    if refresh_success and refreshed_results is not None:
                        self.tracker.set_current_results(refreshed_results)
                        previous_generation = self.tracker.get_generation()
                        new_generation = self.tracker.increment_generation()
                        logger.info(
                            f"Generation advanced after successful integration: "
                            f"{previous_generation} -> {new_generation}"
                        )

                        self._enqueue_generation_tasks()
                        self._mark_solved_from_results(task, refreshed_results)
                        self.tracker.increment_metric("success")
                        return

            # Failure Path
            if outcome.reason in ("task_failed", "task_exception"):
                if task.mode == "mappl":
                    # Instant fallback: transform failing mappl task into agent tasks
                    logger.warning(
                        f"Mappl task failed, transforming into agent tasks: {task!r}"
                    )
                    self.tracker.increment_metric("mappl_transformations")
                    agent_tasks = transform_mappl_to_agent_tasks(
                        task, self.filter_key_opts
                    )
                    for agent_task in agent_tasks:
                        self.queue_manager.put(agent_task)
                    return

                self.tracker.increment_metric("semantic_failure")
            else:
                self.tracker.increment_metric("integration_failure")

            # Only requeue if the generation hasn't changed.
            current_gen_after = self.tracker.get_generation()
            if task.generation == current_gen_after:
                self.queue_manager.put(task)
            else:
                logger.info(
                    f"Not re-queuing failed task {task!r}: "
                    "generation advanced during processing "
                    f"({task.generation} -> {current_gen_after})"
                )

        finally:
            deferred_items = self.tracker.release_in_flight(task.group_signature)
            if deferred_items:
                # Re-enqueue any items that collided while we were working.
                # Use the current global generation.
                current_gen = self.tracker.get_generation()
                eligible = self.tracker.filter_eligible_items(deferred_items)
                if eligible:
                    new_task = Task(
                        mode=task.mode,
                        items=eligible,
                        filter_keys=task.filter_keys,
                        group_signature=task.group_signature,
                        generation=current_gen,
                    )
                    logger.info(f"Re-queuing deferred items: {new_task!r}")
                    self.queue_manager.put(new_task)

    def _worker_loop(self, worker_id: int):
        while True:
            try:
                task = self.queue_manager.get()
                if task is None:
                    break

                self._process_single_task(worker_id, task)

            except Exception as e:
                logger.error("Exception found during processing", exc_info=e)

    def run(self) -> RunResult:
        try:
            proceed = self._setup()
            if not proceed:
                self._log_worker_metrics()
                return self._build_result(early_exit=self.setup_error is None)

            logger.info(f"Starting {self.project_id}")

            workers = [
                multiprocessing.Process(target=self._worker_loop, args=(i,))
                for i in range(self.workers)
            ]
            for worker in workers:
                worker.start()

            for worker in workers:
                worker.join()

            self._log_processed_items()
            self._log_worker_metrics()
            return self._build_result()

        finally:
            self.manager.shutdown()


def get_parser() -> ArgumentParser:
    default = RunConfig.default

    parser = ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--project_dir",
        type=Path,
        required=True,
        help="the top-level project directory",
    )

    parser.add_argument(
        "--res_dir",
        type=Path,
        required=True,
        help="the results directory; e.g. <project_dir>/llm",
    )

    parser.add_argument(
        "--agent_type",
        required=True,
        choices=("openai",),
        help="the type of the agent",
    )

    parser.add_argument(
        "--model_id",
        type=str,
        required=True,
        help="the identifier of the model",
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=default("workers"),
        help="number of worker threads to use",
    )

    parser.add_argument(
        "--base_url",
        type=str,
        default=default("base_url"),
        help="[openai|required] the base url of the OpenAI endpoint",
    )

    parser.add_argument(
        "--api_key",
        type=str,
        default=default("api_key"),
        help="[openai] the api key of the OpenAI endpoint "
        "obtained from the environment by default",
    )

    available_tool_names = list(BaseAgent.available_tool_names)
    parser.add_argument(
        "--custom_tools",
        nargs="*",
        default=default("custom_tools"),
        choices=available_tool_names,
        help="specify which custom tools to use",
    )

    parser.add_argument(
        "--mcp_tools",
        nargs="*",
        default=default("mcp_tools"),
        choices=list(BaseAgent.mcp_server_configs.keys()),
        help="specify which mcp tools to use, ",
    )

    parser.add_argument(
        "--tool_timeout",
        type=float,
        default=default("tool_timeout"),
        help="specify the timeout (sec) of compile, clippy, tests tools",
    )

    parser.add_argument(
        "--llm_timeout",
        type=float,
        default=default("llm_timeout"),
        help="specify the timeout (sec) of an agent query",
    )

    parser.add_argument(
        "--filter_key_opts",
        type=str,
        nargs="*",
        choices=get_args(FILTER_KEY_OPT),
        default=default("filter_key_opts"),
        help="select and combine filter key options",
    )

    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=Path,
        default=default("clippy_lint_to_group_json"),
        help="the json file with lint to group mappings",
    )

    parser.add_argument(
        "--cargo_debug",
        action="store_true",
        help="use --debug flag for compilation instead of --release",
    )

    parser.add_argument(
        "--disable_participants",
        nargs="*",
        default=default("disable_participants"),
        choices=PARTICIPANTS,
        help="participants to disable",
    )

    parser.add_argument(
        "--max_attempts",
        type=int,
        default=default("max_attempts"),
        help="maximum times to attempt a failed item",
    )

    parser.add_argument(
        "--test_package",
        type=Path,
        default=default("test_package"),
        help="the proctor test package; enables the testinfra tests participant",
    )

    parser.add_argument(
        "--testinfra_root",
        type=Path,
        default=default("testinfra_root"),
        help="the test_infrastructure checkout; $PROCTOR_TESTINFRA_ROOT by default",
    )

    parser.add_argument(
        "--workdir",
        type=Path,
        default=default("workdir"),
        help="scratch space for the git worktrees; next to the project by default",
    )

    return parser


def get_agent(config: RunConfig) -> BaseAgent:
    if config.agent_type == "openai":
        api_key = config.api_key or environ.get(config.api_key_env)
        if not api_key:
            raise ValueError(
                f"an api key is required for the openai type: "
                f"set api_key or ${config.api_key_env}"
            )

        if not config.base_url:
            raise ValueError("base_url is required for the openai type")

        return OpenAIAgent(
            model_id=config.model_id,
            base_url=config.base_url,
            api_key=api_key,
        )

    raise ValueError(f"Invalid agent type: {config.agent_type}")


def run(config: RunConfig) -> RunResult:
    setLevelOH("WARNING")
    agent = get_agent(config)

    res_dir = Path(config.res_dir).absolute()
    res_dir.mkdir(parents=True, exist_ok=True)

    clippy_lint_map = ClippyLintMap(lint_to_group_file=config.clippy_lint_to_group_json)

    st = time()

    result = Translate(
        project_dir=config.project_dir,
        res_dir=res_dir,
        agent=agent,
        custom_tools=config.custom_tools,
        mcp_tools=config.mcp_tools,
        tool_timeout=config.tool_timeout,
        llm_timeout=config.llm_timeout,
        filter_key_opts=config.filter_key_opts,
        lint_to_group_dct=clippy_lint_map.load_lint_to_group(),
        release=not config.cargo_debug,
        disable_participants=config.disable_participants,
        max_attempts=config.max_attempts,
        workers=config.workers or cpu_count() or 1,
        test_package=config.test_package,
        testinfra_root=config.testinfra_root,
        worktree_dir=config.workdir,
    ).run()

    logger.info(f"Total time: {time() - st:.2f}s")
    return result


def main(args: Namespace | None = None):
    if not args:
        args = get_parser().parse_args()

    try:
        config = RunConfig.from_namespace(args)
        run(config)

    except ValueError as e:
        logger.critical(str(e))
        exit(1)


if __name__ == "__main__":
    main()
