import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import inf
from os import chdir, cpu_count, environ
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread
from time import time
from typing import Any, cast, get_args

from prwlock import RWLock

from agent.base_agent import BaseAgent
from agent.clippy_lint_map import ClippyLintMap
from agent.editor import EDITOR_TOOLS
from agent.git_ops import GIT_TOOLS, Git
from agent.glob import GlobTool
from agent.grep import GrepTool
from agent.openai_agent import OpenAIAgent
from agent.participants import (
    StageParticipant,
    init_stage_participants,
)
from agent.prompts import create_instructions_prompt
from agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    ToolResult,
)
from agent.task import (
    TASK_MODE,
    TranslateTask,
    build_group_signature,
    build_tasks_from_lints,
    group_lints_by_filter_keys,
)
from agent.utils import getLogger
from agent.worktree import WorktreeTaskRunner

logger = getLogger(__name__)


@dataclass
class PerTaskMetrics:
    dispatched: int = 0
    success: int = 0
    retryable_failure: int = 0
    stale_dropped: int = 0
    inflight_collision: int = 0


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
        self.mappl_calls = 0

        self.llm_file_log_dir = res_dir / "llm_response_logs"
        self.status_logs_dir = res_dir / "status_logs"

        self.git: Git
        self.main_git: Git
        self.merge_lock = Lock()

        self.stage_participants: dict[str, StageParticipant] = init_stage_participants(
            release=release,
            lint_to_group_dct=lint_to_group_dct,
            tool_timeout=tool_timeout,
            disable_participants=disable_participants,
        )

        self.current_results: dict[str, ToolResult] = {}
        self.current_results_lock = RWLock()
        self.generation = 0
        self.generation_lock = Lock()

        self.processed_items: dict[CargoResultItemLint, dict] = {}
        self.processed_lock = Lock()
        self.metrics_lock = Lock()
        self.idle_lock = Lock()
        self.in_flight_lock = Lock()
        self.in_flight_groups: set[str] = set()
        self.agent_queue: Queue[TranslateTask] = Queue()
        self.mappl_queue: Queue[TranslateTask] = Queue()
        self.idle_workers = 0
        self.auto_attempted_generations: set[int] = set()
        self.workers = workers
        self.worktree_runner: WorktreeTaskRunner | None = None

    @contextmanager
    def _worktree_scope(self, worktree_path: Path):
        previous_cwd = Path.cwd()
        previous_project_dir = self.project_dir
        previous_project_id = self.project_id
        previous_git = self.git
        try:
            chdir(worktree_path)
            self.project_dir = worktree_path.resolve()
            self.project_id = self.project_dir.as_posix()
            self.git = Git(self.project_dir)
            yield
        finally:
            chdir(previous_cwd)
            self.project_dir = previous_project_dir
            self.project_id = previous_project_id
            self.git = previous_git

    def _results_read_lock(self):
        lock = cast(Any, self.current_results_lock)
        reader = getattr(lock, "reader_lock", None) or lock.read_lock
        return reader()

    def _results_write_lock(self):
        lock = cast(Any, self.current_results_lock)
        writer = getattr(lock, "writer_lock", None) or lock.write_lock
        return writer()

    def _setup(self) -> bool:
        cargo_toml = self.project_dir / "Cargo.toml"
        if not cargo_toml.exists():
            logger.critical(f"{cargo_toml} does not exist")
            return False

        self.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        self.status_logs_dir.mkdir(parents=True, exist_ok=True)

        chdir(self.project_dir)

        for name, participant in self.stage_participants.items():
            result, err = participant.setup()
            if err:
                logger.warning(f"Error during initial {name}: {err}")

            with self._results_write_lock():
                self.current_results[name] = result

            lint_count = (
                len(result.res_data_lint) if isinstance(result, CargoResult) else 0
            )
            logger.info(
                f"Initial {name} result ({lint_count}):\n"
                f"{result.format_readable('file_count')}"
            )
            participant.post_process(result)

        enabled_non_schedulable = [
            p.name for p in self.stage_participants.values() if not p.schedulable
        ]

        for p in self.stage_participants.values():
            if p.schedulable:
                with self._results_read_lock():
                    result = self.current_results.get(p.name)
                if result and p.should_exit_early(result):
                    logger.info(f"Initial {p.name} resolved everything")
                    return False

        if enabled_non_schedulable:
            logger.info(f"Participants requiring completion: {enabled_non_schedulable}")

        self._enqueue_generation_tasks()

        self.git = Git(self.project_dir)
        self.main_git = self.git
        self._ensure_worktree_runner()

        return True

    def _refresh_state_from_main(self) -> dict[str, ToolResult]:
        previous_cwd = Path.cwd()
        try:
            chdir(self.project_dir)

            refreshed_results: dict[str, ToolResult] = {}
            for name, participant in self.stage_participants.items():
                result, err = participant.refresh(fix=False)
                if err:
                    logger.warning(f"Error refreshing {name} state: {err}")
                refreshed_results[name] = result

            return refreshed_results
        finally:
            chdir(previous_cwd)

    def _ensure_worktree_runner(self) -> WorktreeTaskRunner:
        if self.worktree_runner is None:
            self.worktree_runner = WorktreeTaskRunner(
                main_git=self.main_git,
                merge_lock=self.merge_lock,
            )
        return self.worktree_runner

    def _run_task_in_worktree(self, proc_id: str, task_fn) -> bool:
        outcome = self._ensure_worktree_runner().run_task(
            proc_id=proc_id,
            task_fn=task_fn,
            worktree_scope_factory=self._worktree_scope,
        )
        return outcome.success

    def _missing_required_sources(self) -> list[str]:
        with self._results_read_lock():
            return [
                name
                for name, p in self.stage_participants.items()
                if p.schedulable and name not in self.current_results
            ]

    def _enqueue_tasks_from_lints(
        self,
        source: str,
        items: set[CargoResultItemLint],
        mode: TASK_MODE,
        generation: int,
    ):
        tasks = build_tasks_from_lints(
            source=source,
            items=items,
            mode=mode,
            generation=generation,
            filter_key_opts=self.filter_key_opts,
        )
        queue = self.mappl_queue if mode == "mappl" else self.agent_queue
        for task in tasks:
            queue.put(task)

    def _enqueue_generation_tasks(self):
        missing_sources = self._missing_required_sources()
        if missing_sources:
            logger.warning(
                "Cannot enqueue generation tasks without required sources: "
                f"{missing_sources}"
            )
            return

        schedulable_participants = [
            (name, p) for name, p in self.stage_participants.items() if p.schedulable
        ]

        with self._results_read_lock():
            deduped_lints: set[CargoResultItemLint] = set()
            mappl_enabled_sources: list[str] = []
            for name, participant in schedulable_participants:
                if "mappl" in participant.enqueue_modes:
                    mappl_enabled_sources.append(name)
                result = self.current_results.get(name)
                if isinstance(result, CargoResult):
                    deduped_lints.update(result.res_data_lint)

        if self.generation not in self.auto_attempted_generations:
            if mappl_enabled_sources:
                self._enqueue_tasks_from_lints(
                    source=mappl_enabled_sources[0],
                    items=deduped_lints,
                    mode="mappl",
                    generation=self.generation,
                )
            self.auto_attempted_generations.add(self.generation)

        if schedulable_participants:
            self._enqueue_tasks_from_lints(
                source=schedulable_participants[0][0],
                items=deduped_lints,
                mode="agent",
                generation=self.generation,
            )

    def _log_worker_metrics(self, metrics: "PerTaskMetrics"):
        logger.info(f"PerTaskMetrics:\n{json.dumps(asdict(metrics), indent=2)}")

    def _log_processed_items(self):
        solved = []
        unsolved = []

        for item, info_dct in self.processed_items.items():
            if info_dct.get("solved", False):
                solved.append(item)
            else:
                unsolved.append(item)

        solved_str = CargoResult.from_merged(solved).format_readable("count")
        unsolved_str = CargoResult.from_merged(unsolved).format_readable("count")

        logger.info(f"Solved items ({len(solved)}):\n{solved_str}")
        logger.info(f"Unsolved items ({len(unsolved)}):\n{unsolved_str}")

    def _commit_changes(self, target: str):
        msg = self.git.git_status()
        if msg != "":
            logger.info("Committing changes...")
            logger.info(f"Status:\n{msg}")
            self.git.git_add(["."])
            files = ", ".join(
                [fstr.strip().split(" ")[-1] for fstr in msg.splitlines()]
            )
            commit_msg = f"orch: add changes for {target}\nfiles modified: {files}"
            msg = self.git.git_commit(commit_msg)
            logger.info(f"{commit_msg}\n{msg}")

    def _revert_changes(self):
        logger.warning("Reverting changes...")
        msg = self.git.git_status()
        logger.info(f"Status before:\n{msg}")

        msg = self.git.git_restore_staged(["."])
        logger.info(f"Restoring staged changes:\n{msg}")

        msg = self.git.git_restore_unstaged(["."])
        logger.info(f"Restoring unstaged changes:\n{msg}")

        msg = self.git.git_status()
        logger.info(f"Status after:\n{msg}")

    def _status_check(
        self,
        status_json: Path,
        filter_keys: list[str],
        use_fix: bool,
        baseline_results: dict[str, ToolResult],
    ) -> dict:
        # Baseline results are captured at task pull time for a consistent snapshot.
        def check(
            kind: str,
            filter_keys: list[str],
            initial_result: ToolResult | None,
            res_common: ToolResult,
            err: str,
        ) -> bool:
            if err:
                logger.critical(f"Error during final {kind}: {err}")
                return False

            res_common = res_common.filter(filter_keys)
            logger.info(f"{kind}:\n{res_common.format_readable('file_count')}")

            if initial_result:
                initial_result = initial_result.filter(filter_keys)

            is_success = res_common.is_successful(initial_result)
            status_str = "Successful" if is_success else "Unsuccessful"

            logger.info(f"{status_str} final {kind}")
            return is_success

        status_dct = {
            "model_id": self.agent.model_id,
            "success": False,
        }

        for name, participant in self.stage_participants.items():
            result, err = participant.check(use_fix=use_fix)

            status_dct[participant.result_key] = check(
                kind=name,
                filter_keys=filter_keys,
                initial_result=baseline_results.get(name),
                res_common=result,
                err=err,
            )

        enabled_keys = [p.result_key for p in self.stage_participants.values()]
        success = all(status_dct.get(key, False) for key in enabled_keys)
        status_dct["success"] = success

        if not success:
            self._revert_changes()
        else:
            self._commit_changes("::".join(filter_keys))

        with status_json.open("wt") as fp:
            fp.write(json.dumps(status_dct) + "\n")
            logger.info(f"Status stored in {status_json}")

        logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
        return status_dct

    def _post_check_and_update(
        self,
        target_items: set[CargoResultItemLint],
        status_json: Path,
        filter_keys: list[str],
        use_fix: bool,
        baseline_results: dict[str, ToolResult],
    ):
        status_dct = self._status_check(
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=use_fix,
            baseline_results=baseline_results,
        )
        success = status_dct["success"]

        if success:
            for name in self.stage_participants:
                if name in self.current_results:
                    result = self.current_results[name]
                    participant = self.stage_participants[name]
                    participant.post_process(result)

        return success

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
        filename: str,
        filter_keys: list[str],
    ) -> tuple[str, list[tuple[str, dict]]]:

        available_tool_specs: dict[str, dict] = {}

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

        prompt = create_instructions_prompt(custom_tool_names)

        return prompt, tool_specs

    def _build_proc_id(self, filter_keys: list[str], generation: int) -> str:
        signature = build_group_signature(filter_keys)
        return f"{signature}-g{generation}"

    def _process_item(
        self,
        task: TranslateTask,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        filter_keys = task.filter_keys
        proc_id = self._build_proc_id(filter_keys, task.generation)

        target_items = set(task.items)

        first_item = next(iter(target_items))
        prompt, tool_specs = self._get_prompt_and_tools_specs(
            first_item.filename,
            filter_keys,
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
            response_str = self.agent.query(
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
            logger.info(f"Took time: {took_time:.2f}s")

            llm_out = self.llm_file_log_dir / f"llm_response-{proc_id}.txt"
            with llm_out.open("wt") as fp:
                fp.write(f"{response_str}\n\n")
                fp.write(f"Took time: {took_time:.2f}s\n")
                logger.info(f"LLM response stored in {llm_out}")

            status_json = self.status_logs_dir / f"status-{proc_id}.json"
            success = self._post_check_and_update(
                target_items=target_items,
                status_json=status_json,
                filter_keys=filter_keys,
                use_fix=False,
                baseline_results=baseline_results,
            )

        return success

    def _process_item_in_worktree(
        self,
        task: TranslateTask,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        proc_id = self._build_proc_id(task.filter_keys, task.generation)
        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_item(task, baseline_results),
        )

    def _process_machine_applicable_items(
        self,
        task: TranslateTask,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        self.mappl_calls += 1
        logger.info(f"#{self.mappl_calls} Processing machine_applicable items")

        filter_keys = task.filter_keys
        target_items = set(task.items)

        status_json = self.status_logs_dir / f"status-mappl-{self.mappl_calls}.json"
        return self._post_check_and_update(
            target_items=target_items,
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=True,
            baseline_results=baseline_results,
        )

    def _process_machine_applicable_items_in_worktree(
        self,
        task: TranslateTask,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        proc_id = self._build_proc_id(task.filter_keys, task.generation)
        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_machine_applicable_items(task, baseline_results),
        )

    def _dispatch_task(
        self,
        task: TranslateTask,
        baseline_results: dict[str, ToolResult],
    ) -> bool:
        if task.source not in self.stage_participants:
            logger.warning(
                f"Task source is not configured in participants: {task.source}"
            )
            return False

        if task.mode == "mappl":
            return self._process_machine_applicable_items_in_worktree(
                task,
                baseline_results,
            )
        return self._process_item_in_worktree(task, baseline_results)

    def _is_task_eligible(self, task: TranslateTask) -> bool:
        if not task.items:
            logger.info("Empty task items")
            return False

        with self.processed_lock:
            for item in task.items:
                info_dct = self.processed_items.get(item, {})
                if info_dct.get("attempts", inf) >= self.max_attempts:
                    logger.warning(
                        f"Item exceeded {self.max_attempts} max_attempts: {item}"
                    )
                    return False
        return True

    def _increment_attempts(self, task: TranslateTask):
        with self.processed_lock:
            for item in task.items:
                info = self.processed_items.setdefault(
                    item,
                    {"attempts": 0, "solved": False},
                )
                info["attempts"] += 1

    def _mark_solved_from_results(
        self,
        task: TranslateTask,
        refreshed_results: dict[str, ToolResult],
    ):
        new_result_data: set[CargoResultItemLint] = set()
        for p in self.stage_participants.values():
            if p.result_type == "cargo":
                result = refreshed_results.get(p.name)
                if isinstance(result, CargoResult):
                    new_result_data.update(result.res_data_lint)

        with self.processed_lock:
            for item in task.items:
                info = self.processed_items.setdefault(
                    item,
                    {"attempts": 0, "solved": False},
                )
                info["solved"] = item not in new_result_data

    def run(self):
        proceed = self._setup()
        if not proceed:
            self._log_worker_metrics(PerTaskMetrics())
            return

        logger.info(f"Starting {self.project_id}")
        metrics = PerTaskMetrics()

        def worker_loop(worker_id: int):
            nonlocal metrics
            while True:
                try:
                    if not self.agent_queue.empty():
                        task = self.agent_queue.get_nowait()
                    elif not self.mappl_queue.empty():
                        task = self.mappl_queue.get_nowait()
                    else:
                        raise Empty
                except Empty:
                    with self.idle_lock:
                        self.idle_workers += 1
                        if self.idle_workers >= self.workers:
                            if (
                                not self.mappl_queue.empty()
                                and self.agent_queue.empty()
                            ):
                                try:
                                    mappl_task = self.mappl_queue.get_nowait()
                                except Empty:
                                    self.idle_workers -= 1
                                    continue
                                regrouped = group_lints_by_filter_keys(
                                    mappl_task.items,
                                    "agent",
                                    self.filter_key_opts,
                                )
                                for group_items in regrouped.values():
                                    sample = next(iter(group_items))
                                    filter_keys = CargoResult.filter_keys_from_opts(
                                        sample,
                                        self.filter_key_opts,
                                    )
                                    agent_task = TranslateTask(
                                        source=mappl_task.source,
                                        mode="agent",
                                        items=set(group_items),
                                        filter_keys=filter_keys,
                                        group_signature=build_group_signature(
                                            filter_keys
                                        ),
                                        generation=mappl_task.generation,
                                    )
                                    self.agent_queue.put(agent_task)
                                self.idle_workers -= 1
                                continue
                            self.idle_workers -= 1
                            break
                        self.idle_workers -= 1
                    continue

                with self.generation_lock:
                    current_gen = self.generation
                if task.generation < current_gen:
                    if task.mode == "agent":
                        self.agent_queue.put(task)
                    else:
                        self.mappl_queue.put(task)
                    with self.metrics_lock:
                        metrics.stale_dropped += 1
                    continue

                with self.in_flight_lock:
                    if task.group_signature in self.in_flight_groups:
                        if task.mode == "agent":
                            self.agent_queue.put(task)
                        else:
                            self.mappl_queue.put(task)
                        with self.metrics_lock:
                            metrics.inflight_collision += 1
                        continue
                    self.in_flight_groups.add(task.group_signature)

                try:
                    if not self._is_task_eligible(task):
                        with self.in_flight_lock:
                            self.in_flight_groups.discard(task.group_signature)
                        continue

                    with self._results_read_lock():
                        baseline = dict(self.current_results)

                    with self.metrics_lock:
                        metrics.dispatched += 1

                    success = self._dispatch_task(task, baseline)
                    if not success:
                        self._increment_attempts(task)
                        with self.metrics_lock:
                            metrics.retryable_failure += 1

                        should_requeue = False
                        with self.processed_lock:
                            for item in task.items:
                                if (
                                    self.processed_items.get(item, {}).get(
                                        "attempts",
                                        0,
                                    )
                                    < self.max_attempts
                                ):
                                    should_requeue = True
                                    break

                        if should_requeue:
                            if task.mode == "agent":
                                self.agent_queue.put(task)
                            else:
                                self.mappl_queue.put(task)
                        continue

                    merge_success = False
                    refreshed_results: dict[str, ToolResult] | None = None
                    with self.merge_lock:
                        try:
                            refreshed_results = self._refresh_state_from_main()
                            merge_success = True
                        except Exception as e:
                            logger.error(
                                f"Merge refresh failed in worker {worker_id}",
                                exc_info=e,
                            )

                    if not merge_success or refreshed_results is None:
                        self._increment_attempts(task)
                        with self.metrics_lock:
                            metrics.retryable_failure += 1
                        if task.mode == "agent":
                            self.agent_queue.put(task)
                        else:
                            self.mappl_queue.put(task)
                        continue

                    with self._results_write_lock():
                        self.current_results = refreshed_results

                    with self.generation_lock:
                        previous_generation = self.generation
                        self.generation += 1
                        logger.info(
                            "Generation advanced after successful integration: "
                            f"{previous_generation} -> {self.generation}"
                        )

                    self._enqueue_generation_tasks()
                    self._mark_solved_from_results(task, refreshed_results)

                    with self.metrics_lock:
                        metrics.success += 1

                    with self.idle_lock:
                        self.idle_workers = 0
                finally:
                    with self.in_flight_lock:
                        self.in_flight_groups.discard(task.group_signature)

        workers = [Thread(target=worker_loop, args=(i,)) for i in range(self.workers)]
        for worker in workers:
            worker.start()

        for worker in workers:
            worker.join()

        self._log_processed_items()
        self._log_worker_metrics(metrics)


def get_parser() -> ArgumentParser:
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
        default=None,
        help="number of worker threads to use",
    )

    parser.add_argument(
        "--base_url",
        type=str,
        default=None,
        help="[openai|required] the base url of the OpenAI endpoint",
    )

    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="[openai] the api key of the OpenAI endpoint "
        "obtained from the environment by default",
    )

    available_tool_names = list(BaseAgent.available_tool_names)
    parser.add_argument(
        "--custom_tools",
        nargs="*",
        default=available_tool_names,
        choices=available_tool_names,
        help="specify which custom tools to use",
    )

    parser.add_argument(
        "--mcp_tools",
        nargs="*",
        default=[],
        choices=list(BaseAgent.mcp_server_configs.keys()),
        help="specify which mcp tools to use, ",
    )

    parser.add_argument(
        "--tool_timeout",
        type=float,
        default=100.0,
        help="specify the timeout (sec) of compile, clippy, tests tools",
    )

    parser.add_argument(
        "--llm_timeout",
        type=float,
        default=300.0,
        help="specify the timeout (sec) of an agent query",
    )

    parser.add_argument(
        "--filter_key_opts",
        type=str,
        nargs="*",
        choices=get_args(FILTER_KEY_OPT),
        default=["tool", "group", "lint", "filename"],
        help="select and combine filter key options",
    )

    parser.add_argument(
        "--clippy_lint_to_group_json",
        type=Path,
        default=ClippyLintMap.LINT_TO_GROUP_FILE,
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
        default=[],
        help="participants to disable (e.g., tests)",
    )

    parser.add_argument(
        "--max_attempts",
        type=int,
        default=5,
        help="maximum times to attempt a failed item",
    )

    return parser


def get_agent_from_args(args):
    agent_type = args.agent_type

    if agent_type == "openai":
        if not args.api_key:
            args.api_key = environ.get("OPENAI_API_KEY", None)
            if not args.api_key:
                logger.critical("--api_key is required for the openai type")
                exit(1)

        if not args.base_url:
            logger.critical("--base_url is required for the openai type")
            exit(1)

        agent = OpenAIAgent(
            model_id=args.model_id,
            base_url=args.base_url,
            api_key=args.api_key,
        )

    else:
        raise ValueError(f"Invalid agent type: {agent_type}")

    return agent


def main(args: Namespace | None = None):
    if not args:
        parser = get_parser()
        args = parser.parse_args()

    agent = get_agent_from_args(args)

    project_dir = args.project_dir

    res_dir = Path(args.res_dir).absolute()
    res_dir.mkdir(parents=True, exist_ok=True)

    custom_tools = args.custom_tools
    mcp_tools = args.mcp_tools
    tool_timeout = args.tool_timeout
    llm_timeout = args.llm_timeout

    clippy_lint_map = ClippyLintMap(lint_to_group_file=args.clippy_lint_to_group_json)
    lint_to_group_dct = clippy_lint_map.load_lint_to_group()
    release = not args.cargo_debug

    st = time()

    workers = args.workers or cpu_count() or 1

    Translate(
        project_dir=project_dir,
        res_dir=res_dir,
        agent=agent,
        custom_tools=custom_tools,
        mcp_tools=mcp_tools,
        tool_timeout=tool_timeout,
        llm_timeout=llm_timeout,
        filter_key_opts=args.filter_key_opts,
        lint_to_group_dct=lint_to_group_dct,
        release=release,
        disable_participants=args.disable_participants,
        max_attempts=args.max_attempts,
        workers=workers,
    ).run()

    logger.info(f"Total time: {time() - st:.2f}s")


if __name__ == "__main__":
    main()
