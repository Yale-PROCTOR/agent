import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from contextlib import contextmanager
from math import inf
from os import chdir, environ
from pathlib import Path
from threading import Lock
from time import time
from typing import cast, get_args

from agent.base_agent import BaseAgent
from agent.clippy import CLIPPY_TOOLS, Clippy
from agent.clippy_lint_map import ClippyLintMap
from agent.compile import COMPILE_TOOLS, Compile
from agent.editor import EDITOR_TOOLS
from agent.git_ops import GIT_TOOLS, Git
from agent.glob import GlobTool
from agent.grep import GrepTool
from agent.openai_agent import OpenAIAgent
from agent.participants import StageParticipant, init_stage_participants
from agent.prompts import create_instructions_prompt
from agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    TestsResult,
    ToolResult,
)
from agent.task_builder import build_tasks_from_result
from agent.task_identity import build_group_signature, build_proc_id
from agent.task_pool import SOURCE_NAME, TASK_MODE, TranslateTask
from agent.task_scheduler import TaskScheduler
from agent.tests import TESTS_TOOLS, Tests
from agent.utils import getLogger
from agent.worktree import (
    TaskOutcome,
    WorktreeTaskRunner,
)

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
        self.mappl_clippy_calls = 0

        self.llm_file_log_dir = res_dir / "llm_response_logs"
        self.status_logs_dir = res_dir / "status_logs"

        self.compile: Compile = Compile(release, tool_timeout)
        self.clippy: Clippy = Clippy(lint_to_group_dct, tool_timeout)
        self.tests: Tests = Tests(tool_timeout, disable="tests" in disable_participants)
        self.git: Git
        self.main_git: Git
        self.merge_lock = Lock()

        self.stage_participants: dict[str, StageParticipant] = init_stage_participants(
            self.compile,
            self.clippy,
            self.tests,
            disable_participants,
        )

        self.current_results: dict[str, ToolResult] = {}

        self.scheduler = TaskScheduler()
        self.generation = 0
        self.task_pool_metrics = self.scheduler.metrics

        self.processed_items: dict[CargoResultItemLint, dict] = {}
        self.last_task_result: TaskOutcome | None = None
        self.worktree_runner: WorktreeTaskRunner | None = None

    @property
    def task_queue(self):
        return self.scheduler.task_queue

    @property
    def queued_groups(self):
        return self.scheduler.queued_groups

    @property
    def in_flight_groups(self):
        return self.scheduler.in_flight_groups

    @property
    def group_pending_items(self):
        return self.scheduler.group_pending_items

    @property
    def group_attempts(self):
        return self.scheduler.group_attempts

    @property
    def auto_attempted_generations(self):
        return self.scheduler.auto_attempted_generations

    def get_current_result(self, source: str) -> ToolResult | None:
        if source not in self.stage_participants:
            return None
        return self.current_results.get(source)

    def set_current_result(self, source: str, result: ToolResult):
        self.current_results[source] = result

    def _missing_required_sources(self) -> list[str]:
        return [
            name
            for name, p in self.stage_participants.items()
            if p.enabled and p.schedulable and name not in self.current_results
        ]

    def _ensure_worktree_runner(self) -> WorktreeTaskRunner:
        if self.worktree_runner is None:
            self.worktree_runner = WorktreeTaskRunner(
                main_git=self.main_git,
                merge_lock=self.merge_lock,
                refresh_state_from_main=self._refresh_state_from_main,
                logger=logger,
            )
        return self.worktree_runner

    def _next_attempt(self, item: CargoResultItemLint) -> int:
        info = self.processed_items.get(item, {})
        return int(info.get("attempts", 0)) + 1

    def _build_proc_id(self, filter_keys: list[str], item: CargoResultItemLint) -> str:
        signature = build_group_signature(filter_keys)
        attempt = self._next_attempt(item)
        return build_proc_id(signature, attempt)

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

    def _refresh_state_from_main(self):
        previous_cwd = Path.cwd()
        try:
            chdir(self.project_dir)

            refreshed_results: dict[str, ToolResult] = {}
            for name, participant in self.stage_participants.items():
                if not participant.enabled:
                    continue
                result, err = participant.refresh(fix=False)
                if err:
                    logger.warning(f"Error refreshing {name} state: {err}")
                refreshed_results[name] = result

            for source, result in refreshed_results.items():
                self.set_current_result(source, result)

            previous_generation = self.generation
            self.generation += 1
            logger.info(
                "Generation advanced after successful integration: "
                f"{previous_generation} -> {self.generation}"
            )
            self._enqueue_generation_tasks()
            compile_result = self.current_results.get("compile")
            clippy_result = self.current_results.get("clippy")
            compile_lints = (
                cast(CargoResult, compile_result).res_data_lint
                if compile_result
                else []
            )
            clippy_lints = (
                cast(CargoResult, clippy_result).res_data_lint if clippy_result else []
            )
            logger.info(
                "Refreshed state and enqueued tasks for generation "
                f"{self.generation} "
                f"(compile_lints={len(compile_lints)}, "
                f"clippy_lints={len(clippy_lints)})"
            )

        finally:
            chdir(previous_cwd)

    def _run_task_in_worktree(self, proc_id: str, task_fn) -> bool:
        outcome = self._ensure_worktree_runner().run_task(
            proc_id=proc_id,
            task_fn=task_fn,
            worktree_scope_factory=self._worktree_scope,
        )
        self.last_task_result = outcome
        return outcome.success

    def _acquire_group(self, key: tuple[TASK_MODE, str, int]) -> bool:
        return self.scheduler.acquire_group(key)

    def _release_group(self, key: tuple[TASK_MODE, str, int]):
        self.scheduler.release_group(key)

    def _enqueue_task(self, task: TranslateTask):
        self.scheduler.enqueue_task(task)

    def _enqueue_tasks_from_result(
        self,
        source: str,
        source_result: CargoResult,
        mode: TASK_MODE,
    ):
        tasks = build_tasks_from_result(
            source=cast(SOURCE_NAME, source),
            source_result=source_result,
            mode=mode,
            generation=self.generation,
            filter_key_opts=self.filter_key_opts,
            group_attempts=self.scheduler.group_attempts,
        )
        for task in tasks:
            self._enqueue_task(task)

    def _enqueue_generation_tasks(self):
        missing_sources = self._missing_required_sources()
        if missing_sources:
            logger.warning(
                "Cannot enqueue generation tasks without required sources: "
                f"{missing_sources}"
            )
            return

        schedulable_participants = [
            (name, p)
            for name, p in self.stage_participants.items()
            if p.enabled and p.schedulable
        ]

        if not self.scheduler.is_auto_attempted(self.generation):
            for name, participant in schedulable_participants:
                if "auto_mappl" not in participant.enqueue_modes:
                    continue
                self._enqueue_tasks_from_result(
                    source=name,
                    source_result=cast(CargoResult, self.current_results[name]),
                    mode="auto_mappl",
                )
            self.scheduler.mark_auto_attempted(self.generation)

        for name, participant in schedulable_participants:
            if "agent" not in participant.enqueue_modes:
                continue
            self._enqueue_tasks_from_result(
                source=name,
                source_result=cast(CargoResult, self.current_results[name]),
                mode="agent",
            )

    def _next_task(self) -> TranslateTask | None:
        return self.scheduler.next_task(self.generation)

    def _log_scheduler_invariants(self):
        violations = self.scheduler.invariant_violations()
        if not violations:
            return

        self.scheduler.inc_metric("invariant_violations", len(violations))
        for violation in violations:
            logger.debug(f"Task scheduler invariant violation: {violation}")

    def _log_task_pool_metrics(self):
        task_metrics = json.dumps(self.task_pool_metrics, indent=2)
        logger.info(f"Task pool metrics:\n{task_metrics}")

    def _setup(self) -> bool:
        cargo_toml = self.project_dir / "Cargo.toml"
        if not cargo_toml.exists():
            logger.critical(f"{cargo_toml} does not exist")
            return False

        self.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        self.status_logs_dir.mkdir(parents=True, exist_ok=True)

        chdir(self.project_dir)

        for name, participant in self.stage_participants.items():
            if not participant.enabled:
                logger.info(f"Skipping disabled participant: {name}")
                continue

            result, err = participant.setup()
            if err:
                logger.warning(f"Error during initial {name}: {err}")

            self.set_current_result(name, result)
            lint_count = (
                len(result.res_data_lint) if isinstance(result, CargoResult) else 0
            )
            logger.info(
                f"Initial {name} result: "
                f"({lint_count})"
                f"\n{result.format_readable('file_count')}"
            )
            participant.post_process(result)

        enabled_non_schedulable = [
            p.name
            for p in self.stage_participants.values()
            if p.enabled and not p.schedulable
        ]

        for p in self.stage_participants.values():
            if p.enabled and p.schedulable:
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

        available_tool_specs: dict[str, dict] = {
            COMPILE_TOOLS: {
                "release": self.release,
                "timeout": self.tool_timeout,
                "filter_keys": filter_keys,
            },
            CLIPPY_TOOLS: {
                "lint_to_group_dct": self.lint_to_group_dct,
                "timeout": self.tool_timeout,
                "filter_keys": filter_keys,
            },
            TESTS_TOOLS: {
                "timeout": self.tool_timeout,
                "disable": "tests" in self.disable_participants,
            },
            GIT_TOOLS: {
                "project_dir": self.project_dir,
            },
            EDITOR_TOOLS: {},
            GlobTool.name: {},
            GrepTool.name: {},
        }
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
    ) -> tuple[dict, CargoResult | None, CargoResult | None, TestsResult | None]:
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
            if not participant.enabled:
                logger.info(f"Skipping disabled participant: {name}")
                status_dct[participant.result_key] = True
                continue

            result, err = participant.check(use_fix=use_fix)

            status_dct[participant.result_key] = check(
                kind=name,
                filter_keys=participant.filter_keys,
                initial_result=self.get_current_result(name),
                res_common=result,
                err=err,
            )

        enabled_keys = [
            p.result_key for p in self.stage_participants.values() if p.enabled
        ]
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
        return status_dct, None, None, None

    def _post_check_and_update(
        self,
        target_items: set[CargoResultItemLint],
        status_json: Path,
        filter_keys: list[str],
        use_fix: bool,
    ):
        status_dct, _, _, _ = self._status_check(
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=use_fix,
        )

        success = status_dct["success"]

        compile_result = cast(CargoResult | None, self.current_results.get("compile"))
        clippy_result = cast(CargoResult | None, self.current_results.get("clippy"))
        compile_lints = set(compile_result.res_data_lint) if compile_result else set()
        clippy_lints = set(clippy_result.res_data_lint) if clippy_result else set()
        new_result_data = compile_lints.union(clippy_lints)

        solved = set()
        unsolved = target_items
        if success:
            solved = target_items - new_result_data
            unsolved = target_items.intersection(new_result_data)

        for item in solved:
            self.processed_items.setdefault(item, {"attempts": 0, "solved": False})
            self.processed_items[item]["attempts"] += 1
            self.processed_items[item]["solved"] = True

        for item in unsolved:
            self.processed_items.setdefault(item, {"attempts": 0, "solved": False})
            self.processed_items[item]["attempts"] += 1

        if status_dct["success"]:
            for name in self.stage_participants:
                if name in self.current_results:
                    result = self.current_results[name]
                    participant = self.stage_participants[name]
                    participant.post_process(result)

        logger.info(f"Ending processing using filter keys: {filter_keys}\n")
        return success

    def _process_item(
        self,
        item: CargoResultItemLint,
        source_result: CargoResult,
    ) -> bool:
        # the item is treated as a sample for its filter_keys
        filter_keys = CargoResult.filter_keys_from_opts(item, self.filter_key_opts)
        proc_id = self._build_proc_id(filter_keys, item)

        filtered_source_result = source_result.filter(filter_keys)
        target_items = set(filtered_source_result.res_data_lint)

        prompt, tool_specs = self._get_prompt_and_tools_specs(
            item.filename,
            filter_keys,
        )

        mcp_config = self._build_mcp_config()

        logger.info(
            f"Starting processing using filter keys: {filter_keys}\n"
            f"Lints to process ({len(filtered_source_result.res_data_lint)}):\n"
            f"{filtered_source_result.format_readable('file_count')}\n"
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
            )

        return success

    def _process_machine_applicable_items(self, source_result: CargoResult) -> bool:
        self.mappl_clippy_calls += 1
        logger.info(f"#{self.mappl_clippy_calls} Processing machine_applicable items")

        filter_keys = ["machine_applicable"]
        filtered_source_result = source_result.filter(filter_keys)
        target_items = set(filtered_source_result.res_data_lint)

        status_json = (
            self.status_logs_dir / f"status-mappl-{self.mappl_clippy_calls}.json"
        )
        return self._post_check_and_update(
            target_items=target_items,
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=True,
        )

    def _process_item_in_worktree(
        self, task: TranslateTask, source_result: CargoResult
    ) -> bool:
        proc_id = self._build_proc_id(task.filter_keys, task.item)
        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_item(task.item, source_result),
        )

    def _process_machine_applicable_items_in_worktree(
        self, task: TranslateTask
    ) -> bool:
        source_result = self._get_source_result(task.source)
        if source_result is None:
            logger.warning(
                "Missing current source result for machine-applicable task: "
                f"source={task.source}"
            )
            return False

        proc_id = self._build_proc_id(task.filter_keys, task.item)
        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_machine_applicable_items(source_result),
        )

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

    def _get_source_result(self, source: str) -> CargoResult | None:
        if source not in self.stage_participants:
            logger.warning(f"Task source is not configured in participants: {source}")
            return None

        source_result = self.get_current_result(source)
        if source_result is None:
            logger.warning(f"Unknown or unavailable task source: {source}")
            return cast(CargoResult, source_result)

        if not isinstance(source_result, CargoResult):
            logger.warning(f"Task source is not CargoResult: {source}")
            return None

        return source_result

    def _is_task_eligible(self, task: TranslateTask) -> bool:
        source_result = self._get_source_result(task.source)
        if not source_result or not source_result.res_data_lint:
            logger.info("Empty source result or items for task")
            return False

        if task.item in self.processed_items:
            info_dct = self.processed_items[task.item]
            if info_dct.get("attempts", inf) > self.max_attempts:
                logger.warning(
                    f"Item exceeded {self.max_attempts} max_attempts: {task.item}"
                )
                return False

        return True

    def _dispatch_task(self, task: TranslateTask) -> bool:
        source_result = self._get_source_result(task.source)
        if source_result is None:
            return False

        if task.mode == "auto_mappl":
            return self._process_machine_applicable_items_in_worktree(task)
        return self._process_item_in_worktree(task, source_result)

    def run(self):
        proceed = self._setup()
        if not proceed:
            self._log_task_pool_metrics()
            return

        logger.info(
            f"Starting {self.project_id} "
            f"(generation={self.generation}, max_attempts={self.max_attempts})"
        )

        while True:
            self._log_scheduler_invariants()
            task = self._next_task()
            if task is None:
                break

            key = task.key
            logger.info(
                "Dispatch candidate: "
                f"source={task.source} mode={task.mode} "
                f"group={task.group_signature} gen={task.generation} "
                f"attempt={task.attempt}"
            )
            if not self._is_task_eligible(task):
                logger.info(f"Task skipped as ineligible: key={key}")
                self.scheduler.clear_key_state(key)
                continue

            if not self._acquire_group(key):
                msg = f"Task deferred due to in-flight group collision: key={key}"
                logger.info(msg)
                self.scheduler.mark_collision(key, task.item)
                continue

            try:
                self.scheduler.inc_metric("dispatched")
                if task.mode == "auto_mappl":
                    self.scheduler.inc_metric("auto_mappl_runs")
                success = self._dispatch_task(task)
            finally:
                self._release_group(key)

            if not success:
                attempt = self.scheduler.bump_attempt(key)
                self.scheduler.inc_metric("retryable_failure")
                if self.last_task_result:
                    logger.info(f"Task failure detail: {self.last_task_result}")

                if task.mode == "auto_mappl":
                    # only once per generation for machine applicable auto path
                    self.scheduler.clear_key_state(key)
                    self.scheduler.inc_metric("terminal_failure")
                elif attempt < self.max_attempts:
                    retry_task = task.model_copy(
                        update={
                            "attempt": attempt + 1,
                        }
                    )
                    logger.info(
                        "Retrying task: "
                        f"key={key} scheduler_attempt={attempt} "
                        f"next_task_attempt={retry_task.attempt}"
                    )
                    self._enqueue_task(retry_task)
                else:
                    logger.info(
                        "Task reached terminal retry boundary: "
                        f"key={key} scheduler_attempt={attempt} "
                        f"max_attempts={self.max_attempts}"
                    )
                    self.scheduler.clear_key_state(key)
                    self.scheduler.inc_metric("terminal_failure")
            else:
                self.scheduler.clear_key_state(key)
                self.scheduler.inc_metric("success")

            self._log_processed_items()

        self._log_task_pool_metrics()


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
    ).run()

    logger.info(f"Total time: {time() - st:.2f}s")


if __name__ == "__main__":
    main()
