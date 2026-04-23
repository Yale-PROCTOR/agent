import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from collections.abc import Callable
from contextlib import contextmanager
from math import inf
from os import chdir, environ
from pathlib import Path
from queue import Queue
from tempfile import gettempdir
from threading import Lock
from time import time, time_ns
from typing import get_args

from agent.base_agent import BaseAgent
from agent.clippy import CLIPPY_TOOLS, Clippy
from agent.clippy_lint_map import ClippyLintMap
from agent.compile import COMPILE_TOOLS, Compile
from agent.editor import EDITOR_TOOLS
from agent.git_ops import GIT_TOOLS, Git
from agent.glob import GlobTool
from agent.grep import GrepTool
from agent.openai_agent import OpenAIAgent
from agent.prompts import create_instructions_prompt
from agent.representation import (
    FILTER_KEY_OPT,
    CargoResult,
    CargoResultItemLint,
    TestsResult,
    ToolResult,
)
from agent.tests import TESTS_TOOLS, Tests
from agent.utils import getLogger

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
        disable_tests: bool,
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
        self.disable_tests = disable_tests
        self.max_attempts = max_attempts
        self.mappl_clippy_calls = 0

        self.llm_file_log_dir = res_dir / "llm_response_logs"
        self.status_logs_dir = res_dir / "status_logs"

        self.compile: Compile = Compile(release, tool_timeout)
        self.clippy: Clippy = Clippy(lint_to_group_dct, tool_timeout)
        self.tests: Tests = Tests(tool_timeout, disable_tests)
        self.git: Git
        self.main_git: Git
        self.merge_lock = Lock()

        self.current_compile_result: CargoResult
        self.current_clippy_result: CargoResult
        self.current_tests_result: TestsResult

        self.compile_queue: Queue[CargoResultItemLint] = Queue()
        self.clippy_queue: Queue[CargoResultItemLint] = Queue()

        self.processed_items: dict[CargoResultItemLint, dict] = {}
        self.in_flight_groups: set[str] = set()
        self.in_flight_groups_lock = Lock()
        self.last_task_result: dict[str, str | bool] = {}

    @staticmethod
    def _group_signature(filter_keys: list[str]) -> str:
        normalized = [
            key.strip().replace("/", ".") for key in filter_keys if key.strip()
        ]
        if not normalized:
            return "all"
        return "-".join(normalized)

    def _next_attempt(self, item: CargoResultItemLint) -> int:
        info = self.processed_items.get(item, {})
        return int(info.get("attempts", 0)) + 1

    def _build_proc_id(self, filter_keys: list[str], item: CargoResultItemLint) -> str:
        signature = self._group_signature(filter_keys)
        attempt = self._next_attempt(item)
        return f"{signature}-a{attempt}"

    @staticmethod
    def _safe_ref_part(raw: str) -> str:
        raw = raw.replace("/", ".")
        allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_."
        safe = "".join(ch if ch in allowed else "-" for ch in raw)
        safe = safe.strip("-.")
        return safe or "task"

    def _build_branch_name(self, proc_id: str) -> str:
        return f"orch-{self._safe_ref_part(proc_id)}"

    def _build_worktree_path(self, proc_id: str) -> Path:
        safe = self._safe_ref_part(proc_id)
        return Path(gettempdir()) / f"agent-{safe}-{time_ns()}"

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

    def _integrate_branch(self, branch: str, worktree_path: Path):
        with self.merge_lock:
            self.main_git.git_rebase_worktree_onto_main(worktree_path, branch)
            self.main_git.git_merge_branch_to_main_ff(branch)

    def _cleanup_worktree(self, branch: str, worktree_path: Path):
        errors = []
        try:
            self.main_git.git_worktree_remove(worktree_path)
        except Exception as e:
            errors.append(e)

        try:
            self.main_git.git_branch_delete(branch)
        except Exception as e:
            errors.append(e)

        if errors:
            logger.warning(f"Cleanup encountered errors for {branch}: {errors}")

    def _refresh_state_from_main(self):
        previous_cwd = Path.cwd()
        try:
            chdir(self.project_dir)

            res_compile, err = self.compile.run_compile(fix=False)
            if err:
                logger.warning(f"Error refreshing compile state: {err}")

            res_clippy, err = self.clippy.run_clippy(fix=False)
            if err:
                logger.warning(f"Error refreshing clippy state: {err}")

            res_tests, err = self.tests.run_tests()
            if err:
                logger.warning(f"Error refreshing tests state: {err}")

            self.current_compile_result = res_compile
            self.compile_queue = res_compile.to_queue()

            self.current_clippy_result = res_clippy
            self.clippy_queue = res_clippy.to_queue()

            self.current_tests_result = res_tests

        finally:
            chdir(previous_cwd)

    def _run_task_in_worktree(
        self,
        proc_id: str,
        task_fn: Callable[[], bool],
    ) -> bool:
        branch = self._build_branch_name(proc_id)
        worktree_path = self._build_worktree_path(proc_id)
        created = False

        def set_task_result(success: bool, reason: str):
            self.last_task_result = {
                "proc_id": proc_id,
                "branch": branch,
                "success": success,
                "reason": reason,
            }

        try:
            self.main_git.git_worktree_add(branch, worktree_path)
            created = True

        except Exception as e:
            set_task_result(False, "worktree_create_failed")
            logger.error(f"Task failed in worktree for {proc_id}", exc_info=e)
            return False

        try:
            with self._worktree_scope(worktree_path):
                try:
                    success = task_fn()
                except Exception as e:
                    set_task_result(False, "task_exception")
                    logger.error(f"Task failed in worktree for {proc_id}", exc_info=e)
                    return False

            if not success:
                set_task_result(False, "task_failed")
                return False

            try:
                self._integrate_branch(branch, worktree_path)
                self._refresh_state_from_main()
            except Exception as e:
                set_task_result(False, "integrate_failed")
                logger.error(f"Task failed in worktree for {proc_id}", exc_info=e)
                return False

            set_task_result(True, "success")
            return True

        finally:
            if created:
                self._cleanup_worktree(branch, worktree_path)

    def _acquire_group(self, group_signature: str) -> bool:
        with self.in_flight_groups_lock:
            if group_signature in self.in_flight_groups:
                return False
            self.in_flight_groups.add(group_signature)
            return True

    def _release_group(self, group_signature: str):
        with self.in_flight_groups_lock:
            self.in_flight_groups.discard(group_signature)

    def _setup(self) -> bool:
        cargo_toml = self.project_dir / "Cargo.toml"
        if not cargo_toml.exists():
            logger.critical(f"{cargo_toml} does not exist")
            return False

        self.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        self.status_logs_dir.mkdir(parents=True, exist_ok=True)

        chdir(self.project_dir)

        self.current_compile_result, err = self.compile.run_compile(fix=True)
        if err:
            logger.warning(f"Error during initial compile: {err}")

        logger.info(
            f"Initial compile result: "
            f"({len(self.current_compile_result.res_data_lint)})\n"
            + self.current_compile_result.format_readable("file_count")
        )

        self.clippy.rustup_add_clippy()
        self.current_clippy_result, err = self.clippy.run_clippy(fix=True)
        if err:
            logger.warning(f"Error during initial clippy fix: {err}")

        self.current_clippy_result.sort_by_file()
        logger.info(
            f"Initial clippy result: "
            f"({len(self.current_clippy_result.res_data_lint)})\n"
            + self.current_clippy_result.format_readable("file_count")
        )

        if self.current_clippy_result.is_successful():
            logger.info("Initial clippy fix resolved everything")
            return False

        self.current_tests_result, err = self.tests.run_tests()
        if err:
            logger.warning(f"Error during initial tests: {err}")

        logger.info(
            "Initial tests result:\n" + self.current_tests_result.format_readable()
        )

        self.compile_queue = self.current_compile_result.to_queue()
        self.clippy_queue = self.current_clippy_result.to_queue()

        # create the git repo now after possible automatic fixes
        self.git = Git(self.project_dir)
        self.main_git = self.git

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
                "disable": self.disable_tests,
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
    ) -> tuple[dict, CargoResult, CargoResult, TestsResult]:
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

        success_statuses = [
            "compile_lints_success",
            "clippy_lints_success",
            "tests_success",
        ]

        status_dct = {
            "model_id": self.agent.model_id,
            "success": False,
        }

        res_compile, err = self.compile.run_compile(fix=use_fix)
        status_dct["compile_lints_success"] = check(
            kind="compile",
            filter_keys=filter_keys,
            initial_result=self.current_compile_result,
            res_common=res_compile,
            err=err,
        )

        res_clippy, err = self.clippy.run_clippy(fix=use_fix)
        status_dct["clippy_lints_success"] = check(
            kind="clippy",
            filter_keys=filter_keys,
            initial_result=self.current_clippy_result,
            res_common=res_clippy,
            err=err,
        )

        res_tests, err = self.tests.run_tests()
        status_dct["tests_success"] = check(
            kind="tests",
            filter_keys=[],
            initial_result=self.current_tests_result,
            res_common=res_tests,
            err=err,
        )

        success = all(status_dct[val] for val in success_statuses)
        status_dct["success"] = success

        if not success:
            self._revert_changes()
        else:
            self._commit_changes("::".join(filter_keys))

        with status_json.open("wt") as fp:
            fp.write(json.dumps(status_dct) + "\n")
            logger.info(f"Status stored in {status_json}")

        logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
        return status_dct, res_compile, res_clippy, res_tests

    def _post_check_and_update(
        self,
        target_items: set[CargoResultItemLint],
        status_json: Path,
        filter_keys: list[str],
        use_fix: bool,
    ):
        status_dct, res_compile, res_clippy, res_tests = self._status_check(
            status_json=status_json,
            filter_keys=filter_keys,
            use_fix=use_fix,
        )

        success = status_dct["success"]
        new_result_data = set(res_compile.res_data_lint).union(res_clippy.res_data_lint)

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
            self.current_compile_result = res_compile
            self.compile_queue = res_compile.to_queue()

            self.current_clippy_result = res_clippy
            self.clippy_queue = res_clippy.to_queue()

            self.current_tests_result = res_tests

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
        self,
        item: CargoResultItemLint,
        source_result: CargoResult,
        filter_keys: list[str],
    ) -> bool:
        proc_id = self._build_proc_id(filter_keys, item)
        return self._run_task_in_worktree(
            proc_id,
            lambda: self._process_item(item, source_result),
        )

    def _process_machine_applicable_items_in_worktree(
        self,
        item: CargoResultItemLint,
        source_result: CargoResult,
    ) -> bool:
        filter_keys = ["machine_applicable"]
        proc_id = self._build_proc_id(filter_keys, item)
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

    def run(self):
        proceed = self._setup()
        if not proceed:
            return

        logger.info(f"Starting {self.project_id}")

        while not self.compile_queue.empty() or not self.clippy_queue.empty():
            if not self.compile_queue.empty():
                item = self.compile_queue.get()
                source_queue = self.compile_queue
                source_result = self.current_compile_result
            else:
                item = self.clippy_queue.get()
                source_queue = self.clippy_queue
                source_result = self.current_clippy_result

            if not isinstance(item, CargoResultItemLint):
                logger.warning(f"Provided non CargoResultItemLint item: {item}")
                continue

            if not source_result or not source_result.res_data_lint:
                logger.info("Empty source result or items")
                continue

            if item in self.processed_items:
                info_dct = self.processed_items[item]
                if info_dct.get("attempts", inf) > self.max_attempts:
                    logger.warning(
                        f"Item exceeded {self.max_attempts} max_attempts: {item}"
                    )
                    continue

            if item.machine_applicable and item not in self.processed_items:
                filter_keys = ["machine_applicable"]
            else:
                filter_keys = CargoResult.filter_keys_from_opts(
                    item,
                    self.filter_key_opts,
                )

            group_signature = self._group_signature(filter_keys)
            if not self._acquire_group(group_signature):
                logger.info(f"Group is already in flight, skipping item: {item}")
                continue

            try:
                if item.machine_applicable and item not in self.processed_items:
                    success = self._process_machine_applicable_items_in_worktree(
                        item,
                        source_result,
                    )
                else:
                    success = self._process_item_in_worktree(
                        item,
                        source_result,
                        filter_keys,
                    )
            finally:
                self._release_group(group_signature)

            if not success:
                if self.last_task_result:
                    logger.info(f"Task failure detail: {self.last_task_result}")
                source_queue.put(item)

            self._log_processed_items()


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
        "--disable_tests",
        action="store_true",
        help="disable tests if they are unavailable",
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
        disable_tests=args.disable_tests,
        max_attempts=args.max_attempts,
    ).run()

    logger.info(f"Total time: {time() - st:.2f}s")


if __name__ == "__main__":
    main()
