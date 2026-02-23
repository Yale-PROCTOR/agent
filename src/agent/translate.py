import json
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser, Namespace
from contextlib import ExitStack
from os import chdir, environ
from pathlib import Path
from time import time

from strands_tools import stop

from agent.base_agent import BaseAgent
from agent.clippy import Clippy, ClippyTools
from agent.clippy_lint_map import ClippyLintMap
from agent.compile import Compile, CompileTools
from agent.editor import EditorTools
from agent.git_ops import Git, GitTools
from agent.openai_agent import OpenAIAgent
from agent.prompts import create_instructions_prompt
from agent.representation import CargoResult, TestsResult, ToolResult
from agent.tests import Tests, TestsTools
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
        lint_to_group_dct: dict,
        release: bool,
    ):
        self.project_dir = project_dir
        self.project_id = project_dir.as_posix()
        self.res_dir = res_dir
        self.agent = agent
        self.custom_tools = custom_tools or []
        self.mcp_tools = mcp_tools or []
        self.tool_timeout = tool_timeout
        self.llm_timeout = llm_timeout
        self.lint_to_group_dct = lint_to_group_dct
        self.release = release

        self.llm_file_log_dir = res_dir / "llm_response_logs"
        self.status_logs_dir = res_dir / "status_logs"

        self.compile: Compile = Compile(release, tool_timeout)
        self.clippy: Clippy = Clippy(lint_to_group_dct, tool_timeout)
        self.tests: Tests = Tests(tool_timeout)
        self.git: Git = Git(project_dir)

        self.initial_compile_result: CargoResult
        self.initial_clippy_result: CargoResult
        self.initial_tests_result: TestsResult

    def setup(self) -> bool:
        cargo_toml = self.project_dir / "Cargo.toml"
        if not cargo_toml.exists():
            logger.critical(f"{cargo_toml} does not exist")
            return False

        self.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        self.status_logs_dir.mkdir(parents=True, exist_ok=True)

        chdir(self.project_dir)

        self.initial_compile_result, err = self.compile.run_compile()
        if err:
            logger.warning(f"Error during initial compile: {err}")

        logger.info(
            f"Initial compile result: ({len(self.initial_compile_result.res_data)})\n"
            + self.initial_compile_result.format_readable("file_count")
        )

        self.clippy.rustup_add_clippy()
        self.initial_clippy_result, err = self.clippy.run_clippy(fix=True)
        if err:
            logger.warning(f"Error during initial clippy fix: {err}")

        self.initial_clippy_result.sort_by_file()
        logger.info(
            f"Initial clippy result: ({len(self.initial_clippy_result.res_data)})\n"
            + self.initial_clippy_result.format_readable("file_count")
        )

        if self.initial_clippy_result.is_successful():
            logger.info("Initial clippy fix resolved everything")
            return False

        self.initial_tests_result, err = self.tests.run_tests()
        if err:
            logger.warning(f"Error during initial tests: {err}")

        logger.info(
            "Initial tests result:\n" + self.initial_tests_result.format_readable()
        )

        return True

    def _get_prompt_and_tools(
        self,
        filename: str,
        file_path: Path,
        filter_keys: list[str],
    ) -> tuple[str, list, list]:
        clippy_tools = ClippyTools(
            self.lint_to_group_dct, self.tool_timeout, filter_keys
        )
        compile_tools = CompileTools(self.release, self.tool_timeout, filter_keys)
        tests_tools = TestsTools(self.tool_timeout)
        editor_tools = EditorTools(allowed_files=[file_path])
        git_tools = GitTools(self.project_dir, filename)

        available_tools = {
            "refresh_compile_lints": [compile_tools.refresh_compile_lints],
            "view_compile_lints": [compile_tools.view_compile_lints],
            "refresh_clippy_lints": [clippy_tools.refresh_clippy_lints],
            "view_clippy_lints": [clippy_tools.view_clippy_lints],
            "run_tests": [tests_tools.run_tests],
            "editor": editor_tools.get_tools(),
            "git_tools": git_tools.get_tools(),
            "stop": [stop],
        }

        tools = []
        custom_tool_names = []
        for name in self.custom_tools:
            if name not in available_tools:
                logger.warning(f"Provided unavailable custom tool: {name}")
                continue
            custom_tool_names.append(name)
            tools.extend(available_tools[name])

        prompt = create_instructions_prompt(custom_tool_names)

        mcp_clients = []
        for name in self.mcp_tools:
            if name not in self.agent.mcp_clients:
                logger.warning(f"Provided unavailable mcp tool: {name}")
                continue
            mcp_client = self.agent.mcp_clients[name]
            mcp_clients.append(mcp_client)

        return prompt, tools, mcp_clients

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

    def _commit_changes(self, tag: str):
        msg = self.git.git_status()
        if msg != "":
            logger.info("Committing changes...")
            logger.info(f"Status:\n{msg}")
            self.git.git_add(["."])
            files = ", ".join(
                [fstr.strip().split(" ")[-1] for fstr in msg.splitlines()]
            )
            commit_msg = f"orch: add changes for {tag}\nfiles modified: {files}"
            msg = self.git.git_commit(commit_msg)
            logger.info(f"{commit_msg}\n{msg}")

    def _check_and_update(
        self,
        status_dct: dict,
        res_common: ToolResult,
        err: str,
        kind: str,
        key: str,
        filter_keys: list[str],
        initial_result: ToolResult | None = None,
    ):
        if err:
            logger.critical(f"Error during final {kind}: {err}")
            return

        res_common = res_common.filter(filter_keys)
        logger.info(f"{kind}:\n{res_common.format_readable('file_count')}")

        if initial_result:
            initial_result = initial_result.filter(filter_keys)

        if not res_common.is_successful(initial_result):
            logger.warning(f"Unsuccessful final {kind}")
        else:
            logger.info(f"Successful final {kind}")
            status_dct[key] = True

    def _create_status_json(
        self,
        status_json: Path,
        filter_keys: list[str],
        tag: str,
    ) -> dict:
        success_statuses = [
            "compile_lints_success",
            "clippy_lints_success",
            "tests_success",
        ]

        status_dct = {
            "model_id": self.agent.model_id,
            **dict.fromkeys(success_statuses, False),
            "success": False,
        }

        res_base, err = self.compile.run_compile()
        self._check_and_update(
            status_dct,
            res_base,
            err,
            "compile",
            "compile_lints_success",
            filter_keys,
            self.initial_compile_result,
        )

        res_base, err = self.clippy.run_clippy()
        self._check_and_update(
            status_dct,
            res_base,
            err,
            "clippy",
            "clippy_lints_success",
            filter_keys,
            self.initial_clippy_result,
        )

        res_tests, err = self.tests.run_tests()
        self._check_and_update(
            status_dct,
            res_tests,
            err,
            "tests",
            "tests_success",
            [],
            self.initial_tests_result,
        )

        success = all(status_dct[val] for val in success_statuses)
        status_dct["success"] = success

        if not success:
            self._revert_changes()
        else:
            self._commit_changes(tag)

        with status_json.open("wt") as fp:
            fp.write(json.dumps(status_dct) + "\n")

        logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
        return status_dct

    def _process_tag(
        self, filename: str, tag: str, partial_file_id: str, file_path: Path
    ):
        file_id = f"{partial_file_id}_{tag}"
        filter_keys = tag.split("::") + [filename]

        if not self.initial_clippy_result:
            return

        logger.info(
            "Lints to process:\n"
            + self.initial_clippy_result.filter(filter_keys).format_readable(
                "file_count"
            )
        )

        prompt, tools, mcp_clients = self._get_prompt_and_tools(
            filename,
            file_path,
            filter_keys,
        )

        logger.info(f"Starting processing {filename} for {tag}")

        try:
            st = time()
            with ExitStack() as stack:
                for mcp_client in mcp_clients:
                    stack.enter_context(mcp_client)
                    mcp_tool_clients = mcp_client.list_tools_sync()
                    tools.extend(mcp_tool_clients)

                response = self.agent.query(
                    prompt=prompt,
                    tools=tools,
                    timeout_sec=self.llm_timeout,
                    temperature=0,
                )

            took_time = time() - st
            logger.info(f"Took time: {took_time:.2f}s")

            llm_out = self.llm_file_log_dir / f"llm_response_{file_id}.txt"
            with llm_out.open("wt") as fp:
                fp.write(f"{response.to_string()}\n\n")
                fp.write(f"Took time: {took_time:.2f}s\n")

        except Exception as e:
            logger.error(f"Exception found processing {self.project_id}", exc_info=e)

        finally:
            status_json = self.status_logs_dir / f"status_{file_id}.json"
            self._create_status_json(
                status_json=status_json,
                filter_keys=filter_keys,
                tag=tag,
            )
            logger.info(f"Ending processing {filename} for {tag}\n")

    def run(self):
        proceed = self.setup()
        if not proceed:
            return

        res_file_count_dct = self.initial_clippy_result.to_count_dct(by_file=True)
        if not res_file_count_dct:
            return

        logger.info(f"Starting {self.project_id}")

        for filename, tag_dct in res_file_count_dct.items():
            file_path = Path(filename).resolve()
            partial_file_id = str(file_path.relative_to(self.project_dir)).replace(
                "/", "--"
            )

            for tag in tag_dct:
                self._process_tag(filename, tag, partial_file_id, file_path)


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
        default=Path("./results"),
        help="the results directory",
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

    all_tools = list(BaseAgent.available_tool_names)
    parser.add_argument(
        "--custom_tools",
        nargs="*",
        default=all_tools,
        choices=all_tools,
        help="specify which custom tools to use",
    )

    parser.add_argument(
        "--mcp_tools",
        nargs="*",
        default=[],
        choices=list(BaseAgent.mcp_clients.keys()),
        help="specify which mcp tools to use, ",
    )

    parser.add_argument(
        "--tool_timeout",
        type=float,
        default=300.0,
        help="specify the timeout (sec) of compile, clippy, tests tools",
    )

    parser.add_argument(
        "--llm_timeout",
        type=float,
        default=150.0,
        help="specify the timeout (sec) of an agent query",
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
        lint_to_group_dct=lint_to_group_dct,
        release=release,
    ).run()

    logger.info(f"Total time: {time() - st:.2f}s")


if __name__ == "__main__":
    main()
