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
from agent.representation import CargoResultBase, TestsResult, ToolResult
from agent.tests import Tests, TestsTools
from agent.utils import getLogger

logger = getLogger(__name__)


def translate(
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
    project_id = project_dir.as_posix()

    llm_file_log_dir = res_dir / "llm_response_logs"
    llm_file_log_dir.mkdir(parents=True, exist_ok=True)

    status_logs_dir = res_dir / "status_logs"
    status_logs_dir.mkdir(parents=True, exist_ok=True)

    cargo_toml = project_dir / "Cargo.toml"
    if not cargo_toml.exists():
        logger.critical(f"{cargo_toml} does not exist")
        return

    chdir(project_dir)

    compile = Compile(release, tool_timeout)
    initial_compile_result, err = compile.run_compile()
    if err:
        logger.warning(f"Error during initial compile: {err}")

    logger.info(
        "Initial compile result:\n"
        + initial_compile_result.format_readable("file_count")
    )

    clippy = Clippy(lint_to_group_dct, tool_timeout)
    clippy.rustup_add_clippy()
    initial_clippy_result, err = clippy.run_clippy(fix=True)
    if err:
        logger.warning(f"Error during initial clippy fix: {err}")

    logger.info(
        "Initial clippy result:\n" + initial_clippy_result.format_readable("file_count")
    )

    if initial_clippy_result.is_successful():
        logger.info("Initial clippy fix resolved everything")
        return

    tests = Tests(tool_timeout)
    initial_tests_result, err = tests.run_tests()
    if err:
        logger.warning(f"Error during initial tests: {err}")

    logger.info("Initial tests result:\n" + initial_tests_result.format_readable())

    res_file_count_dct = initial_clippy_result.to_count_dct(by_file=True)
    logger.info(f"Starting {project_id}")
    logger.info(f"Files to resolve: {len(res_file_count_dct)}\n")

    for filename, tag_dct in res_file_count_dct.items():
        file_path = Path(filename).resolve()
        partial_file_id = str(file_path.relative_to(project_dir)).replace("/", "--")

        for tag in tag_dct:
            file_id = f"{partial_file_id}_{tag}"
            filter_keys = tag.split("::") + [filename]

            logger.info(
                "Lints to process:\n"
                + initial_clippy_result.filter(filter_keys).format_readable(
                    "file_count"
                )
            )

            clippy_tools = ClippyTools(lint_to_group_dct, tool_timeout, filter_keys)
            compile_tools = CompileTools(release, tool_timeout, filter_keys)
            tests_tools = TestsTools(tool_timeout)
            editor_tools = EditorTools(allowed_files=[file_path])
            git_tools = GitTools(project_dir, filename)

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

            # filter custom tools
            custom_tool_names = []
            custom_tools = custom_tools or []
            for name in custom_tools:
                if name not in available_tools:
                    logger.warning(f"Provided unavailable custom tool: {name}")
                    continue

                custom_tool_names.append(name)
                tools.extend(available_tools[name])

            prompt = create_instructions_prompt(custom_tool_names)

            # filter mcp tools
            mcp_clients = []
            mcp_tools = mcp_tools or []
            for name in mcp_tools:
                if name not in agent.mcp_clients:
                    logger.warning(f"Provided unavailable mcp tool: {name}")
                    continue

                mcp_client = agent.mcp_clients[name]
                mcp_clients.append(mcp_client)

            logger.info(f"Starting processing {filename} for {tag}")

            try:
                st = time()

                with ExitStack() as stack:
                    for mcp_client in mcp_clients:
                        stack.enter_context(mcp_client)
                        mcp_tool_clients = mcp_client.list_tools_sync()
                        tools.extend(mcp_tool_clients)

                    response = agent.query(
                        prompt=prompt,
                        tools=tools,
                        timeout_sec=llm_timeout,
                        temperature=0,
                    )

                took_time = time() - st
                logger.info(f"Took time: {took_time:.2f}s")

                llm_out = llm_file_log_dir / f"llm_response_{file_id}.txt"
                with llm_out.open("wt") as fp:
                    fp.write(f"{response.to_string()}\n\n")
                    fp.write(f"Took time: {took_time:.2f}s\n")

            except Exception as e:
                logger.error(f"Exception found processing {project_id}", exc_info=e)

            finally:
                status_json = status_logs_dir / f"status_{file_id}.json"
                create_status_json(
                    model_id=agent.model_id,
                    status_json=status_json,
                    project_dir=project_dir,
                    filter_keys=filter_keys,
                    tag=tag,
                    compile=compile,
                    initial_compile_result=initial_compile_result,
                    clippy=clippy,
                    initial_clippy_result=initial_clippy_result,
                    tests=tests,
                    initial_tests_result=initial_tests_result,
                )
                logger.info(f"Ending processing {filename} for {tag}\n")

    logger.info(f"Ending {project_id}\n")


def create_status_json(
    model_id: str,
    status_json: Path,
    project_dir: Path,
    filter_keys: list[str],
    tag: str,
    compile: Compile,
    initial_compile_result: CargoResultBase,
    clippy: Clippy,
    initial_clippy_result: CargoResultBase,
    tests: Tests,
    initial_tests_result: TestsResult,
) -> dict:
    success_statuses = [
        "compile_lints_success",
        "clippy_lints_success",
        "tests_success",
    ]

    status_dct = {
        "model_id": model_id,
        **dict.fromkeys(success_statuses, False),
        "success": False,
    }

    git = Git(project_dir)

    def check_and_update(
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

    res_base, err = compile.run_compile()
    check_and_update(
        res_base,
        err,
        "compile",
        "compile_lints_success",
        filter_keys,
        initial_compile_result,
    )

    res_base, err = clippy.run_clippy()
    check_and_update(
        res_base,
        err,
        "clippy",
        "clippy_lints_success",
        filter_keys,
        initial_clippy_result,
    )

    res_tests, err = tests.run_tests()
    check_and_update(
        res_tests,
        err,
        "tests",
        "tests_success",
        [],
        initial_tests_result,
    )

    success = all(status_dct[val] for val in success_statuses)
    status_dct["success"] = success

    if not success:
        logger.warning("Reverting changes...")

        msg = git.git_status()
        logger.info(f"Status before:\n{msg}")

        msg = git.git_restore_staged(["."])
        logger.info(f"Restoring staged changes:\n{msg}")

        msg = git.git_restore_unstaged(["."])
        logger.info(f"Restoring unstaged changes:\n{msg}")

        msg = git.git_status()
        logger.info(f"Status after:\n{msg}")

    else:
        msg = git.git_status()
        if msg != "":
            logger.info("Committing changes...")
            logger.info(f"Status:\n{msg}")
            git.git_add(["."])
            files = ", ".join(
                [fstr.strip().split(" ")[-1] for fstr in msg.splitlines()]
            )
            commit_msg = f"orch: add changes for {tag}\nfiles modified: {files}"
            msg = git.git_commit(commit_msg)
            logger.info(f"{commit_msg}\n{msg}")

    with status_json.open("wt") as fp:
        fp.write(json.dumps(status_dct) + "\n")

    logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
    return status_dct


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

    translate(
        project_dir=project_dir,
        res_dir=res_dir,
        agent=agent,
        custom_tools=custom_tools,
        mcp_tools=mcp_tools,
        tool_timeout=tool_timeout,
        llm_timeout=llm_timeout,
        lint_to_group_dct=lint_to_group_dct,
        release=release,
    )

    logger.info(f"Total time: {time() - st:.2f}s")


if __name__ == "__main__":
    main()
