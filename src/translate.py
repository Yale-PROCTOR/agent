import argparse
import json
from contextlib import ExitStack
from os import chdir, environ
from pathlib import Path
from time import time
from typing import Union

from agent import BaseAgent
from clippy import Clippy, ClippyTools
from compile import Compile, CompileTools
from editor import EditorTools
from git_ops import GitTools
from openai_agent import OpenAIAgent
from prompts import create_instructions_prompt
from representation import CargoResultBase, TestsResult
from tests import Tests, TestsTools
from utils import getLogger

logger = getLogger(__name__)


def translate(
    project_dir: Path,
    res_dir: Path,
    agent: BaseAgent,
    lint_to_group_dct: dict,
    custom_tools: list[str],
    mcp_tools: list[str],
    timeout: int,
    release: bool = True,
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

    clippy = Clippy(lint_to_group_dct, timeout)
    clippy.rustup_add_clippy()

    res_base, err = clippy.run_clippy(fix=True)
    if err:
        logger.critical(f"Error during initial clippy fix: {err}")
        return
    elif res_base.is_successful():
        logger.info("Initial clippy fix resolved everything")
        return

    res_file_base_dct = res_base.convert_to_file_base().res_dct

    logger.info(f"Starting {project_id}")
    logger.info(f"Files to resolve: {len(res_file_base_dct)}")

    for filename in res_file_base_dct:
        file_path = Path(filename)
        file_basename = file_path.name

        clippy_tools = ClippyTools(lint_to_group_dct, timeout, filename)
        compile_tools = CompileTools(release, timeout, filename)
        tests_tools = TestsTools(timeout)
        editor_tools = EditorTools()
        git_tools = GitTools(project_dir, filename)

        available_tools = {
            "refresh_compile_lints": [compile_tools.refresh_compile_lints],
            "view_compile_lints": [compile_tools.view_compile_lints],
            "refresh_clippy_lints": [clippy_tools.refresh_clippy_lints],
            "view_clippy_lints": [clippy_tools.view_clippy_lints],
            "run_tests": [tests_tools.run_tests],
            "editor": [editor_tools.get_editor_tool()],
            "git_tools": git_tools.get_tools(),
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

        logger.info(f"Starting processing {filename}")

        try:
            st = time()

            with ExitStack() as stack:
                for mcp_client in mcp_clients:
                    stack.enter_context(mcp_client)
                    mcp_tool_clients = mcp_client.list_tools_sync()
                    tools.extend(mcp_tool_clients)

                response = agent.query(prompt, tools, temperature=0)

            # logger.info(response.to_string(with_trace=False))

            took_time = time() - st
            logger.info(f"Took time: {took_time:.2f}s")

            llm_out = llm_file_log_dir / f"llm_response_{file_basename}.txt"
            with open(llm_out, "w") as fp:
                fp.write(f"{response.to_string()}\n\n")
                fp.write(f"Took time: {took_time:.2f}s\n")

        except Exception as e:
            logger.error(f"Exception found evaluating {project_id}", exc_info=e)

        finally:
            status_json = status_logs_dir / f"status_{file_basename}.json"
            status_dct = create_status_json(
                res_dir=res_dir,
                model_id=agent.model_id,
                status_json=status_json,
                filename=filename,
                lint_to_group_dct=lint_to_group_dct,
                timeout=timeout,
                release=release,
            )
            logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
            logger.info(f"Ending processing {filename}")

    logger.info(f"Ending {project_id}\n")


def create_status_json(
    res_dir: Path,
    model_id: str,
    status_json: Path,
    filename: str,
    lint_to_group_dct: dict,
    timeout: int,
    release: bool,
) -> dict:
    success_statuses = [
        "compile_lints_success",
        "clippy_lints_success",
        "tests_success",
    ]

    status_dct = {
        "model_id": model_id,
        **{key: False for key in success_statuses},
        "success": False,
    }

    def check_and_update(
        res_common: Union[CargoResultBase, TestsResult],
        err: str,
        kind: str,
        key: str,
        filename: str = None,
    ):
        if err:
            logger.critical(f"Error during final {kind}: {err}")
            return

        if filename:
            assert isinstance(res_common, CargoResultBase)

            res_common, f_err = res_common.convert_to_file_base().filter([filename])
            if f_err:
                logger.critical(f"Error during final {kind} filtering: {f_err}")
                return

        if not res_common.is_successful():
            logger.warning(f"Unsuccessful final {kind}")

        else:
            logger.info(f"Successful final {kind}")
            status_dct[key] = True

    res_base, err = Compile(release, timeout).run_compile()
    check_and_update(res_base, err, "compilation", "compile_lints_success", filename)

    res_base, err = Clippy(lint_to_group_dct, timeout).run_clippy()
    check_and_update(res_base, err, "clippy", "clippy_lints_success", filename)

    res_tests, err = Tests(timeout).run_tests()
    check_and_update(res_tests, err, "tests", "tests_success")

    status_dct["success"] = all(status_dct[val] for val in success_statuses)

    with open(status_json, "wt") as fp:
        fp.write(json.dumps(status_dct) + "\n")

    return status_dct


def get_parser():
    parser = argparse.ArgumentParser(
        usage="%(prog)s [options]",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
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

    parser.add_argument(
        "--custom_tools",
        nargs="*",
        default=list(BaseAgent.custom_tool_names),
        choices=list(BaseAgent.custom_tool_names),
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
        "--timeout",
        default=300,
        help="specify the timeout of compile, clippy, tests tools",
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


if __name__ == "__main__":
    parser = get_parser()
    args = parser.parse_args()

    agent = get_agent_from_args(args)

    project_dir = args.project_dir

    res_dir = Path(args.res_dir).absolute()
    res_dir.mkdir(parents=True, exist_ok=True)

    custom_tools = args.custom_tools
    mcp_tools = args.mcp_tools
    timeout = args.timeout

    json_dir = Path(environ.get("CLIPPY_CONF_DIR", "."))
    lint_to_group_json = json_dir / "clippy_lint_to_group.json"
    with open(lint_to_group_json, "rt") as fd:
        lint_to_group_dct = json.load(fd)

    st = time()

    translate(
        project_dir=project_dir,
        res_dir=res_dir,
        agent=agent,
        lint_to_group_dct=lint_to_group_dct,
        custom_tools=custom_tools,
        mcp_tools=mcp_tools,
        timeout=timeout,
    )

    logger.info(f"Total Time: {time() - st:.2f}s")
