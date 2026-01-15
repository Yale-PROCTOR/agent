import argparse
import json
from contextlib import ExitStack
from os import chdir, environ
from pathlib import Path
from time import time

from agent import BaseAgent
from clippy import ClippyTools, run_clippy, rustup_add_clippy
from compile import create_compile_tool
from editor import create_editor_tool
from openai_agent import OpenAIAgent
from tests import create_tests_tool, run_tests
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
    llm_out = res_dir / "llm_response.txt"
    project_id = project_dir.as_posix()

    cargo_toml = project_dir / "Cargo.toml"
    if not cargo_toml.exists():
        logger.critical(f"{cargo_toml} does not exist")
        return

    chdir(project_dir)
    rustup_add_clippy()

    clippy_tools = ClippyTools(lint_to_group_dct, timeout)
    available_tools = {
        "compile_tool": create_compile_tool(release, timeout),
        "refresh_clippy_lints_tool": clippy_tools.refresh_clippy_lints_tool,
        "view_clippy_lints_tool": clippy_tools.view_clippy_lints_tool,
        "tests_tool": create_tests_tool(timeout),
        "editor_tool": create_editor_tool(),
    }

    tools = []

    # filter custom tools
    custom_tool_names = []
    custom_tools = custom_tools or []
    for name in custom_tools:
        if name not in available_tools:
            logger.warning(f"Provided unavailable custom tool: {name}")
        else:
            custom_tool_names.append(name)
            tools.append(available_tools[name])

    # filter mcp tools
    mcp_clients = []
    mcp_tools = mcp_tools or []
    for name in mcp_tools:
        if name not in agent.mcp_clients:
            logger.warning(f"Provided unavailable mcp tool: {name}")
        else:
            mcp_clients.append(agent.mcp_clients[name])

    initial_lints_dct, err = run_clippy(
        lint_to_group_dct=lint_to_group_dct,
        timeout=timeout,
        fix=True,
    )
    if err:
        logger.critical(f"Error during initial clippy fix: {err}")
        return
    elif not initial_lints_dct:
        logger.info("Initial clippy fix resolved everything")
        return

    prompt = agent.create_prompt(custom_tool_names)

    logger.info(f"Starting {project_id}")
    try:
        st = time()

        with ExitStack() as stack:
            for mcp_client in mcp_clients:
                stack.enter_context(mcp_client)
                mcp_tools = mcp_client.list_tools_sync()
                tools.extend(mcp_tools)

            response = agent.query(prompt, tools, temperature=0)

        logger.info(response.to_string(with_trace=False))

        took_time = time() - st
        logger.info(f"Took time: {took_time:.2f}s")

        with open(llm_out, "w") as fd:
            fd.write(f"{response.to_string()}\n\n")
            fd.write(f"Took time: {took_time:.2f}s\n")

    except Exception as e:
        logger.error(f"Exception found evaluating {project_id}", exc_info=e)

    finally:
        status_dct = create_status_json(
            res_dir=res_dir,
            model_id=agent.model_id,
            lint_to_group_dct=lint_to_group_dct,
            timeout=timeout,
        )
        logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
        logger.info(f"Ending {project_id}")


def create_status_json(
    res_dir: Path, model_id: str, lint_to_group_dct: dict, timeout: int
) -> dict:
    status_json = res_dir / "status.json"
    status_dct = {
        "model_id": model_id,
        "lints_success": False,
        "tests_success": False,
        "success": False,
    }

    lints_dct, err = run_clippy(
        lint_to_group_dct=lint_to_group_dct,
        timeout=timeout,
    )
    if err:
        logger.critical(f"Error during final clippy lints: {err}")
    elif not lints_dct:
        logger.info("Final clippy success")
        status_dct["lints_success"] = True

    tests_dct, err = run_tests(timeout=timeout)
    if err:
        logger.critical(f"Error during final tests: {err}")
    elif tests_dct["errors"] + tests_dct["failures"] == 0:
        logger.info("Final tests success")
        status_dct["tests_success"] = True

    status_dct["success"] = status_dct["lints_success"] and status_dct["tests_success"]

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
        default=list(BaseAgent.custom_tool_prompts.keys()),
        help="specify which custom tools to use",
    )

    parser.add_argument(
        "--mcp_tools",
        nargs="*",
        default=[],
        help="specify which mcp tools to use, "
        f"available: {list(BaseAgent.mcp_clients.keys())}",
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
