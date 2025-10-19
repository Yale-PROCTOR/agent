from openai_agent import OpenAIAgent
from contextlib import ExitStack
from agent import BaseAgent
from utils import getLogger
from pathlib import Path
from time import time
from os import getenv
import argparse

logger = getLogger(__name__)


def translate(
    project_dir: Path,
    res_dir: Path,
    agent: BaseAgent,
    custom_tools: list[str],
    mcp_tools: list[str],
):
    project_id = project_dir.name
    project_source_dir = project_dir / "project"

    project_translation = res_dir / "translation"
    project_translation.mkdir(parents=True, exist_ok=True)

    llm_out = project_translation / "llm_response.txt"

    available_tools = {}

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

    prompt = agent.create_prompt_from_project_dir(
        project_source_dir,
        custom_tool_names,
    )

    logger.info(f"Starting {project_id}")
    try:
        st = time()

        with ExitStack() as stack:
            for mcp_client in mcp_clients:
                stack.enter_context(mcp_client)
                mcp_tools = mcp_client.list_tools_sync()
                tools.extend(mcp_tools)

            response = agent.query(prompt, tools)

        logger.info(response.to_string(with_trace=False))

        took_time = time() - st
        logger.info(f"Took time: {took_time:.2f}s")

        with open(llm_out, "w") as fd:
            fd.write(f"{response.to_string()}\n\n")
            fd.write(f"Took time: {took_time:.2f}s\n")

    except Exception as e:
        logger.error(f"Exception found evaluating {project_id}", exc_info=e)

    finally:
        logger.info(f"Ending {project_id}")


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
        default="./results",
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
        default=list(BaseAgent.mcp_clients.keys()),
        help="specify which mcp tools to use",
    )

    return parser


def get_agent_from_args(args):
    agent_type = args.agent_type

    if agent_type == "openai":
        if not args.api_key:
            args.api_key = getenv("OPENAI_API_KEY", None)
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

    res_dir = args.res_dir
    res_dir.mkdir(parents=True, exist_ok=True)

    custom_tools = args.custom_tools
    mcp_tools = args.mcp_tools

    st = time()

    translate(project_dir, res_dir, agent, custom_tools, mcp_tools)

    logger.info(f"Total Time: {time() - st:.2f}s")
