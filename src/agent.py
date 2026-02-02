from typing import Self

from mcp import StdioServerParameters, stdio_client
from strands.agent import AgentResult
from strands.telemetry import EventLoopMetrics, metrics_to_string
from strands.tools.mcp import MCPClient

from utils import getLogger

logger = getLogger(__name__)


class AgentResponse:
    def __init__(
        self,
        agent_result: AgentResult,
        session_messages: list[dict],
        agent_name: str = "Agent",
    ):
        self.agent_name = agent_name

        self.stop_reason = str(agent_result.stop_reason)
        self.metrics = agent_result.metrics
        self.tool_use_ids_names = {}

        self.trace = ""
        self.user_trace = ""
        self.assistant_trace = ""

        for message in session_messages:
            role = message.get("role", "No role")

            start_sep, end_sep = self._get_separators(role)
            formatted_msg = self._format_message(message)

            formatted_msg_with_seps = f"{start_sep}\n\n{formatted_msg}\n\n{end_sep}"

            self.trace += f"{formatted_msg_with_seps}\n\n"
            if role == "user":
                self.user_trace += f"{formatted_msg}\n\n"
            elif role == "assistant":
                self.assistant_trace += f"{formatted_msg}\n\n"
            else:
                logger.warning(f"Found message with different role: {message}")

    @staticmethod
    def create_partial_response(
        content: str = "-",
        partial_session_messages: list[dict] = None,
        partial_metrics: dict = None,
        agent_name: str = "Agent",
    ) -> Self:
        message = {
            "content": [{"text": f"No response received: {content}"}],
            "role": "user",
        }
        session_messages = partial_session_messages or [message]
        metrics = partial_metrics or EventLoopMetrics()

        return AgentResponse(
            agent_result=AgentResult(
                stop_reason="end_turn",
                message=session_messages[-1],
                metrics=metrics,
                state=None,
            ),
            session_messages=session_messages,
            agent_name=agent_name,
        )

    def _get_separators(
        self,
        title: str,
        sep: str = "=",
        max_sep_len: int = 100,
    ) -> tuple[str, str]:
        start_pre = f"{10 * sep} {title}: start "
        start_post = (max_sep_len - len(start_pre)) * sep
        start_sep = start_pre + start_post

        end_pre = f"{10 * sep} {title}: end "
        end_post = (max_sep_len - len(end_pre)) * sep
        end_sep = end_pre + end_post

        return start_sep, end_sep

    def _format_message(self, message: dict) -> str:
        try:
            return "\n\n".join(
                map(self._format_message_content_dct, message["content"])
            )

        except Exception as e:
            msg = f"Error formatting message:\n {message}\n {e}"
            logger.error(msg)
            return msg

    def _format_message_content_dct(
        self,
        content_dct: dict,
        indent=4,
        unicode_escape=False,
    ) -> str:
        if "text" in content_dct:
            text = content_dct["text"]
            if unicode_escape:
                text = text.encode().decode("unicode-escape")
            return text

        elif "toolUse" in content_dct:
            prefix = indent * " "
            name = content_dct["toolUse"]["name"]
            input_dct = content_dct["toolUse"]["input"]

            toolUseId = content_dct["toolUse"]["toolUseId"]
            self.tool_use_ids_names[toolUseId] = name

            msg = f"Tool Use `{name}` with args:"
            for arg, val in input_dct.items():
                msg += f"\n{prefix}{arg}: {val}"

            return msg

        elif "toolResult" in content_dct:
            prefix = indent * " "
            toolUseId = content_dct["toolResult"]["toolUseId"]
            name = self.tool_use_ids_names.get(toolUseId, "???")
            status = content_dct["toolResult"]["status"]
            content_dcts = content_dct["toolResult"]["content"]
            unicode_escape = name in [
                "refresh_compile_lints",
                "view_compile_lints",
                "refresh_clippy_lints",
                "view_clippy_lints",
                "refresh_tests",
            ]

            msg = f"Tool Result `{name}`:"
            msg += f"\n{prefix}status: {status}"
            msg += f"\n{prefix}content:"
            for inner_dct in content_dcts:
                inner_content = self._format_message_content_dct(
                    content_dct=inner_dct,
                    indent=2 * indent,
                    unicode_escape=unicode_escape,
                )

                msg += f"\n{prefix}{prefix}{inner_content}"

            return msg

        elif "reasoningContent" in content_dct:
            start_sep, end_sep = self._get_separators(
                title="thinking",
                sep="-",
            )
            content = content_dct["reasoningContent"]["reasoningText"]["text"]
            return f"{start_sep}\n\n{content}\n\n{end_sep}"

        else:
            start_sep, end_sep = self._get_separators(
                title="unformatted",
                sep="-",
            )
            return f"{start_sep}\n\n{content_dct}\n\n{end_sep}"

    def to_string(self, with_trace: bool = True):
        metrics_str = metrics_to_string(self.metrics)
        trace_str = self.trace if with_trace else "... redacted ..."

        return (
            f"{self.agent_name} Response:\n\n"
            f"===Stop Reason===\n{self.stop_reason}\n\n"
            f"===Metrics===\n{metrics_str}\n\n"
            f"===Trace===\n{trace_str}\n\n"
        )

    def get_trace(self) -> str:
        return self.trace

    def get_user_trace(self) -> str:
        return self.user_trace

    def get_assistant_trace(self) -> str:
        return self.assistant_trace

    def get_stop_reason(self) -> str:
        return self.stop_reason

    def get_metrics(self) -> dict:
        return self.metrics


class BaseAgent:
    mcp_clients = {
        "sequential_thinking": MCPClient(
            lambda: stdio_client(
                StdioServerParameters(
                    command="npx",
                    args=[
                        "-y",
                        "@modelcontextprotocol/server-sequential-thinking",
                    ],
                )
            )
        )
    }

    _system_prompt = """\
You are an expert in analyzing Rust code and improving its idiomaticity.
The Clippy tool is responsible for providing the necessary lints that need
to be resolved. Your role is to try to resolve as many clippy lints as
possible by rewriting only the necessary parts of the source code."""

    # include indenting
    custom_tool_prompts = {
        "refresh_compile_lints": (
            """\
    - Use the `refresh_compile_lints` tool in order to find the remaining rustc warnings
    and errors that need to be resolved. The goal is to resolve all of them.

    - Most times, the rustc issues are the same reported using the clippy tools,
    because they both use `rustc` internally. Thus, there is no need to use the
    `refresh_compile_lints` excessively.

    - However, it is important in the end always to invoke the `compile_tool` one
    last time, in order to verify that there are no other errors left.
    """
        ),
        "view_compile_lints": (
            """\
    - Use the `view_compile_lints` tool to focus on specific category and see the
    actual warnings and errors.

    - Use the `offset` and `count` parameters to explore as many as possible.

    - Pay attention to the possible rustc error messages that might arise due
    to the proposed changes. The final code should be compiled successfully.

    - Use these only for the elements in `refresh_compile_lints`, not for the
    ones in `refresh_clippy_lints`.
    """
        ),
        "refresh_clippy_lints": (
            """\
    - Use the `refresh_clippy_lints` tool in order to find the remaining lints that
    need to be resolved. The goal is to resolve all of them.

    - In the end, always invoke the `refresh_clippy_lints` one last time, in order
    to verify that there are no other errors or lints left to be resolved.
    This tool is **always right**, and you **must** follow its output. If it finds
    lints and errors, then these exist and should be resolved.
    """
        ),
        "view_clippy_lints": (
            """\
    - Use the `view_clippy_lints` tool to focus on specific category and see the
    actual lints.

    - Use the `offset` and `count` parameters to explore as many lints as possible.

    - Pay attention to the possible rustc error messages
    that might arise due to the proposed changes. The final code should
    be compiled successfully.

    - Use these only for the elements in `refresh_clippy_lints`, not for the
    ones in `refresh_compile_lints`.
    """
        ),
        "run_tests": (
            """\
    - Use the `run_tests` tool in the beginning in order to check if there are
    any incorrect test cases. If there are, then you do not have to
    resolve them, because they are inherent to the initial project state.

    - Use the `run_tests` in order to check that the end-to-end
    tests pass. In case you make a change that breaks an already passing test,
    then refine your changes until the test succeeds.

    - In the end, always invoke the `run_tests` one last time, in order
    to verify that there are no additional failing tests."""
        ),
        "editor": (
            """\
    - Use the `editor` tool to make the appropriate changes in the
    source code files. The files that need change are in the `src` directory.

    - Since the current working directory contains the project, the path
    arguments to the `editor` should start with nothing or `./`.
    For example use either `src/main.rs` or `./src/main.rs`. Do not use a
    leading `/`, because it changes the project directory.

    - Use the file and line numbers included in the clippy errors and lints.
    For example if you see: `--> src/main.rs 42:17`, this means that the
    lint refers to file `src/main.rs` at line `42` and column `17`.
    Additionally, notice the code snippets that are provided, since these
    provide more information about the surrounding context of the lint.
    Use these instead of making redundant calls to the `editor` to view
    the same snippets or find the line number of specific content.

    - To add missing safety documentation use only the `insert_fun_doc` command.
    Given the function signature and the doc comment, it will automatically insert
    the doc comment saving you time and effort.

    - If one of your changes introduce any unexpected errors or lints,
    you **should use** the `undo_edit` command to undo the last change
    you made, instead of trying to fix that. Be careful, however, because
    the `undo_edit` command undoes only your last change and not any past change.
    """
        ),
    }

    def __init__(
        self,
        model_id: str,
        base_url: str,
        api_key: str,
        name: str,
    ):
        self.model_id = model_id
        self.base_url = base_url
        self.api_key = api_key
        self.name = name

        logger.info(f"Initializing {self.name}: {self.model_id} @ {self.base_url}")

    def prompt_from_tool_names(self, tool_names):
        if not tool_names:
            return ""

        available_tools = list(self.custom_tool_prompts.keys())
        tool_prompts = ""

        for name in tool_names:
            if name not in available_tools:
                logger.warning(f"Provided unavailable tool: {name}")
            else:
                tool_prompts += f"{self.custom_tool_prompts[name]}\n"

        if not tool_prompts:
            return ""

        return f"""\
<tool_usage>
You are given a series of tools, which you can use to aid
your repair. You can call them as many times as you want.
Perform the repair according to the following instructions:
{tool_prompts}
</tool_usage>"""

    def create_prompt(
        self,
        custom_tool_names: list[str],
    ):
        # whole prompt
        return f"""\
<instructions>
The current working directory contains a Rust project that doesn't
conform to clippy lints. The source code files that need to be changed
are located in the `src` directory. You need to resolve all the
lints that clippy provides, thus improving the idiomaticity of the
Rust code. You should not stop until all lints and errors are resolved.
</instructions>

{self.prompt_from_tool_names(custom_tool_names)}

<instructions>
Start using the tools to resolve the clippy lints and rustc errors.
You **MUST NOT** modify the code in any other way you are not instructed to.
</instructions>"""

    def query(
        self,
        prompt: str,
        tools: list = None,
        timeout_sec: float = None,
        *kwargs,
    ) -> AgentResponse:
        return AgentResponse.create_partial_response()
