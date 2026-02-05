from agent.clippy import ClippyTools
from agent.compile import CompileTools
from agent.editor import EditorTools
from agent.git_ops import GitTools
from agent.tests import TestsTools
from agent.utils import getLogger

logger = getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert in analyzing Rust code and improving its idiomaticity.
The Clippy tool is responsible for providing the necessary lints that need
to be resolved. Your role is to try to resolve as many clippy lints as
possible by rewriting only the necessary parts of the source code."""


TOOL_USAGE_PROMPT_TEMPLATE = """\
<tool_usage>
You are given a series of tools, which you need to use for your repair.
You can call them as many times as you want. Specific notes about the tools follow:

{tool_prompts}

</tool_usage>"""

INSTRUCTION_PROMPT_TEMPLATE = """\
<instructions>
The current working directory contains a Rust project that doesn't
conform to clippy lints. The source code files that need to be changed
are located in the `src` directory. You need to resolve all the
lints that clippy provides, thus improving the idiomaticity of the
Rust code. You should not stop until all lints and errors are resolved.
</instructions>

{tool_usage_prompt}

<instructions>
Start using the tools to resolve the clippy lints and rustc errors.
You **MUST NOT** modify the code in any other way you are not instructed to.
</instructions>"""


custom_tool_prompts = {
    "refresh_compile_lints": CompileTools.refresh_compile_lints_prompt,
    "view_compile_lints": CompileTools.view_compile_lints_prompt,
    "refresh_clippy_lints": ClippyTools.refresh_clippy_lints_prompt,
    "view_clippy_lints": ClippyTools.view_clippy_lints_prompt,
    "run_tests": TestsTools.run_tests_prompt,
    "git_tools": GitTools.git_tools_prompt,
    "editor": EditorTools.editor_prompt,
}


def create_tool_usage_prompt(tool_names: list[str]):
    if not tool_names:
        return ""

    tool_prompts = ""
    for name in tool_names:
        if name not in custom_tool_prompts:
            logger.warning(f"No prompt found for: {name}")
        else:
            tool_prompts += f"\n{custom_tool_prompts[name]}\n"

    if not tool_prompts:
        return ""

    return TOOL_USAGE_PROMPT_TEMPLATE.format(tool_prompts=tool_prompts)


def create_instructions_prompt(tool_names: list[str]):
    tool_usage_prompt = create_tool_usage_prompt(tool_names)
    return INSTRUCTION_PROMPT_TEMPLATE.format(tool_usage_prompt=tool_usage_prompt)
