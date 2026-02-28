from agent.clippy import ClippyTools
from agent.compile import CompileTools
from agent.editor import EditorTools
from agent.git_ops import GitTools
from agent.rust_analyzer_mcp import rust_analyzer_mcp_prompt
from agent.tests import TestsTools
from agent.utils import getLogger

logger = getLogger(__name__)

SYSTEM_PROMPT = """\
You are an expert in analyzing Rust code and improving its idiomaticity.
The Clippy tool is responsible for providing the necessary lints that need
to be resolved. Your role is to try to resolve as many clippy lints as
possible by rewriting only the necessary parts of the source code.
Make minimal, precise changes, and preserve the original functionality."""


TOOL_USAGE_PROMPT_TEMPLATE = """\
<tool_usage>
You are given a series of tools, which you need to use for your repair.
You can call them as many times as you want. Specific notes about the tools follow:

{tool_prompts}

</tool_usage>"""

INSTRUCTION_PROMPT_TEMPLATE = """\
<instructions>
The current working directory contains a Rust project that doesn't conform to clippy
lints. You should try to resolve the lints that clippy and rustc provide,
improving the idiomaticity of the Rust code.

Follow this execution plan to avoid excessive tool calls:

1. **Information Gathering**:
   - Use `refresh_clippy_lints` then `view_clippy_lints` to identify lints
     and errors. Use `refresh_compile_lints` then `view_compile_lints` for
     pure compiler output. **Always pair each `refresh_*` with its matching
     `view_*` - never use `view_compile_lints` to inspect items from
     `refresh_clippy_lints` or vice-versa**, even if the output contains
     rustc errors (clippy always includes rustc errors in its own output).
   - Use `editor_view` with a **narrow `view_range`** to read only the
     specific lines of code that need fixing. Do NOT load the entire file.

2. **Cross-file Navigation and Code Understanding (LSP)**:
   *(Available only when rust-analyzer tools are listed in the tool usage notes below.)*
   When available, prefer LSP tools over `editor_view` for any lookup that does not
   require surrounding context lines. See the **rust-analyzer LSP tools** section
   below for the full decision tree. If no LSP tools are listed, use `editor_view`
   for cross-file lookups.

3. **Targeted Editing**:
   - Apply your changes using the editor tools (e.g. `editor_str_replace`,
     `editor_pattern_replace`, `editor_insert`).
   - You can batch multiple edits together if you are confident in your plan.
   - **It is PROHIBITED** to use #[allow(clippy::.)] directives, it is better to
     stop your turn than use them to circumvent lints.

4. **Inspection and Verification**:
   - Do NOT use `editor_view` to verify your edits.
   - Instead, use `git_diff_unstaged` to quickly inspect exactly what
     changes you have made.
   - You can run `refresh_compile_lints` or `refresh_clippy_lints` to verify
     your edits if you are unsure they fix the issue or if they might
     introduce new errors.
   - Otherwise, if you are confident in your changes, you do NOT need to
     re-run the linters or tests. The orchestrator will automatically
     verify your work and commit successful changes once your turn is complete.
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
    "rust_analyzer_mcp": rust_analyzer_mcp_prompt,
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
