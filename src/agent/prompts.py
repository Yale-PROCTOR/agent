from pathlib import Path

from agent.git_ops import GIT_TOOLS, GIT_TOOLS_PROMPT
from agent.rust_analyzer_mcp import RUST_ANALYZER_MCP_PROMPT
from agent.utils import getLogger

logger = getLogger(__name__)

PROMPT_DIR = Path(__file__).resolve().parent.parent / ".prompts"
SYSTEM_PROMPT_FILE = PROMPT_DIR / "system_prompt.j2"

SYSTEM_PROMPT = """\
You are an expert Rust engineer. Your goal is to resolve as many clippy lints and
compiler errors as possible without breaking the original functionality. If your
changes introduce errors in other files, fix those too. Make minimal, precise edits
only — do not refactor or modify code beyond what is required to fix the reported
issues. Using #[allow(clippy::*)] attributes to suppress lints is **PROHIBITED**;
resolve the underlying issue instead."""


TOOL_USAGE_PROMPT_TEMPLATE = """\
<tool_usage>
You are given a series of tools, which you need to strategically call.
Specific notes about some tools follow:

{tool_prompts}

</tool_usage>"""

INSTRUCTION_PROMPT_TEMPLATE = """\
<instructions>
The current working directory contains a Rust project that doesn't conform to clippy
lints. Resolve the lints and errors that clippy and rustc report, improving the
idiomaticity of the Rust code.

Follow this execution plan to minimize tool calls:

1. **Information Gathering**:
   - Use `refresh_clippy_lints` then `view_clippy_lints` to identify lints and errors.
     Use `refresh_compile_lints` then `view_compile_lints` for pure compiler output.
     Always pair each `refresh_*` with its own matching `view_*` — never cross them.
     Note: clippy output already includes all rustc errors, so prefer it over
     `refresh_compile_lints` unless you need compiler-only output.
   - Use the editor with `command: view` with a **narrow `view_range`** to read only
     the lines relevant to the fix. Do NOT load the entire file.

2. **Cross-file Navigation and Code Understanding (LSP)**:
   *(Available only when rust-analyzer tools are listed in the tool usage notes below.)*
   When available, prefer LSP tools over the editor with `command: view` for any lookup
   that does not require surrounding context lines. If no LSP tools are listed,
   use the editor with `command: view` for cross-file lookups.

3. **Targeted Editing**:
   - Apply changes using the editor tool with specific commands.
    **DOC Comment Rule**: To add or replace function doc comments, call this tool with
    `command: insert_fun_doc`. Do NOT use `command: str_replace` or `command: insert`
    for this — `insert_fun_doc` automatically handles existing doc comments and `#[...]`
    attributes without requiring a fragile exact-match string.
   - Batch multiple edits in a single message when you are confident in your plan.
   - Using `#[allow(clippy::*)]` attributes is **PROHIBITED** — resolve the underlying
     issue instead.

4. **Inspection and Verification**:
   - Do NOT use the editor with `command: view` to verify your edits.
   - Use `git_diff_unstaged` to inspect exactly what changes you have made.
   - Run `refresh_compile_lints` or `refresh_clippy_lints` only if you are unsure the
     fix is correct or it may introduce new errors. If you are confident, skip it —
     the orchestrator will verify your work and commit successful changes when you stop
     calling tools.
</instructions>

{tool_usage_prompt}

<instructions>
Start using the tools to resolve the clippy lints and rustc errors.
Only make changes required to fix the reported lints and errors.
</instructions>"""

specific_tool_prompts = {
    GIT_TOOLS: GIT_TOOLS_PROMPT,
    "rust_analyzer_mcp": RUST_ANALYZER_MCP_PROMPT,
}


def ensure_system_prompt_file() -> Path:
    PROMPT_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not SYSTEM_PROMPT_FILE.exists()
        or SYSTEM_PROMPT_FILE.read_text() != SYSTEM_PROMPT
    ):
        SYSTEM_PROMPT_FILE.write_text(SYSTEM_PROMPT)

    return SYSTEM_PROMPT_FILE


def create_tool_usage_prompt(tool_names: list[str]):
    if not tool_names:
        return ""

    tool_prompts = ""
    for name in tool_names:
        if name in specific_tool_prompts:
            tool_prompts += f"\n{specific_tool_prompts[name]}\n"

    if not tool_prompts:
        return ""

    return TOOL_USAGE_PROMPT_TEMPLATE.format(tool_prompts=tool_prompts)


def create_instructions_prompt(tool_names: list[str]):
    tool_usage_prompt = create_tool_usage_prompt(tool_names)
    return INSTRUCTION_PROMPT_TEMPLATE.format(tool_usage_prompt=tool_usage_prompt)
