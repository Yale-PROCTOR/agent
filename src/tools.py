from os import environ

from strands.tools import tool

from clippy import format, run_clippy
from editor import editor
from utils import getLogger

logger = getLogger(__name__)


def create_clippy_tool(
    lint_to_group_dct: dict,
    timeout: int,
):
    @tool
    def clippy_tool() -> tuple[str, str]:
        """
        Run clippy on the current Rust project.

        Use this tool to check for remaining lints and compilation errors.

        By default, clippy uses the Rust compiler to compile the project,
        which means that rustc errors are included in the output as well.

        Returns:
            A tuple of two strings:
                1) A string with all the rustc error messages and clippy lints.
                The messages are numbered and tagged in the following format:
                    - for rustc:  [rustc][level][code]
                    - for clippy: [clippy][group][lint]
                They also contain the specific file and lines that you can
                use to focus on the specific code fragments.

                2) An optional error message indicating that the clippy
                invocation went wrong. If it is present, it provides useful
                information about the error.
        """
        dct, err = run_clippy(lint_to_group_dct, timeout)
        return format(dct), err

    return clippy_tool


def create_editor_tool():
    environ["BYPASS_TOOL_CONSENT"] = "true"
    return editor


if __name__ == "__main__":
    from os import chdir
    from sys import argv

    source_dir = argv[1]
    chdir(source_dir)
    print(editor(command="view", path="src/main.rs", view_range=[10, 20]))
    print(editor(command="view", path="src/none.rs", view_range=[0, 5]))
    print(editor(command="view", path="Cargo.toml"))
