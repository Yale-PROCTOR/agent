"""The proctor pipeline stage entry point.

The work itself is `idm_agent.runner.execute`.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from idm_agent.envelope import StageInput, StageOutput
from idm_agent.runner import LOG_NAME, STAGE_ID, artifacts_dir_for, execute, failure
from idm_agent.utils import getLogger

logger = getLogger(__name__)

OUTPUT_COPY_NAME = "stage_output.json"
"""The outcome, left in the artifacts directory next to the evidence."""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="idm-stage",
        description="Run the idiomaticity agent as a proctor pipeline stage.",
    )
    parser.add_argument("--input", required=True, type=Path, help="stage_input.json")
    parser.add_argument("--output", required=True, type=Path, help="stage_output.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return run_stage(args.input, args.output)


def run_stage(input_path: Path, output_path: Path) -> int:
    # the run changes the working directory, so pin the paths down first
    input_path = input_path.resolve()
    output_path = output_path.resolve()

    output, artifacts = _run(input_path)

    output.write(output_path)
    if artifacts is not None:
        output.write(artifacts / OUTPUT_COPY_NAME)

    return 1 if output.status == "failure" else 0


def _run(input_path: Path) -> tuple[StageOutput, Path | None]:
    try:
        stage_input = StageInput.read(input_path)
    except Exception as error:
        return failure(STAGE_ID, str(error)), None

    artifacts = artifacts_dir_for(stage_input)
    if artifacts is None:
        return _execute(stage_input), None

    with redirect_streams(artifacts / LOG_NAME):
        return _execute(stage_input), artifacts


def _execute(stage_input: StageInput) -> StageOutput:
    try:
        return execute(stage_input)
    except Exception as error:
        logger.exception("the stage failed")
        return failure(stage_input.stage_id, f"{type(error).__name__}: {error}")


@contextmanager
def redirect_streams(path: Path) -> Iterator[None]:
    """Point this process's stdout and stderr at `path` until the block ends.

    Both levels are redirected because neither covers the other: duplicating the
    descriptors catches writes that bypass Python's stream objects, such as the
    ones of child processes, and rebinding `sys.stdout` catches writers holding
    a stream that is not backed by descriptor 1 or 2.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    sys.stdout.flush()
    sys.stderr.flush()
    saved_fds = os.dup(1), os.dup(2)
    saved_streams = sys.stdout, sys.stderr

    with path.open("a", encoding="utf-8", buffering=1) as sink:
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            sys.stdout = sys.stderr = sink
            yield
        finally:
            sys.stdout, sys.stderr = saved_streams
            sink.flush()
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            os.close(saved_fds[0])
            os.close(saved_fds[1])


if __name__ == "__main__":
    raise SystemExit(main())
