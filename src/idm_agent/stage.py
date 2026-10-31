"""The proctor pipeline stage entry point.

The work itself is `idm_agent.runner.execute`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from idm_agent.envelope import StageInput, StageOutput
from idm_agent.runner import LOG_NAME, STAGE_ID, artifacts_dir_for, execute, failure
from idm_agent.utils import getLogger, redirect_streams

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


if __name__ == "__main__":
    raise SystemExit(main())
