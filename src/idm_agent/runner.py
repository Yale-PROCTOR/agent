"""Running one idiomaticity pass as a proctor pipeline stage.

`execute` takes the stage envelope, copies the input project to the output
destination, lets `Translate` improve the copy and describes the outcome as the
output envelope. The inputs are never touched.
"""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from git import Repo

from idm_agent import translate
from idm_agent.compile import Compile
from idm_agent.config import RunConfig
from idm_agent.engine import get_local_engine
from idm_agent.envelope import (
    ContractError,
    ModelInfo,
    OutputDestinations,
    PromptUse,
    StageInput,
    StageOutput,
    UsageSummary,
)
from idm_agent.representation import ImmutableTestsResult
from idm_agent.result import RunResult, Usage
from idm_agent.testinfra import Testinfra
from idm_agent.utils import empty_directory, getLogger

logger = getLogger(__name__)

STAGE_ID = "idiomaticity"
STAGE_VERSION = "0.1.0"

LOG_NAME = "idiomaticity.log"
ENGINE_LOGS_DIR = "engine_logs"

# The prompts live in idm_agent.prompts; bump the version when their text changes.
PROMPTS = (
    PromptUse(id="system", version=1),
    PromptUse(id="instructions", version=1),
    PromptUse(id="conflict_resolution", version=1),
)

GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "idiomaticity-agent",
    "GIT_AUTHOR_EMAIL": "idiomaticity@proctor.local",
    "GIT_COMMITTER_NAME": "idiomaticity-agent",
    "GIT_COMMITTER_EMAIL": "idiomaticity@proctor.local",
}

LEFTOVER_BRANCH_PREFIX = "br-"
ERROR_TAIL_CHARS = 2000


@dataclass(frozen=True)
class Prepared:
    """What the input project had, so that the run leaves only its own traces."""

    had_git: bool
    gitignore: bytes | None


def failure(stage_id: str, error: str) -> StageOutput:
    """A run that could not finish. The reason is all the caller gets."""
    return StageOutput(
        status="failure",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        error=error,
    )


def artifacts_dir_for(stage_input: StageInput) -> Path | None:
    """Where the run writes what explains it, never inside the delivered project."""
    if stage_input.outputs.artifacts_dir is not None:
        return stage_input.outputs.artifacts_dir

    destination = stage_input.outputs.rust_project
    return None if destination is None else destination.parent / "artifacts"


def work_dir_for(stage_input: StageInput) -> Path:
    """Where temporary work, compiles, and git worktrees take place."""
    if stage_input.framework.workdir is not None:
        return stage_input.framework.workdir

    destination = stage_input.outputs.rust_project
    if destination is not None:
        if destination.parent.name == "out":
            return destination.parent.parent / "work"
        return destination.parent / "work"

    return Path("work")


def build_stage_config(stage_input: StageInput) -> RunConfig:
    """Describe the run the envelope is asking for.

    The model comes from the stage config only: `framework.llm` describes the
    pipeline's own default, which is not an OpenAI compatible endpoint.
    """
    destination = stage_input.outputs.rust_project
    if stage_input.inputs.rust_project is None:
        raise ContractError("inputs.rust_project is required by this stage")
    if destination is None:
        raise ContractError("outputs.rust_project is required by this stage")

    raw: dict[str, Any] = dict(stage_input.config)
    if "model" in raw and "model_id" not in raw:
        raw["model_id"] = raw.pop("model")

    work_dir = work_dir_for(stage_input)
    raw["project_dir"] = work_dir / "rust"
    raw["res_dir"] = artifacts_dir_for(stage_input)
    raw["workdir"] = work_dir

    return RunConfig.model_validate(raw)


def prepare_output(source: Path, destination: Path) -> Prepared:
    """Copy `source` to `destination`, which must not hold anything yet."""
    if destination.exists() and any(destination.iterdir()):
        raise ContractError(f"{destination} is not empty")

    gitignore = source / ".gitignore"
    prepared = Prepared(
        had_git=(source / ".git").exists(),
        gitignore=gitignore.read_bytes() if gitignore.is_file() else None,
    )

    def skip_build_output(directory: str, names: list[str]) -> list[str]:
        return ["target"] if Path(directory) == source and "target" in names else []

    shutil.copytree(
        source,
        destination,
        ignore=skip_build_output,
        symlinks=True,
        dirs_exist_ok=True,
    )
    return prepared


def finalize_output(project: Path, prepared: Prepared) -> None:
    """Remove what the run added to the delivered project, whatever its outcome."""
    shutil.rmtree(project / "target", ignore_errors=True)

    if prepared.had_git:
        _drop_leftover_worktrees(project)
        return

    shutil.rmtree(project / ".git", ignore_errors=True)
    gitignore = project / ".gitignore"
    if prepared.gitignore is None:
        gitignore.unlink(missing_ok=True)
    else:
        gitignore.write_bytes(prepared.gitignore)


def _drop_leftover_worktrees(project: Path) -> None:
    """Remove the worktrees and branches of tasks that did not clean up."""
    try:
        repo = Repo(project)

        for line in repo.git.worktree(["list", "--porcelain"]).splitlines():
            if not line.startswith("worktree "):
                continue
            path = Path(line.removeprefix("worktree "))
            if path.resolve() != project.resolve():
                repo.git.worktree(["remove", "--force", str(path)])
        repo.git.worktree(["prune"])

        active = None if repo.head.is_detached else repo.active_branch.name
        for head in repo.heads:
            if head.name.startswith(LEFTOVER_BRANCH_PREFIX) and head.name != active:
                repo.git.branch(["-D", head.name])

    except Exception as e:
        logger.warning(f"Could not remove the leftover worktrees: {e}")


def ensure_git_identity() -> None:
    """Commits need an identity, which a container does not have."""
    for name, value in GIT_IDENTITY.items():
        os.environ.setdefault(name, value)


def deliver_output(work_project: Path, destination: Path, prepared: Prepared) -> None:
    """Clean the work project and copy the finalized version to destination."""
    finalize_output(work_project, prepared)

    def skip_build_output(directory: str, names: list[str]) -> list[str]:
        ignored = set()
        if Path(directory) == work_project and "target" in names:
            ignored.add("target")
        for cache in (".venv", "__pycache__"):
            if cache in names:
                ignored.add(cache)
        return list(ignored)

    shutil.copytree(
        work_project,
        destination,
        ignore=skip_build_output,
        symlinks=True,
        dirs_exist_ok=True,
    )


def execute(stage_input: StageInput) -> StageOutput:
    """Run the stage and describe what happened.

    Every path ends in an envelope; a stack trace and no envelope would be a
    contract violation.
    """
    stage_id = stage_input.stage_id

    try:
        config = build_stage_config(stage_input)
        assert stage_input.inputs.rust_project is not None
        assert stage_input.outputs.rust_project is not None
        destination = stage_input.outputs.rust_project
        if destination.exists() and any(destination.iterdir()):
            raise ContractError(f"{destination} is not empty")
        prepared = prepare_output(stage_input.inputs.rust_project, config.project_dir)
    except Exception as error:
        return failure(stage_id, str(error))

    original_cwd = Path.cwd()
    engine = None

    try:
        ensure_git_identity()

        run_config = config
        if config.agent_host == "local_openai":
            engine = get_local_engine(config, log_dir=config.res_dir / ENGINE_LOGS_DIR)
            if engine is None:
                return failure(
                    stage_id, f"the local {config.engine} engine did not start"
                )

            run_config = config.model_copy(
                update={
                    "model_id": f"hosted_vllm/{config.model_id}",
                    "base_url": engine.base_url,
                    "api_key": "none",
                }
            )

        result = translate.run(run_config)
        if result.error:
            return failure(stage_id, result.error)

        build_error = _check_build(config)
        if build_error:
            return failure(
                stage_id,
                f"the output project does not build: {build_error[-ERROR_TAIL_CHARS:]}",
            )

        tests, tests_error = _run_tests(config)
        deliver_output(config.project_dir, destination, prepared)
        return _success(stage_id, config, result, tests, tests_error, destination)

    except Exception as error:
        logger.exception("the run failed")
        return failure(stage_id, f"{type(error).__name__}: {error}")

    finally:
        os.chdir(original_cwd)
        if engine is not None:
            engine.stop()
        if config.workdir is not None:
            preserve = [p for p in (config.res_dir, destination) if p is not None]
            empty_directory(config.workdir, preserve=preserve)


def _check_build(config: RunConfig) -> str:
    """The error of building the delivered project, empty when it builds."""
    compile = Compile(not config.cargo_debug, config.tool_timeout)
    _, error = compile.run_compile(cwd=config.project_dir)
    return error


def _run_tests(config: RunConfig) -> tuple[ImmutableTestsResult | None, str]:
    if "testinfra" in config.disable_participants:
        return None, ""

    oracle = Testinfra(config.tool_timeout, config.test_vectors, config.testinfra_root)
    return oracle.run_tests(cwd=config.project_dir)


def _success(
    stage_id: str,
    config: RunConfig,
    result: RunResult,
    tests: ImmutableTestsResult | None,
    tests_error: str,
    destination: Path | None = None,
) -> StageOutput:
    """A completed run, whatever it managed to fix.

    The tests are reported, not gated on: they are checked against the input's
    own baseline after every fix, and the input may already fail some.
    """
    metrics: dict[str, Any] = {
        "changed": result.changed,
        "early_exit": result.early_exit,
        "build_ok": True,
        "initial_lints": result.initial_lints,
        "final_lints": result.final_lints,
    }
    metrics.update({f"lints_{k}": v for k, v in result.lints.items()})
    metrics.update({f"tasks_{k}": v for k, v in result.tasks.items()})

    metadata: dict[str, Any] = {}
    if tests is not None:
        data = tests.res_data
        metrics.update(
            {
                "tests_total": data.tests,
                "tests_failures": data.failures,
                "tests_errors": data.errors,
                "tests_ok": not tests_error
                and data.tests > 0
                and tests.is_successful(),
            }
        )
        if tests_error:
            metadata["tests_error"] = tests_error
        if data.warnings:
            metadata["tests_warnings"] = data.warnings

    local = config.agent_host == "local_openai"
    log = config.res_dir / LOG_NAME

    return StageOutput(
        status="success",
        stage_id=stage_id,
        stage_version=STAGE_VERSION,
        outputs=OutputDestinations(
            rust_project=destination or config.project_dir,
            artifacts_dir=config.res_dir,
        ),
        config_used=config.model_dump(
            mode="json", exclude={"api_key", "project_dir", "res_dir"}
        ),
        models=(
            ModelInfo(
                provider=config.engine if local else "openai-compatible",
                model=config.model_id,
            ),
        ),
        usage=_usage_summary(result.usage),
        prompts=PROMPTS,
        metrics=metrics,
        logs=(LOG_NAME,) if log.exists() else (),
        metadata=metadata,
    )


def _usage_summary(usage: Usage) -> UsageSummary | None:
    """No LLM call means no usage to report; an unpriced call has an unknown cost."""
    if usage.calls == 0:
        return None

    return UsageSummary(
        calls=usage.calls,
        input_tokens=usage.input_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        output_tokens=usage.output_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        cost_usd=usage.cost_usd if usage.cost_entries else None,
    )
