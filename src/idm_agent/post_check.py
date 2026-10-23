import json
from pathlib import Path
from typing import Any

from idm_agent.git_ops import Git
from idm_agent.representation import ToolResult
from idm_agent.utils import getLogger

logger = getLogger(__name__)


def commit_changes(git: Git, target: str):
    msg = git.git_status()
    if msg != "":
        logger.info("Committing changes...")
        logger.info(f"Status:\n{msg}")
        git.git_add(["."])
        files = ", ".join([fstr.strip().split(" ")[-1] for fstr in msg.splitlines()])
        commit_msg = f"Add changes for {target}\nFiles modified: {files}"
        msg = git.git_commit(commit_msg)
        logger.info(f"{commit_msg}\n{msg}")


def revert_changes(git: Git):
    logger.warning("Reverting changes...")
    msg = git.git_status()
    logger.info(f"Status before:\n{msg}")

    msg = git.git_restore_staged(["."])
    logger.info(f"Restoring staged changes:\n{msg}")

    msg = git.git_restore_unstaged(["."])
    logger.info(f"Restoring unstaged changes:\n{msg}")

    msg = git.git_status()
    logger.info(f"Status after:\n{msg}")


def status_check(
    git: Git,
    stage_participants: dict,
    model_id: str,
    status_json: Path,
    filter_keys: list[str],
    use_fix: bool,
    baseline_results: dict[str, ToolResult],
) -> dict:
    # Baseline results are captured at task pull time for a consistent snapshot.
    def check(
        kind: str,
        filter_keys: list[str],
        initial_result: ToolResult | None,
        res_common: ToolResult,
        err: str,
    ) -> bool:
        if err:
            logger.critical(f"Error during final {kind}: {err}")
            return False

        res_common = res_common.filter(filter_keys)
        logger.info(f"{kind}:\n{res_common.format_readable('file_count')}")

        if initial_result:
            initial_result = initial_result.filter(filter_keys)

        is_success = res_common.is_successful(initial_result)
        status_str = "Successful" if is_success else "Unsuccessful"

        logger.info(f"{status_str} final {kind}")
        return is_success

    status_dct = {
        "model_id": model_id,
        "success": False,
    }

    for name, participant in stage_participants.items():
        result, err = participant.check(use_fix=use_fix)

        status_dct[participant.result_key] = check(
            kind=name,
            filter_keys=filter_keys,
            initial_result=baseline_results.get(name),
            res_common=result,
            err=err,
        )

    enabled_keys = [p.result_key for p in stage_participants.values()]
    success = all(status_dct.get(key, False) for key in enabled_keys)
    status_dct["success"] = success

    if not success:
        revert_changes(git)
    else:
        commit_changes(git, "::".join(filter_keys))

    with status_json.open("wt") as fp:
        fp.write(json.dumps(status_dct) + "\n")
        logger.info(f"Status stored in {status_json}")

    logger.info(f"status_dct:\n{json.dumps(status_dct, indent=2)}")
    return status_dct


def post_check_and_update(
    git: Git,
    stage_participants: dict,
    model_id: str,
    tracker: Any,
    status_json: Path,
    filter_keys: list[str],
    use_fix: bool,
    baseline_results: dict[str, ToolResult],
) -> bool:
    status_dct = status_check(
        git=git,
        stage_participants=stage_participants,
        model_id=model_id,
        status_json=status_json,
        filter_keys=filter_keys,
        use_fix=use_fix,
        baseline_results=baseline_results,
    )
    success = status_dct["success"]

    if success:
        for name in stage_participants:
            if name in tracker.current_results:
                result = tracker.current_results[name]
                participant = stage_participants[name]
                participant.post_process(result)

    return success
