from __future__ import annotations

from agent.representation import FILTER_KEY_OPT, CargoResult, CargoResultItemLint
from agent.task_identity import build_group_signature
from agent.task_pool import SOURCE_NAME, TASK_MODE, TaskKey, TranslateTask


def get_filter_keys(
    item: CargoResultItemLint,
    mode: TASK_MODE,
    opts: list[FILTER_KEY_OPT],
) -> list[str]:
    if mode == "auto_mappl":
        return ["machine_applicable"]
    return CargoResult.filter_keys_from_opts(item, opts)


def build_task_for_item(
    *,
    source: SOURCE_NAME,
    item: CargoResultItemLint,
    mode: TASK_MODE,
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
    group_attempts: dict[TaskKey, int],
) -> TranslateTask:
    filter_keys = get_filter_keys(item, mode, filter_key_opts)
    group_signature = build_group_signature(filter_keys)
    key: TaskKey = (mode, group_signature, generation)
    attempt = group_attempts.get(key, 0) + 1

    return TranslateTask(
        source=source,
        mode=mode,
        item=item,
        filter_keys=filter_keys,
        group_signature=group_signature,
        attempt=attempt,
        generation=generation,
    )


def build_tasks_from_result(
    *,
    source: SOURCE_NAME,
    source_result: CargoResult,
    mode: TASK_MODE,
    generation: int,
    filter_key_opts: list[FILTER_KEY_OPT],
    group_attempts: dict[TaskKey, int],
) -> list[TranslateTask]:
    tasks: list[TranslateTask] = []
    for item in source_result.res_data_lint:
        if mode == "auto_mappl" and not item.machine_applicable:
            continue

        tasks.append(
            build_task_for_item(
                source=source,
                item=item,
                mode=mode,
                generation=generation,
                filter_key_opts=filter_key_opts,
                group_attempts=group_attempts,
            )
        )

    return tasks
