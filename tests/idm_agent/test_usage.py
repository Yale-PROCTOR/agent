from __future__ import annotations

import json
import multiprocessing
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from openhands.sdk import ConversationStats
from openhands.sdk.llm.utils.metrics import Metrics

from idm_agent import translate
from idm_agent.base_agent import AgentResponse
from idm_agent.config import RunConfig
from idm_agent.representation import CargoResult
from idm_agent.result import RunResult, Usage
from idm_agent.task import TaskTracker
from tests.idm_agent.conftest import DummyAgent
from tests.idm_agent.test_translate import make_item, make_task, make_translate


def make_metrics(
    cost: float,
    *calls: tuple[int, int, int, int],
) -> Metrics:
    """Metrics with one token usage per (prompt, completion, cached, reasoning)."""
    metrics = Metrics(model_name="m")
    metrics.add_cost(cost)
    for idx, (prompt, completion, cached, reasoning) in enumerate(calls):
        metrics.add_token_usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            cache_read_tokens=cached,
            cache_write_tokens=0,
            context_window=0,
            response_id=f"r{idx}",
            reasoning_tokens=reasoning,
        )
    return metrics


def make_stats() -> ConversationStats:
    stats = ConversationStats()
    stats.usage_to_metrics["first"] = make_metrics(
        0.5, (100, 20, 30, 5), (50, 10, 0, 0)
    )
    stats.usage_to_metrics["second"] = make_metrics(0.25, (7, 3, 1, 2))
    return stats


EXPECTED = Usage(
    calls=3,
    input_tokens=157,
    cached_input_tokens=31,
    output_tokens=33,
    reasoning_tokens=7,
    cost_usd=0.75,
    cost_entries=2,
)


def make_response() -> AgentResponse:
    return AgentResponse(events=[], stats=make_stats())


class UsageAgent(DummyAgent):
    def __init__(self) -> None:
        super().__init__()
        self.queries: list[dict[str, Any]] = []

    def query(
        self,
        prompt: str,
        tool_specs: list[tuple[str, dict]] | None = None,
        mcp_config: dict | None = None,
        timeout_sec: float | None = None,
        workspace: str | Path | None = None,
        **kwargs: Any,
    ) -> AgentResponse:
        self.queries.append({"prompt": prompt, "timeout_sec": timeout_sec, **kwargs})
        return make_response()


def test_usage_defaults_to_zero() -> None:
    assert Usage() == Usage(
        calls=0,
        input_tokens=0,
        cached_input_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        cost_usd=0.0,
        cost_entries=0,
    )


def test_usage_add() -> None:
    total = EXPECTED + EXPECTED

    assert total.calls == 6
    assert total.input_tokens == 314
    assert total.cached_input_tokens == 62
    assert total.output_tokens == 66
    assert total.reasoning_tokens == 14
    assert total.cost_usd == pytest.approx(1.5)
    assert total.cost_entries == 4


def test_usage_from_metrics_maps_openhands_fields() -> None:
    combined = make_stats().get_combined_metrics().get()

    assert Usage.from_metrics(combined) == EXPECTED


def test_agent_response_usage_sums_all_llms() -> None:
    assert make_response().usage() == EXPECTED


def test_response_without_llm_calls_has_zero_usage() -> None:
    assert AgentResponse(events=[], stats=ConversationStats()).usage() == Usage()


def test_dummy_agent_answers_with_an_empty_response() -> None:
    response = DummyAgent().query("p")

    assert response.usage() == Usage()
    assert response.stop_reason == "finished"


def test_there_is_no_partial_response_placeholder() -> None:
    assert not hasattr(AgentResponse, "create_partial_response")


def _add_usage(tracker: TaskTracker, times: int) -> None:
    for _ in range(times):
        tracker.add_usage(EXPECTED)


def test_tracker_accumulates_usage_across_processes() -> None:
    workers, times = 4, 5

    with multiprocessing.Manager() as manager:
        tracker = TaskTracker(max_attempts=3, manager=manager)
        processes = [
            multiprocessing.Process(target=_add_usage, args=(tracker, times))
            for _ in range(workers)
        ]
        for p in processes:
            p.start()
        for p in processes:
            p.join()

        total = tracker.get_usage()

    n = workers * times
    assert total.calls == 3 * n
    assert total.input_tokens == 157 * n
    assert total.cached_input_tokens == 31 * n
    assert total.output_tokens == 33 * n
    assert total.reasoning_tokens == 7 * n
    assert total.cost_usd == pytest.approx(0.75 * n)


def test_tracker_usage_starts_at_zero() -> None:
    with multiprocessing.Manager() as manager:
        assert TaskTracker(max_attempts=3, manager=manager).get_usage() == Usage()


def test_query_agent_records_usage_and_passes_arguments(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        agent = UsageAgent()
        t.agent = agent

        response = t._query_agent(prompt="p", timeout_sec=5, temperature=0)
        t._query_agent(prompt="q")

        assert isinstance(response, AgentResponse)
        assert agent.queries == [
            {"prompt": "p", "timeout_sec": 5, "temperature": 0},
            {"prompt": "q", "timeout_sec": None},
        ]
        assert t.usage_summary() == EXPECTED + EXPECTED


def test_query_agent_exception_propagates_and_records_nothing(
    tmp_path: Path,
) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.agent = MagicMock()
        t.agent.query.side_effect = RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            t._query_agent(prompt="p")

        assert t.usage_summary() == Usage()


def test_unusable_usage_never_breaks_a_query(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.agent = MagicMock()

        response = t._query_agent(prompt="p")

        assert response is t.agent.query.return_value
        assert t.usage_summary() == Usage()


def test_process_item_records_usage(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        t.status_logs_dir.mkdir(parents=True, exist_ok=True)
        t.agent = UsageAgent()

        with patch.object(t, "_post_check", return_value=True):
            assert t._process_item(make_task(make_item()), {}) is True

        assert t.usage_summary() == EXPECTED


def test_resolve_conflict_records_usage(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.llm_file_log_dir.mkdir(parents=True, exist_ok=True)
        t.git = MagicMock()
        t.git.git_get_unmerged_files.return_value = ["src/lib.rs"]
        t.agent = UsageAgent()

        with (
            patch("pathlib.Path.read_text", return_value="no markers here"),
            patch("pathlib.Path.exists", return_value=True),
        ):
            assert t._resolve_conflict(tmp_path, "proc_id", ["key"]) is True

        assert t.usage_summary() == EXPECTED


def test_run_reports_a_clean_project(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.initial_lints = 0

        with patch.object(t, "_setup", return_value=False):
            result = t.run()

    assert result.early_exit is True
    assert result.error is None
    assert result.changed is False
    assert result.usage == Usage()


def test_run_reports_a_setup_error(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)

        def failing_setup() -> bool:
            t.setup_error = "Cargo.toml does not exist"
            return False

        with patch.object(t, "_setup", side_effect=failing_setup):
            result = t.run()

    assert result.error == "Cargo.toml does not exist"
    assert result.early_exit is False


def test_run_collects_counts_metrics_and_usage(tmp_path: Path) -> None:
    with multiprocessing.Manager() as manager:
        t = make_translate(tmp_path, manager)
        t.initial_lints = 3
        items = [make_item(f"src/f{i}.rs") for i in range(3)]
        t.tracker.register_items(items)
        t.tracker.mark_solved(set(items[1:]), solve_mode="agent")
        t.tracker.set_current_results({"clippy": CargoResult(res_data_lint=items[1:])})
        t.tracker.increment_metric("success")
        t.tracker.add_usage(EXPECTED)

        with (
            patch.object(t, "_setup", return_value=True),
            patch("idm_agent.translate.multiprocessing.Process") as process,
        ):
            result = t.run()

    assert process.call_count == t.workers
    assert result.early_exit is False
    assert result.error is None
    assert result.initial_lints == 3
    assert result.final_lints == 2
    assert result.lints["total"] == 3
    assert result.lints["solved"] == 1
    assert result.tasks["success"] == 1
    assert result.changed is True
    assert result.usage == EXPECTED


def test_run_result_is_json_serializable() -> None:
    result = RunResult(
        early_exit=False,
        initial_lints=2,
        final_lints=1,
        lints={"total": 2, "solved": 1},
        tasks={"success": 1, "avg_task_duration_sec": 0.5},
        usage=EXPECTED,
    )

    assert json.loads(result.model_dump_json())["usage"]["calls"] == 3


def test_translate_run_returns_the_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = object()

    class FakeTranslate:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def run(self) -> object:
            return sentinel

    monkeypatch.setattr(translate, "Translate", FakeTranslate)
    monkeypatch.setattr(translate, "get_agent", lambda config: "agent")
    config = RunConfig.model_validate(
        {"project_dir": tmp_path, "res_dir": tmp_path / "res", "model_id": "m"}
    )

    assert translate.run(config) is sentinel
