"""The live board only records logins that came back with a scored offer."""

import asyncio
import json
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch

import pytest

# The app is a flat Databricks App dir with sibling-module imports, and imports the
# usage tracker that is only installed in the app runtime.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
_tracker = types.ModuleType("dbdemos_tracker")
_tracker.Tracker = object
sys.modules.setdefault("dbdemos_tracker", _tracker)

import app


def _event(revenue: float | None) -> dict:
    """A feed event whose chosen offer carries `revenue` (None = unscored)."""
    offer = {"offer_id": "offer_000", "expected_offer_revenue": revenue}
    return {"player_id": "player_1", "chosen_offer": offer, "ranked_offers": [offer]}


@pytest.mark.parametrize(("revenue", "recorded"), [(1.5, True), (None, False)])
def test_score_and_record_drops_unscored(revenue: float | None, recorded: bool) -> None:
    # Arrange
    async def fake_rank(player_id: str, realtime: dict | None = None) -> dict:
        return _event(revenue)

    # Act
    with (
        patch.object(app, "_rank_event_async", fake_rank),
        patch.object(app.aggregate, "record") as record,
    ):
        asyncio.run(app._score_and_record({"player_id": "player_1"}))

    # Assert
    assert record.called is recorded


_LOGIN = {"player_id": "player_1"}


@pytest.fixture
def rank_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub the inference call with a scored result; return the list of calls made."""
    calls: list[str] = []

    async def fake_rank(player_id: str, realtime: dict | None = None) -> dict:
        calls.append(player_id)
        return _event(1.5)

    monkeypatch.setattr(app, "_rank_event_async", fake_rank)
    monkeypatch.setattr(app.aggregate, "record", lambda event: None)
    monkeypatch.setattr(app, "_WAKE_RETRY_S", 0.0)
    monkeypatch.setattr(app, "_waking", False)
    return calls


def _set_viewer(monkeypatch: pytest.MonkeyPatch, seconds_ago: float | None) -> None:
    """Pretend the last board poll was `seconds_ago` seconds ago (None = never)."""
    last_poll = float("-inf") if seconds_ago is None else time.monotonic() - seconds_ago
    monkeypatch.setattr(app, "_last_viewer_ts", last_poll)


@pytest.mark.parametrize("seconds_ago", [None, app._VIEWER_IDLE_S + 1])
def test_no_viewer_means_no_inference(
    seconds_ago: float | None, rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, seconds_ago)
    monkeypatch.setattr(app, "_endpoint_warm", True)

    # Act
    asyncio.run(app._handle_login(_LOGIN))

    # Assert: no call, and the endpoint is treated as cold again after the pause
    assert rank_calls == []
    assert app._endpoint_warm is False


def test_board_poll_turns_scoring_on(
    rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, None)
    monkeypatch.setattr(app, "_endpoint_warm", True)

    async def poll_then_login() -> None:
        await app.board()
        await app._handle_login(_LOGIN)

    # Act
    asyncio.run(poll_then_login())

    # Assert
    assert rank_calls == ["player_1"]


def test_viewer_stays_active_within_idle_window(
    rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, app._VIEWER_IDLE_S - 5)
    monkeypatch.setattr(app, "_endpoint_warm", True)

    # Act
    asyncio.run(app._handle_login(_LOGIN))

    # Assert
    assert rank_calls == ["player_1"]


def test_cold_endpoint_gets_one_call_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    _set_viewer(monkeypatch, 0)
    monkeypatch.setattr(app, "_endpoint_warm", False)
    monkeypatch.setattr(app, "_waking", False)
    monkeypatch.setattr(app.aggregate, "record", lambda event: None)
    started = 0

    async def scenario() -> int:
        nonlocal started
        release = asyncio.Event()

        async def slow_rank(player_id: str, realtime: dict | None = None) -> dict:
            nonlocal started
            started += 1
            await release.wait()
            return _event(1.5)

        monkeypatch.setattr(app, "_rank_event_async", slow_rank)
        cold = [asyncio.create_task(app._handle_login(_LOGIN)) for _ in range(5)]
        await asyncio.sleep(0.01)
        started_while_cold = started
        release.set()
        await asyncio.gather(*cold)
        await asyncio.gather(*(app._handle_login(_LOGIN) for _ in range(5)))
        return started_while_cold

    # Act
    started_while_cold = asyncio.run(scenario())

    # Assert: one call while cold, then every login once the endpoint answered
    assert started_while_cold == 1
    assert app._endpoint_warm is True
    assert started == 6


def test_failed_wake_stays_cold_and_retries(
    rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, 0)
    monkeypatch.setattr(app, "_endpoint_warm", False)

    async def failed_rank(player_id: str, realtime: dict | None = None) -> dict:
        rank_calls.append(player_id)
        return _event(None)

    monkeypatch.setattr(app, "_rank_event_async", failed_rank)

    async def two_logins() -> None:
        await app._handle_login(_LOGIN)
        await app._handle_login(_LOGIN)

    # Act
    asyncio.run(two_logins())

    # Assert: still cold, and the next login tried again
    assert app._endpoint_warm is False
    assert app._waking is False
    assert len(rank_calls) == 2


@pytest.mark.parametrize("waking", [True, False])
def test_board_reports_waking(waking: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    # Arrange
    monkeypatch.setattr(app, "_waking", waking)

    # Act
    response = asyncio.run(app.board())

    # Assert
    assert json.loads(response.body)["waking"] is waking


def test_concurrency_grows_on_success_and_halves_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Arrange
    monkeypatch.setattr(app, "_live_workers", 10.0)

    # Act
    app._adapt_concurrency(scored=True)
    after_success = app._live_workers
    app._adapt_concurrency(scored=False)
    after_failure = app._live_workers

    # Assert
    assert after_success == 10.0 + app._RAMP_GAIN
    assert after_failure == after_success / 2


@pytest.mark.parametrize(
    ("start", "scored", "expected"),
    [
        (float(app._SCORER_WORKERS), True, float(app._SCORER_WORKERS)),
        (app._MIN_LIVE_WORKERS, False, app._MIN_LIVE_WORKERS),
    ],
)
def test_concurrency_stays_within_bounds(
    start: float, scored: bool, expected: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    monkeypatch.setattr(app, "_live_workers", start)

    # Act
    app._adapt_concurrency(scored)

    # Assert
    assert app._live_workers == expected


def test_wake_restarts_the_concurrency_ramp(
    rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, 0)
    monkeypatch.setattr(app, "_endpoint_warm", False)
    monkeypatch.setattr(app, "_live_workers", 48.0)

    # Act
    asyncio.run(app._handle_login(_LOGIN))

    # Assert
    assert app._endpoint_warm is True
    assert app._live_workers == app._MIN_LIVE_WORKERS


def test_failed_call_while_warm_cuts_concurrency(
    rank_calls: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, 0)
    monkeypatch.setattr(app, "_endpoint_warm", True)
    monkeypatch.setattr(app, "_live_workers", 32.0)

    async def rejected_rank(player_id: str, realtime: dict | None = None) -> dict:
        return _event(None)

    monkeypatch.setattr(app, "_rank_event_async", rejected_rank)

    # Act
    asyncio.run(app._handle_login(_LOGIN))

    # Assert
    assert app._live_workers == 16.0


@pytest.mark.parametrize(("worker", "takes_login"), [(0, True), (10, False)])
def test_only_workers_below_the_limit_pull_logins(
    worker: int, takes_login: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    _set_viewer(monkeypatch, None)
    monkeypatch.setattr(app, "_live_workers", 4.0)
    monkeypatch.setattr(app, "_PARK_S", 0.001)

    async def scenario() -> bool:
        queue: asyncio.Queue[dict] = asyncio.Queue()
        queue.put_nowait(_LOGIN)
        task = asyncio.create_task(app._scorer_worker(queue, worker))
        await asyncio.sleep(0.02)
        task.cancel()
        return queue.empty()

    # Act
    login_taken = asyncio.run(scenario())

    # Assert
    assert login_taken is takes_login
