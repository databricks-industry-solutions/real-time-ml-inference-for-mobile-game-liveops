"""Nordfall offer recommender: FastAPI backend for the live inference console.

Thin routing layer over three surfaces:

- GET /api/stream: SSE feed of simulated shop-open events. For each event the
  backend calls the real-time serving endpoint to rank the candidate offers and
  streams the decision (chosen top-1, per-offer scores, latency).
- GET /api/player/{player_id}: drill-down showing the feature vector split into
  offline vs real-time features and the ranked offers.
- GET /api/run: the run panel (model version, serving/online-store status).

Business logic lives in serving_client (endpoint calls), catalog (offer slate)
and lakebase (online-store status). The React SPA is served from static/.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import aggregate
import catalog
import login_consumer
import metrics
from dbdemos_tracker import Tracker
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from serving_client import (
    ENDPOINT_NAME,
    FEATURE_ENDPOINT_NAME,
    platform_metrics,
    rank_offers,
    rank_offers_async,
)
from starlette.responses import Response

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Nordfall Offer Recommender")

# Usage tracking (dbdemos-tracker, demo name = the repo name) so Databricks can see how
# often the demo is used. Only "/" counts: the board's once-a-second API polls don't.
# Telemetry must never stop the app, e.g. a local run without workspace auth.
try:
    Tracker.add_tracker_fastapi(
        app, "real-time-ml-inference-for-mobile-game-liveops", patterns=[r"/$"]
    )
except Exception as e:
    logger.warning("Usage tracking disabled: %s", e)

# Start the Kafka login consumer (no-op unless RECO_KAFKA_BOOTSTRAP is set). When
# active, the live board advances on real streamed logins; otherwise it stays idle.
login_consumer.start()

# Default-loop executor threads. Since the async refactor almost nothing runs here:
# the inference is an aiohttp coroutine (loop, no thread), and Kafka is drained by ONE
# dedicated bridge thread (see _drain_kafka), not one-thread-per-worker. The executor
# now only serves the drill-down's sync feature lookup + the metrics scrape (a handful
# of concurrent request handlers). A small pool suffices; it is NOT a throughput lever
# (the scorer COROUTINES are -- see _SCORER_WORKERS).
_SERVING_POOL_SIZE = 32


@app.on_event("startup")
async def _size_thread_pool() -> None:
    """Enlarge the default-loop executor so the scorer coroutines' blocking Kafka
    queue-gets (next_login) + the sync drill-down lookups all get a thread promptly
    (the running loop, hence the executor, only exists inside the app lifecycle)."""
    loop = asyncio.get_running_loop()
    loop.set_default_executor(ThreadPoolExecutor(max_workers=_SERVING_POOL_SIZE))
    logger.info("Serving thread pool sized to %d workers", _SERVING_POOL_SIZE)


STATIC_DIR = Path(__file__).parent / "static"

# Non-feature keys the login carries for routing/context. Stripped from the retained
# `realtime` snapshot so the drill-down shows ONLY the model's passthrough features
# (player_id is already the drill-down header; event_ts/event_type are not features).
_NON_FEATURE_KEYS = ("player_id", "event_ts", "event_type", "is_bursty")


def _feature_snapshot(realtime: dict | None) -> dict | None:
    """Return the login's realtime values with non-feature keys stripped, or None."""
    if not realtime:
        return None
    snap = {k: v for k, v in realtime.items() if k not in _NON_FEATURE_KEYS}
    return snap or None


def _rank_event(player_id: str, realtime: dict | None = None) -> dict:
    """Rank the offer slate for one player and build a feed event.

    `realtime` carries the login event's real-time feature values (gem_balance,
    match_count, ...); they are passed through into the serving request
    (request-time passthrough, millisecond-fresh) rather than looked up from the
    online store. None -> the endpoint gets no real-time overrides (drill-down/
    off-stream path).

    The `realtime` values used are RETAINED on the event so the drill-down can show
    the REAL point-in-time session snapshot that produced this scored decision --
    those values live only in the login (RequestSource passthrough, never
    materialized online), so this is the only honest source for them.
    """
    slate = catalog.candidate_slate(player_id)
    scored, latency_ms = rank_offers(player_id, slate, realtime=realtime)
    chosen = scored[0] if scored else None
    return {
        "player_id": player_id,
        "segment": catalog.player_segment(player_id),
        "chosen_offer": chosen,
        "ranked_offers": scored[:5],
        "latency_ms": latency_ms,
        "is_bursty": bool(realtime.get("is_bursty")) if realtime else False,
        "realtime": _feature_snapshot(realtime),
    }


async def _rank_event_async(player_id: str, realtime: dict | None = None) -> dict:
    """Async twin of _rank_event for the scorer: awaits rank_offers_async so the
    inference call is a coroutine on the event loop, not a blocked thread. The slate
    build + segment lookup are cheap in-memory ops, safe to run inline in the loop."""
    slate = catalog.candidate_slate(player_id)
    scored, latency_ms = await rank_offers_async(player_id, slate, realtime=realtime)
    chosen = scored[0] if scored else None
    return {
        "player_id": player_id,
        "segment": catalog.player_segment(player_id),
        "chosen_offer": chosen,
        "ranked_offers": scored[:5],
        "latency_ms": latency_ms,
        "is_bursty": bool(realtime.get("is_bursty")) if realtime else False,
        "realtime": _feature_snapshot(realtime),
    }


# Number of PERSISTENT scorer worker COROUTINES (not threads). Each awaits its
# inference call via aiohttp (rank_offers_async), so N workers overlap N in-flight
# calls on the single event loop. SIZING (measured on LARGE, 2026-08-01): throughput
# plateaued at ~450/sec at BOTH 150 and 400 workers -- only LATENCY changed (150 ->
# 310ms, 400 -> 720ms). That is a single-EVENT-LOOP ceiling (one Python thread juggling
# all in-flight HTTP calls; server-side is 14ms, so the ~450/sec + growing latency is
# loop-scheduling overhead, NOT CPU (load ~0.35 on 8 cores) or the endpoint). So MORE
# workers = pure in-flight QUEUEING = worse latency, same throughput. Keep it near the
# knee: ~64 workers x the ~150ms round-trip ~= the loop's ~450/sec ceiling with MINIMAL
# queueing, so latency stays low. Genuinely exceeding ~450/sec needs multiple event
# loops (multi-process uvicorn), which needs the global aggregate moved to shared
# storage first. uvloop (below) raises the single-loop ceiling ~2-4x as a cheaper lever.
_SCORER_WORKERS = 64


async def _score_and_record(login: dict) -> bool:
    """Score one login (async inference) and record it into the global aggregate.

    A failed or timed-out inference comes back with unscored offers; it is dropped
    rather than recorded, so the board never shows a login with no recommendation.
    Returns whether the login was scored and recorded.
    """
    event = await _rank_event_async(login["player_id"], login)
    chosen = event["chosen_offer"]
    if not chosen or chosen.get("expected_offer_revenue") is None:
        return False
    event["source"] = "login-stream"
    aggregate.record(event)
    return True


# Scoring runs only while someone is watching. The browser polls /api/board once a
# second, so a poll within _VIEWER_IDLE_S means a viewer is present. With no viewer
# the scorers drop logins instead of calling the endpoint, which is what lets the
# endpoint scale to zero (35-65 idle minutes observed) rather than serve an unwatched
# board.
_VIEWER_IDLE_S = 60.0
_last_viewer_ts = float("-inf")

# After a pause the endpoint may have scaled to zero and needs minutes to answer
# again (2-4 measured 2026-12-07/08). Until one call succeeds, a single worker at a
# time calls it and the rest drop their logins, so a cold start is one retried
# request instead of _SCORER_WORKERS workers failing (and logging) in a tight loop.
_WAKE_RETRY_S = 1.0
_endpoint_warm = False
_waking = False

# How many of the _SCORER_WORKERS may call the endpoint at once. With scale to zero
# the endpoint has no warm floor: it wakes at its smallest capacity (4) and rejects
# anything beyond what it currently provisions with an immediate 429, so workers
# that ignore that spin at the stream rate (measured 2026-12-07: ~7,700 rejected
# calls in the 90s after a wake, until autoscaling caught up). The limit starts at
# the smallest capacity, grows with every scored login and halves on any failure,
# so the app follows the endpoint's autoscaling instead of running ahead of it.
_MIN_LIVE_WORKERS = 4.0
_RAMP_GAIN = 1 / 200  # workers added per scored login
_PARK_S = 0.1  # how often a worker above the limit rechecks it
_live_workers = _MIN_LIVE_WORKERS


def _adapt_concurrency(scored: bool) -> None:
    """Grow the live-worker limit after a scored login, halve it after a failure."""
    global _live_workers
    if scored:
        _live_workers = min(_SCORER_WORKERS, _live_workers + _RAMP_GAIN)
    else:
        _live_workers = max(_MIN_LIVE_WORKERS, _live_workers / 2)


def _viewer_active() -> bool:
    """Return whether a browser polled the board within the last _VIEWER_IDLE_S."""
    return time.monotonic() - _last_viewer_ts < _VIEWER_IDLE_S


async def _wake_endpoint(login: dict) -> None:
    """Send the one call allowed while the endpoint is cold.

    Marks the endpoint warm if it answers; otherwise waits _WAKE_RETRY_S so the next
    attempt is not immediate.
    """
    global _endpoint_warm, _waking, _live_workers
    _waking = True
    try:
        if await _score_and_record(login):
            _endpoint_warm = True
            _live_workers = _MIN_LIVE_WORKERS
            logger.info("Scoring resumed: a viewer is present and the endpoint answers")
        else:
            await asyncio.sleep(_WAKE_RETRY_S)
    finally:
        _waking = False


async def _handle_login(login: dict) -> None:
    """Score a login only while a viewer is present; drop it otherwise."""
    global _endpoint_warm
    if not _viewer_active():
        if _endpoint_warm:
            logger.info("Scoring paused: no viewer for %.0fs", _VIEWER_IDLE_S)
        _endpoint_warm = False
    elif _endpoint_warm:
        _adapt_concurrency(await _score_and_record(login))
    elif not _waking:
        await _wake_endpoint(login)


# Bounded hand-off queue between the single Kafka bridge (one thread) and the N
# scorer coroutines. Bounded so a scoring slowdown applies BACKPRESSURE (the bridge
# blocks on put) instead of letting an unbounded backlog build -- an earlier design
# where every coroutine did its own blocking next_login parked N threads and the
# backlog grew without bound (latency ran away to multi-second while CPU sat idle).
_LOGIN_QUEUE_MAX = 2000
_login_aqueue: asyncio.Queue[dict] | None = None


def _enqueue_drop_oldest(aq: asyncio.Queue, login: dict) -> None:
    """Runs ON the event loop: enqueue a login, dropping the oldest if the queue is
    full. Never raises (a bare put_nowait would raise QueueFull, and asyncio logs the
    exception with the queue's FULL repr -- thousands of dicts -- which floods the log
    and stalls the app). Drop-oldest = bounded memory + newest-events-win, no flood."""
    if aq.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            aq.get_nowait()
    # racing producer may have refilled it; drop this one rather than raise/log payload.
    with contextlib.suppress(asyncio.QueueFull):
        aq.put_nowait(login)


def _drain_kafka(loop: asyncio.AbstractEventLoop, aq: asyncio.Queue) -> None:
    """Blocking bridge (ONE background thread): pull logins from the consumer and hand
    them to the asyncio queue the scorer coroutines await. This is the only thread
    parked on the Kafka get; the scorers never touch a thread.

    Drains in BATCHES (next_batch), not one-at-a-time: a per-login next_login +
    call_soon_threadsafe hop capped the FEED at ~190/sec (one loop-hop per item),
    starving the scorers regardless of how many coroutines waited. next_batch grabs
    everything already queued in one blocking call, and we schedule the whole batch
    with a SINGLE call_soon_threadsafe, so the feed rate is bounded by the login
    stream, not by per-item loop-hop overhead. Enqueue drops oldest on overflow (the
    board wants fresh events), so a scoring slowdown sheds backlog without a flood.
    """

    def _enqueue_batch(batch: list[dict]) -> None:
        for login in batch:
            _enqueue_drop_oldest(aq, login)

    while True:
        batch = login_consumer.next_batch(500, 30.0)
        if batch:
            loop.call_soon_threadsafe(_enqueue_batch, batch)


async def _scorer_worker(aq: asyncio.Queue, worker: int) -> None:
    """One scorer coroutine: await a login from the async queue, score it (awaited
    aiohttp inference -- no thread), record it, forever. N of these overlap N in-flight
    inference calls cheaply on the one event loop. A slow call stalls only itself;
    the shared bounded queue balances work across all workers. Never dies.

    With no viewer the login is dropped unscored (see _handle_login); the queue still
    drains, so the first login scored when a viewer returns is a live one.

    Worker number `worker` only pulls logins while it is below the live-worker limit
    (see _adapt_concurrency); above it, it parks and leaves the queue to the others.
    ponytail: a worker already waiting on the queue when the limit drops still takes
    one more login, so the limit is exceeded by at most one burst."""
    while True:
        try:
            if worker >= _live_workers:
                await asyncio.sleep(_PARK_S)
                continue
            await _handle_login(await aq.get())
        except Exception as e:
            logger.warning("scorer worker iteration failed: %s", e)
            await asyncio.sleep(1)


_scorer_tasks: list[asyncio.Task] = []


@app.on_event("startup")
async def _start_scorer() -> None:
    """Start the Kafka->asyncio bridge (one thread) + the pool of scorer coroutines.

    Decoupled producer/consumer: one thread drains Kafka into a bounded asyncio queue;
    N coroutines await that queue and score via aiohttp. Keeps module refs so the
    tasks are not garbage-collected mid-run.
    """
    global _scorer_tasks, _login_aqueue
    loop = asyncio.get_running_loop()
    _login_aqueue = asyncio.Queue(maxsize=_LOGIN_QUEUE_MAX)
    # The single blocking Kafka bridge runs in a thread (not the loop).
    loop.run_in_executor(None, _drain_kafka, loop, _login_aqueue)
    _scorer_tasks = [
        asyncio.create_task(_scorer_worker(_login_aqueue, worker))
        for worker in range(_SCORER_WORKERS)
    ]
    logger.info(
        "Global scorer started: 1 kafka bridge + %d async scorer coroutines",
        _SCORER_WORKERS,
    )


# At 1% bursty fraction, a 200-event slice yields ~2 bursty candidates on average
# and ~13.5% of polls yield zero. Scan the full ring so we always have tens of
# bursty candidates to show before applying the display cap.
_FEED_SCAN = aggregate._RECENT_MAX


@app.get("/api/board")
async def board(recent: int = 60) -> JSONResponse:
    """Global board snapshot: session-free aggregate shared by all viewers.

    Returns the running totals / offer leaderboard / segment mix / latest decision /
    recent-decision sample accumulated server-side since the app started, so a refresh
    (or a second viewer) sees the SAME window, never a fresh 'session'.

    The recent-decision feed shows only the ~1% BURSTY players (is_bursty flag on the
    login event). Only bursty logins emit a dense match-event burst, so is_bursty==True
    is exactly the set whose online SFV windows are populated and blip in the drill-down.
    We scan the full _FEED_SCAN ring (not just the newest 200) so the 1% bursty
    fraction always yields enough candidates before the display cap is applied. A cheap
    flag read -- no per-login feature-endpoint lookup. Off-workspace/synthetic logins
    carry no is_bursty flag, so if NOTHING is bursty we fall back to the unfiltered
    feed rather than a blank board.

    This poll is also the viewer-presence signal that keeps the scorer running (see
    _VIEWER_IDLE_S). `waking` is true while the endpoint is being woken from zero.
    """
    global _last_viewer_ts
    _last_viewer_ts = time.monotonic()
    snap = await asyncio.to_thread(aggregate.snapshot, _FEED_SCAN)
    candidates = snap["recent"]
    bursty = [e for e in candidates if e.get("is_bursty")][:recent]
    snap["recent"] = bursty if bursty else candidates[:recent]
    snap["waking"] = _waking
    return JSONResponse(snap)


@app.get("/api/player/{player_id}")
async def player_detail(player_id: str) -> JSONResponse:
    """Player drill-down: the player's REAL scored decision + feature split.

    The drill-down is always opened from the recent-logins feed, so the player was
    already scored off a real Kafka login (with real request-time realtime values).
    We surface THAT retained decision -- ranked offers + the live session snapshot
    that produced it -- rather than re-scoring: the realtime passthrough features
    live only in the login (never materialized online), so re-scoring here would
    mean inventing them. Offline + streaming (SFV) features ARE recoverable by
    player_id from offer-features-fs, so those are looked up live and merged.
    """
    event, features = await asyncio.gather(
        asyncio.to_thread(aggregate.find_recent, player_id),
        asyncio.to_thread(catalog.feature_split, player_id),
    )
    if event is None:
        # Not in the retained scored window: show only the recoverable features.
        detail: dict = {
            "player_id": player_id,
            "segment": catalog.player_segment(player_id),
        }
    else:
        detail = dict(event)
    # The retained event's `realtime` is ALREADY the stripped feature snapshot (see
    # _feature_snapshot at attach time), so `detail` inherits it via dict(event).
    detail["features"] = features
    return JSONResponse(detail)


@app.get("/api/run")
async def run_panel() -> JSONResponse:
    """Run panel: serving endpoint status."""
    return JSONResponse({"endpoint": ENDPOINT_NAME})


@app.get("/api/provenance")
async def provenance() -> JSONResponse:
    """Training provenance strip: the AIR+Ray headline from the MLflow run."""
    return JSONResponse(await asyncio.to_thread(catalog.provenance))


@app.get("/api/metrics")
async def serving_metrics() -> JSONResponse:
    """Serving Ops dashboard: Kafka ingestion rate + endpoint observability.

    Two sources, merged:
    - App-measured (metrics.snapshot): Kafka login consume rate and the client-side
      round-trip latency the app itself observes per call.
    - Platform-measured (serving_client.platform_metrics): the endpoints' own
      Prometheus feed -- the server-side request_latency_ms histogram (p50/p90/p99),
      QPS, error count, and cpu/mem, measured by Databricks through the full backend
      route. The ranking endpoint's server-side latency INCLUDES its internal online
      feature lookup (Databricks exposes no separate lookup sub-metric); the
      feature-serving endpoint's own histogram is the standalone feature-lookup
      latency, populated when a drill-down queries it.
    """
    snap = metrics.snapshot()
    ranking_platform, feature_platform = await asyncio.gather(
        asyncio.to_thread(platform_metrics, ENDPOINT_NAME),
        asyncio.to_thread(platform_metrics, FEATURE_ENDPOINT_NAME),
    )
    snap["ranking_endpoint"]["platform"] = ranking_platform
    snap["feature_endpoint"]["platform"] = feature_platform
    return JSONResponse(snap)


class _NoCacheStatic(StaticFiles):
    """Serve static files with no-cache so a redeployed app.jsx/index.html is never
    stale. The no-build path serves app.jsx as a plain static file; browsers (and the
    Apps CDN) cache it aggressively, so code changes silently didn't take without a hard
    reload. `no-cache` forces ETag/Last-Modified revalidation on every load (a 304 when
    unchanged, so it's cheap) instead of blind cache reuse.
    """

    def file_response(self, *args, **kwargs) -> Response:
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/", _NoCacheStatic(directory=str(STATIC_DIR), html=True), name="static")
