"""Cross-checking our in-flight count against what backends report about themselves."""

from __future__ import annotations

import asyncio
import contextlib
import time

import pytest
from fake_upstream import FakeUpstream

from llm_router.backend import BackendClients
from llm_router.config import BackendConfig, Config, HealthConfig
from llm_router.scheduler import Scheduler


@contextlib.asynccontextmanager
async def probed(upstream: FakeUpstream):
    """Start a backend and run one probe cycle against it."""
    await upstream.start()
    config = Config(
        backends=(
            BackendConfig(
                name=upstream.name,
                url=upstream.url,
                capacity=upstream.max_concurrency,
                models=(upstream.model,),
                kind=upstream.kind,
            ),
        ),
        health=HealthConfig(interval_s=0.2, timeout_s=2),
    )
    scheduler = Scheduler(config.backends, config.health)
    clients = BackendClients(config)
    try:
        await clients.start_probing(scheduler)
        await asyncio.sleep(0.6)  # let a couple of probe cycles run
        yield clients, scheduler
    finally:
        await clients.aclose()
        await upstream.stop()


async def test_llamacpp_slots_are_counted():
    upstream = FakeUpstream(name="l", model="m", kind="llamacpp", max_concurrency=4,
                            context_length=8192)
    upstream.active = 2  # pretend two slots are mid-generation
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["l"] == 2


async def test_vllm_server_load_is_read():
    upstream = FakeUpstream(name="v", model="m", kind="vllm", max_concurrency=64,
                            context_length=8192)
    upstream.active = 5
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["v"] == 5


async def test_vllm_without_load_tracking_degrades_quietly():
    """/load needs --enable-server-load-tracking; absent must not be an error."""
    upstream = FakeUpstream(name="v", model="m", kind="vllm", max_concurrency=64,
                            context_length=8192, load_tracking=False)
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["v"] is None
        assert scheduler.backends["v"].healthy is True


async def test_backends_without_telemetry_report_nothing():
    """ninfer publishes no load information at all -- that is the whole problem."""
    upstream = FakeUpstream(name="n", model="m", kind="ninfer", context_length=8192)
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["n"] is None
        assert scheduler.backends["n"].healthy is True


async def test_drift_is_reported(caplog):
    """A backend running more than we dispatched means someone else is using it."""
    upstream = FakeUpstream(name="v", model="m", kind="vllm", max_concurrency=64,
                            context_length=8192)
    upstream.active = 7  # we dispatched nothing
    with caplog.at_level("WARNING"):
        async with probed(upstream) as (clients, scheduler):
            assert clients.observed_busy["v"] == 7
    assert any("another client may be sharing" in r.message for r in caplog.records)


async def test_llamacpp_slot_count_mismatch_is_reported(caplog):
    """Configured capacity above llama.cpp's -np would break the gate."""
    upstream = FakeUpstream(name="l", model="m", kind="llamacpp", max_concurrency=2,
                            context_length=8192)
    # The router is told capacity 8; the server only exposes 2 slots.
    await upstream.start()
    config = Config(
        backends=(
            BackendConfig(name="l", url=upstream.url, capacity=8, models=("m",),
                          kind="llamacpp"),
        ),
        health=HealthConfig(interval_s=0.2, timeout_s=2),
    )
    scheduler = Scheduler(config.backends, config.health)
    clients = BackendClients(config)
    try:
        with caplog.at_level("WARNING"):
            await clients.start_probing(scheduler)
            await asyncio.sleep(0.6)
        assert any("lower capacity to match" in r.message for r in caplog.records)
    finally:
        await clients.aclose()
        await upstream.stop()


async def test_tensorfold_requests_running_is_read():
    """/health counts requests holding a stream, the router's and anyone else's."""
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4)
    upstream.active = 1
    upstream.foreign_running = 2
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["t"] == 3
        assert scheduler.backends["t"].healthy is True


async def test_tensorfold_capacity_above_its_parallel_is_warned_about_once(caplog):
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=2)
    with caplog.at_level("WARNING"):
        async with probed(upstream):
            pass
    warnings = [r for r in caplog.records if "decodes 2 requests at once" in r.getMessage()]
    assert len(warnings) == 1


async def test_sglang_loads_are_summed_over_its_ranks():
    """/v1/loads reports each data-parallel rank; the router sent to all of them."""
    upstream = FakeUpstream(name="s", model="m", kind="sglang", max_concurrency=8,
                            context_length=8192, dp_ranks=2)
    upstream.active = 3
    upstream.foreign_running = 2
    async with probed(upstream) as (clients, scheduler):
        assert clients.observed_busy["s"] == 5
        assert scheduler.backends["s"].healthy is True


async def test_sglang_capacity_above_its_max_running_requests_is_warned_about_once(caplog):
    upstream = FakeUpstream(name="s", model="m", kind="sglang", max_concurrency=8,
                            context_length=8192, dp_ranks=2, max_running=2)
    with caplog.at_level("WARNING"):
        async with probed(upstream):
            pass
    warnings = [r for r in caplog.records if "runs 4 requests at once" in r.getMessage()]
    assert len(warnings) == 1


# ------------------------------------------------------- TensorFold prompt fills


async def test_tensorfold_prefill_in_progress_is_read_from_its_load_ledger():
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4)
    upstream.fill_left = 180_000
    upstream.waiting_prompt_tokens = 4_000
    async with probed(upstream) as (clients, scheduler):
        view = clients.prefill_view("t")
        assert view is not None
        assert view["left"] == 180_000
        assert view["seen"] == 180_000
        assert view["queued_tokens"] == 4_000
        assert view["unknown"] is False


async def test_tensorfold_without_a_fill_shows_none():
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4)
    async with probed(upstream) as (clients, scheduler):
        assert clients.prefill_view("t") is None


async def test_tensorfold_without_the_load_route_degrades_quietly():
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4, load_route_available=False)
    async with probed(upstream) as (clients, scheduler):
        assert clients.prefill_view("t") is None
        assert scheduler.backends["t"].healthy is True


async def test_tensorfold_fill_with_no_count_is_shown_as_unknown():
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4)
    upstream.fill_left = None
    upstream.fill_unknown = True
    async with probed(upstream) as (clients, scheduler):
        view = clients.prefill_view("t")
        assert view is not None and view["unknown"] is True
        assert view["left"] is None and view["eta_s"] is None


async def test_a_fill_is_forgotten_when_its_backend_goes_down():
    upstream = FakeUpstream(name="t", model="m", kind="tensorfold", max_concurrency=4,
                            context_length=1048576, parallel=4)
    upstream.fill_left = 50_000
    async with probed(upstream) as (clients, scheduler):
        assert clients.prefill_view("t") is not None
        upstream.healthy = False
        for _ in range(50):
            if clients.prefill_view("t") is None:
                break
            await asyncio.sleep(0.05)
        assert clients.prefill_view("t") is None


def _ledger(left=None, computed=0, unknown=False, queued=0, parked=False) -> dict:
    body = {"parked": parked, "fill_unknown": unknown, "waiting_prompt_tokens": queued,
            "tokens": {"prefill_compute": computed}}
    if left is not None:
        body["filling_prompt_tokens_left"] = left
    return body


def _clients() -> BackendClients:
    return BackendClients(Config(backends=(
        BackendConfig(name="t", url="http://127.0.0.1:9", capacity=4, models=("m",),
                      kind="tensorfold"),
    )))


def test_fill_rate_and_eta_come_from_the_work_counter_between_polls():
    clients = _clients()
    clients.note_load("t", _ledger(left=0, computed=1_000), now=0.0)
    assert clients.prefill_view("t", 0.0) is None
    # The fill starts: no rate yet, since the counter's difference across this
    # poll also holds whatever ran before it.
    clients.note_load("t", _ledger(left=100_000, computed=1_000), now=5.0)
    view = clients.prefill_view("t", 5.0)
    assert view["tokens_per_s"] is None and view["eta_s"] is None
    # 12,000 tokens in 5 s while filling: 2,400 tok/s, and 88,000 left.
    clients.note_load("t", _ledger(left=88_000, computed=13_000), now=10.0)
    view = clients.prefill_view("t", 12.0)
    assert view["tokens_per_s"] == 2400.0
    assert view["eta_s"] == round(88_000 / 2400, 1)
    assert view["seen"] == 100_000
    assert view["for_s"] == 7.0  # since the poll that first saw it


def test_a_prompt_joining_the_fill_adds_to_what_was_seen():
    clients = _clients()
    clients.note_load("t", _ledger(left=100_000), now=0.0)
    clients.note_load("t", _ledger(left=60_000), now=5.0)
    # A new 50,000-token prompt joined, and 10,000 more were filled meanwhile.
    clients.note_load("t", _ledger(left=100_000), now=10.0)
    assert clients.prefill_view("t", 10.0)["seen"] == 140_000


def test_the_fill_ends_when_nothing_is_left():
    clients = _clients()
    clients.note_load("t", _ledger(left=10_000, computed=0), now=0.0)
    clients.note_load("t", _ledger(left=0, computed=10_000), now=5.0)
    assert clients.prefill_view("t") is None
    # The next fill starts afresh: no rate or start time carried over.
    clients.note_load("t", _ledger(left=30_000, computed=10_000), now=60.0)
    view = clients.prefill_view("t", 60.0)
    assert view["seen"] == 30_000 and view["tokens_per_s"] is None and view["for_s"] == 0.0


def test_a_counter_reset_does_not_make_a_negative_rate():
    clients = _clients()
    clients.note_load("t", _ledger(left=50_000, computed=90_000), now=0.0)
    clients.note_load("t", _ledger(left=40_000, computed=5_000), now=5.0)  # restarted
    assert clients.prefill_view("t", 5.0)["tokens_per_s"] is None


@pytest.mark.parametrize("payload", [None, [], "nope", _ledger(left=5_000, parked=True)])
def test_unusable_or_parked_ledgers_show_no_fill(payload):
    clients = _clients()
    clients.note_load("t", _ledger(left=5_000), now=0.0)
    clients.note_load("t", payload, now=5.0)
    assert clients.prefill_view("t") is None


def test_the_dashboards_are_shown_the_fill():
    from llm_router.proxy import Router

    config = Config(backends=(
        BackendConfig(name="t", url="http://127.0.0.1:9", capacity=4, models=("m",),
                      kind="tensorfold"),
    ))
    router = Router(config)
    router.clients.note_load("t", _ledger(left=70_000), now=time.monotonic())
    [backend] = router.tracking_snapshot()["backends"]
    assert backend["prefill"]["left"] == 70_000
    [entry] = router.snapshot()["backends"]
    assert entry["prefill"]["left"] == 70_000
