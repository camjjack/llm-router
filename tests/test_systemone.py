"""Decision models: /v1/systemone in front of kev backends, beside chat backends."""

from __future__ import annotations

import asyncio
import contextlib

import httpx
import pytest
from conftest import running_app
from fake_upstream import FakeUpstream

from llm_router.config import (
    BackendConfig,
    Config,
    ConfigError,
    HealthConfig,
    RoutingConfig,
    parse_config,
)
from llm_router.proxy import Router, create_app

KEV = "kev-latest"
CHAT = "chat-model"


def decision(state: str = "a diff", stream: bool = False) -> dict:
    body = {
        "model": KEV,
        "state": state,
        "questions": {
            "done": {"type": "noul", "instructions": "Is the task finished?"},
            "next": {"type": "choice", "criteria": {"edit": None, "test": None, "ask": None}},
        },
    }
    if stream:
        body["stream"] = True
    return body


def chat(model: str = CHAT) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}]}


@contextlib.asynccontextmanager
async def stack(upstreams: list[FakeUpstream], interval_s: float = 60, **routing):
    for upstream in upstreams:
        await upstream.start()
    config = Config(
        backends=tuple(
            BackendConfig(
                name=u.name, url=u.url, capacity=u.max_concurrency,
                models=(u.model,), kind=u.kind,
            )
            for u in upstreams
        ),
        routing=RoutingConfig(**routing),
        health=HealthConfig(interval_s=interval_s, timeout_s=2),
    )
    router = Router(config)
    app = create_app(config, router)
    try:
        async with running_app(app) as base_url:
            async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
                yield client, router
    finally:
        for upstream in upstreams:
            await upstream.stop()


def kev(name: str = "k", **kwargs) -> FakeUpstream:
    kwargs.setdefault("max_concurrency", 4)
    return FakeUpstream(name=name, model=KEV, kind="kev", latency_s=0.02, **kwargs)


# ------------------------------------------------------------------- routing


async def test_a_decision_is_passed_through_untouched():
    upstream = kev()
    async with stack([upstream]) as (client, router):
        response = await client.post("/v1/systemone", json=decision())

    assert response.status_code == 200
    assert response.headers["x-llm-router-backend"] == "k"
    data = response.json()
    assert data["answers"]["done"] == {"type": "noul", "noul": 0.75}
    assert set(data["answers"]["next"]["probabilities"]) == {"edit", "test", "ask"}
    assert upstream.body_log[0] == decision()
    stats = router.stats.backend("k")
    assert stats.completed == 1
    assert stats.prompt_tokens > 0


@pytest.mark.parametrize("path", ["/v1/systemone/permute", "/v1/systemone/separate"])
async def test_kevs_variants_reach_the_same_path(path):
    upstream = kev()
    async with stack([upstream]) as (client, _):
        response = await client.post(path, json=decision())
    assert response.status_code == 200
    assert upstream.paths_log == [path]


async def test_capacity_is_never_exceeded():
    """kev 503s past its admission limit; with no pending room at all, any
    request the router sent beyond capacity would fail."""
    upstreams = [kev("a", max_concurrency=3), kev("b", max_concurrency=2)]
    async with stack(upstreams) as (client, _):
        responses = await asyncio.gather(
            *(client.post("/v1/systemone", json=decision(str(i))) for i in range(40))
        )
    assert {r.status_code for r in responses} == {200}
    for upstream in upstreams:
        assert upstream.overload_responses == 0
        assert upstream.max_observed <= upstream.max_concurrency
    assert sum(u.total_requests for u in upstreams) == 40
    assert all(u.total_requests for u in upstreams), "both hosts should share the load"


async def test_stream_is_ignored_rather_than_breaking_the_response():
    upstream = kev()
    async with stack([upstream]) as (client, _):
        response = await client.post("/v1/systemone", json=decision(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "answers" in response.json()


async def test_kevs_refusal_is_relayed_and_not_retried():
    upstream = kev()
    async with stack([upstream]) as (client, _):
        response = await client.post(
            "/v1/systemone", json={"model": KEV, "state": "x", "questions": {}}
        )
    assert response.status_code == 422
    assert response.json() == {"detail": "questions must be a non-empty map"}
    assert len(upstream.body_log) == 1


async def test_a_full_kev_is_retried_elsewhere():
    full, spare = kev("full", fail_with=503), kev("spare")
    async with stack([full, spare]) as (client, _):
        response = await client.post("/v1/systemone", json=decision())
    assert response.status_code == 200
    assert response.headers["x-llm-router-backend"] == "spare"


# ------------------------------------------------- keeping the two kinds apart


async def test_each_kind_of_model_is_refused_on_the_other_kind_of_endpoint():
    upstreams = [kev(), FakeUpstream(name="c", model=CHAT, latency_s=0.01)]
    async with stack(upstreams) as (client, _):
        as_chat = await client.post("/v1/chat/completions", json=chat(KEV))
        as_messages = await client.post(
            "/v1/messages", json={**chat(KEV), "max_tokens": 10}
        )
        as_count = await client.post("/v1/messages/count_tokens", json=chat(KEV))
        as_decision = await client.post("/v1/systemone", json={**decision(), "model": CHAT})
        still_chat = await client.post("/v1/chat/completions", json=chat())

    for response in (as_chat, as_messages, as_count):
        assert response.status_code == 404
        assert "is a decision model; send it to /v1/systemone" in response.text
    assert as_decision.status_code == 404
    assert f"'{CHAT}' is a chat model" in as_decision.json()["error"]["message"]
    assert still_chat.status_code == 200
    # Nothing reached a backend that couldn't have answered it.
    assert upstreams[0].body_log == []
    assert len(upstreams[1].body_log) == 1


async def test_chat_clients_are_not_offered_decision_models():
    upstreams = [kev(), FakeUpstream(name="c", model=CHAT, latency_s=0.01)]
    async with stack(upstreams) as (client, _):
        models = (await client.get("/v1/models")).json()
        opencode = await client.get("/clients/opencode")
    assert [m["id"] for m in models["data"]] == [CHAT]
    assert opencode.status_code == 200
    assert KEV not in opencode.text


async def test_client_configs_say_why_there_are_none_for_a_decision_only_router():
    async with stack([kev()]) as (client, _):
        response = await client.get("/clients/opencode")
    assert response.status_code == 400
    assert "no chat models" in response.text


# ------------------------------------------------------------------- health


async def test_kev_is_probed_through_its_model_list():
    """kev has no /health. Its model list says it is up, and holds no context
    window, so nothing else is asked of it."""
    upstream = kev()
    async with stack([upstream], interval_s=0.1) as (_, router):
        state = router.scheduler.backends["k"]
        state.healthy = False
        for _ in range(50):
            if state.healthy:
                break
            await asyncio.sleep(0.05)
        assert state.healthy
        upstream.healthy = False
        for _ in range(50):
            if not state.healthy:
                break
            await asyncio.sleep(0.05)
        assert not state.healthy
    assert router.clients.context_length["k"] is None


async def test_no_context_is_asked_of_kev():
    upstream = kev()
    async with stack([upstream]) as (_, router):
        backend = router.config.backends[0]
        before = upstream.models_requests
        assert await router.clients.discover_context(backend) is None
        assert upstream.models_requests == before


# ------------------------------------------------------------------- config


KEV_BACKEND = """
  - name: kev-1
    url: http://10.0.0.70:8009
    kind: kev
    capacity: 64
    models: [kev-latest]
"""


def test_kev_backend_parses():
    config = parse_config("backends:" + KEV_BACKEND)
    backend = config.backends[0]
    assert backend.decides
    assert backend.probe_path == "/v1/models"
    assert config.decision_models == ("kev-latest",)
    assert config.chat_models == ()


def test_kev_capacity_may_follow_a_raised_admission_limit():
    config = parse_config("backends:" + KEV_BACKEND.replace("capacity: 64", "capacity: 256"))
    assert config.backends[0].capacity == 256


def test_a_model_cannot_be_both_a_decision_model_and_a_chat_model():
    text = "backends:" + KEV_BACKEND + """
  - name: chat-1
    url: http://10.0.0.71:8000
    kind: vllm
    capacity: 8
    models: [kev-latest]
"""
    with pytest.raises(ConfigError, match="served by both a decision backend"):
        parse_config(text)


def test_a_client_role_cannot_name_a_decision_model():
    text = "backends:" + KEV_BACKEND + """
  - name: chat-1
    url: http://10.0.0.71:8000
    kind: vllm
    capacity: 8
    models: [qwen]
clients:
  roles:
    small: kev-latest
"""
    with pytest.raises(ConfigError, match="not a chat model"):
        parse_config(text)
