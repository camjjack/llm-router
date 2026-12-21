"""Who is using the router, what each of their sessions is doing, and what is stuck.

This sits on the request path, so it is built to cost next to nothing there: a
request is a handful of attribute writes as it moves from state to state, and
nothing is aggregated, sorted or serialised until a dashboard asks for a snapshot.
Memory is bounded by `max_sessions` however many clients turn up.

Nothing from a prompt is kept. A session is the id its client sends or, failing
that, the prefix hash the router already computes for affinity.
"""

from __future__ import annotations

import itertools
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

from .affinity import CLAUDE_CODE, ExplicitSession
from .stats import TokenUsage

if TYPE_CHECKING:
    from .config import TrackingConfig

# Where an in-flight request is. HOLDING is never stored: it is a queued request
# still inside its window for waiting on its pinned host, worked out when a
# snapshot is taken.
QUEUED = "queued"
HOLDING = "holding"
# Sent upstream, nothing back yet: prefill, or the whole of a non-streamed reply.
PROCESSING = "processing"
STREAMING = "streaming"

# How worrying a live request is, from how long it has heard nothing back.
SLOW = "slow"
STUCK = "stuck"
SEVERITY_RANK = {None: 0, SLOW: 1, STUCK: 2}

# How a request ended.
OK = "ok"
ERROR = "error"
# The client went away before the response was done.
CANCELLED = "cancelled"

# Headers naming the user, tried in order. Open WebUI sends its X-OpenWebUI-User-*
# set when started with ENABLE_FORWARD_USER_INFO_HEADERS=true. A coding agent can
# be given one of the others (Claude Code: ANTHROPIC_CUSTOM_HEADERS).
DEFAULT_USER_HEADERS = (
    "x-openwebui-user-email",
    "x-openwebui-user-id",
    "x-openwebui-user-name",
    "x-llm-router-user",
    "x-user",
)

_OWUI_PREFIX = b"x-openwebui-"
_OWUI_NAME = b"x-openwebui-user-name"
_USER_AGENT = b"user-agent"

# Messages that precede a conversation's own content. OpenAI bodies carry the
# system prompt as messages[0]; newer ones may call it "developer".
_SYSTEM_ROLES = ("system", "developer")

# Header values are the client's to choose, so bound what is kept of them.
MAX_VALUE_CHARS = 128
# Finished requests remembered per session (for its detail view) and overall.
RECENT_PER_SESSION = 10
RECENT_OVERALL = 200
# What one snapshot carries. Busy sessions are always included on top.
SNAPSHOT_SESSIONS = 200
SNAPSHOT_RECENT = 50
MAX_MODELS_PER_SESSION = 4
MAX_AGENTS_PER_SESSION = 64

# User-agent fragments worth naming. Anything else is shown by the first word of
# its user agent.
KNOWN_CLIENTS = (
    ("claude-cli", "Claude Code"),
    ("opencode", "opencode"),
    ("qwencode", "Qwen Code"),
    ("qwen-code", "Qwen Code"),
    ("aider", "aider"),
    ("cline", "Cline"),
    ("zed", "Zed"),
    ("omp/", "Oh My Pi"),
)


def _clean(value: str) -> str:
    """A header value fit to show: percent-decoded, trimmed and bounded.

    Open WebUI percent-encodes user names, so that non-ASCII survives a header.
    """
    if "%" in value:
        value = unquote(value)
    return value.strip()[:MAX_VALUE_CHARS]


def aliases_of(value: str) -> list[str]:
    """The names one identity should be recognised by.

    An email also stands for its local part, since that is what people type into
    a client's user header when their account is an address.
    """
    value = " ".join(value.split()).lower()
    if not value:
        return []
    aliases = [value]
    local = value.split("@", 1)[0]
    if local and local != value:
        aliases.append(local)
    return aliases


def _is_handle(value: str) -> bool:
    """Whether this reads as something a person is called, rather than an
    address or an id a system made up for them."""
    return "@" not in value and not (len(value) >= 32 and "-" in value)


def client_label(user_agent: str, open_webui: bool = False) -> str:
    if open_webui:
        return "Open WebUI"
    lowered = user_agent.lower()
    for fragment, label in KNOWN_CLIENTS:
        if fragment in lowered:
            return label
    words = user_agent.split("/", 1)[0].split(None, 1)
    return words[0][:32] if words else "unknown"


def inferred_session_id(body: dict[str, Any], keys: list[str]) -> str:
    """The prefix hash through a conversation's first message of its own.

    Every later turn extends that prefix, so the id is stable for the whole
    conversation. It has to reach past the system prompt, which every
    conversation from a client shares: that is also why affinity never pins on it.
    """
    messages = body.get("messages")
    index = 0
    if isinstance(messages, list):
        for index, message in enumerate(messages):
            if not (isinstance(message, dict) and message.get("role") in _SYSTEM_ROLES):
                break
    return keys[min(index, len(keys) - 1)]


def _r(seconds: float) -> float:
    return round(seconds, 2)


def _first_str(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str) and value:
            return value
    return None


def _first_int(*values: Any) -> int | None:
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
    return None


def reasoning_settings(body: dict[str, Any]) -> tuple[str | None, bool | None, int | None, int | None]:
    """How hard this request asked the model to think, and how much to write.

    Returns (effort, thinking, thinking budget, max output tokens). Every client
    and engine spells these differently -- OpenAI's reasoning_effort, Anthropic's
    thinking block and output_config.effort, and the chat_template_kwargs that
    vLLM and llama.cpp pass to the template -- so all of the spellings are read
    and reported the same way. A session asking for max effort on every turn is
    the one to find when a queue builds up.
    """
    def mapping(key: str) -> dict[str, Any]:
        value = body.get(key)
        return value if isinstance(value, dict) else {}

    kwargs, reasoning = mapping("chat_template_kwargs"), mapping("reasoning")
    thinking, output = mapping("thinking"), mapping("output_config")

    effort = _first_str(
        body.get("reasoning_effort"), reasoning.get("effort"),
        output.get("effort"), kwargs.get("reasoning_effort"),
    )
    on: bool | None = None
    kind = thinking.get("type")
    if isinstance(kind, str):
        # Anthropic: enabled, adaptive, or disabled.
        on = kind != "disabled"
    else:
        for value in (kwargs.get("enable_thinking"), kwargs.get("thinking"),
                      body.get("enable_thinking"), reasoning.get("enabled")):
            if isinstance(value, bool):
                on = value
                break
    budget = _first_int(
        thinking.get("budget_tokens"), body.get("thinking_budget"),
        kwargs.get("thinking_budget"), reasoning.get("max_tokens"),
    )
    return effort, on, budget, _first_int(body.get("max_tokens"), body.get("max_completion_tokens"))


@dataclass(slots=True, eq=False)
class Person:
    """One person, however many clients and names they arrive under.

    Open WebUI sends an email, an id and a name; a coding agent sends whatever
    its user put in a header. Anything those have in common makes them the same
    person here, so somebody's chats and their agent's sessions are one entry.
    """

    key: str
    name: str
    # Where the name came from: open-webui, header, address.
    via: str
    aliases: set[str] = field(default_factory=set)
    # Sessions pointing here, so a person is forgotten with their last session.
    sessions: int = 0
    # Whether `name` is what they are called, rather than an address or an id.
    named: bool = False


@dataclass(slots=True, eq=False)
class Session:
    key: tuple[str, str]
    # A short handle for the dashboard to refer to this session by.
    n: int
    id: str
    # How the session was identified: claude-code, open-webui, header, inferred, none.
    via: str
    person: Person
    address: str
    first_seen: float
    last_active: float
    user_agent: str = ""
    client: str = ""
    requests: int = 0
    errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    # Prompt tokens of the requests that reported cache counts at all, so the hit
    # rate is not diluted by ones that said nothing.
    cache_basis: int = 0
    # Seconds of backend slot held, and how much of that was while other
    # requests for the same model were queued behind it.
    slot_s: float = 0.0
    contended_s: float = 0.0
    queued_s: float = 0.0
    # What its latest request asked for; see reasoning_settings.
    effort: str | None = None
    thinking: bool | None = None
    budget: int | None = None
    max_tokens: int | None = None
    backend: str | None = None
    models: list[str] = field(default_factory=list)
    agents: set[str] = field(default_factory=set)
    active: dict[int, Tracked] = field(default_factory=dict)
    recent: deque[Tracked] = field(default_factory=lambda: deque(maxlen=RECENT_PER_SESSION))


@dataclass(slots=True, eq=False)
class Tracked:
    """One request, from arrival to its last byte."""

    id: int
    session: Session
    model: str
    stream: bool
    agent: str | None
    started_at: float
    state: str = QUEUED
    state_at: float = 0.0
    attempts: int = 0
    pinned: str | None = None
    hold_until: float = 0.0
    backend: str | None = None
    queue_s: float = 0.0
    # When the current attempt got its slot, and the clocks that measure it.
    dispatched_at: float | None = None
    slot_s: float = 0.0
    contended_s: float = 0.0
    _contention: Callable[[], float] | None = None
    _contended_from: float = 0.0
    effort: str | None = None
    thinking: bool | None = None
    budget: int | None = None
    max_tokens: int | None = None
    first_byte_at: float | None = None
    last_byte_at: float | None = None
    bytes: int = 0
    ended_at: float | None = None
    outcome: str | None = None
    status: int | None = None
    # Why the router itself turned the request away, when it did.
    note: str | None = None
    usage: TokenUsage | None = None
    # A streamed response finishes its own record when the stream ends, which is
    # long after the handler has returned.
    stream_owned: bool = False

    def queued(self, pinned: str | None, hold_s: float) -> None:
        # On a retry, the slot from the previous attempt has already gone back.
        self.release_slot()
        now = time.monotonic()
        self.state = QUEUED
        self.state_at = now
        self.pinned = pinned
        self.hold_until = now + hold_s if pinned is not None else 0.0

    def dispatched(
        self, backend: str, queue_s: float, contention: Callable[[], float] | None = None
    ) -> None:
        now = time.monotonic()
        self.state = PROCESSING
        self.state_at = now
        self.backend = backend
        self.attempts += 1
        self.queue_s += queue_s
        self.dispatched_at = now
        # Read now, so what this request is charged is the stretch it was there for.
        self._contention = contention
        self._contended_from = contention() if contention is not None else 0.0
        self.session.backend = backend

    def release_slot(self) -> None:
        """Stop the slot clocks: the backend has this slot back."""
        if self.dispatched_at is None:
            return
        self.slot_s = self.slot_held()
        self.contended_s = self.contended_held()
        self.dispatched_at = None
        self._contention = None

    def slot_held(self, now: float | None = None) -> float:
        if self.dispatched_at is None:
            return self.slot_s
        return self.slot_s + (now or time.monotonic()) - self.dispatched_at

    def contended_held(self) -> float:
        if self._contention is None:
            return self.contended_s
        return self.contended_s + max(0.0, self._contention() - self._contended_from)

    def tokens_per_s(self) -> float | None:
        """Output speed, measured the way the backend stats measure it: a stream
        from its first byte to its last, since everything before that is queue
        and prefill; a buffered reply over the time it held its slot."""
        usage = self.usage
        if usage is None or not usage.completion_tokens:
            return None
        if self.stream:
            if self.first_byte_at is None or self.last_byte_at is None:
                return None
            span = self.last_byte_at - self.first_byte_at
        else:
            span = self.slot_s
        return round(usage.completion_tokens / span, 1) if span > 0 else None

    def received(self, size: int) -> None:
        now = time.monotonic()
        if self.first_byte_at is None:
            self.first_byte_at = now
            self.state = STREAMING
            self.state_at = now
        self.last_byte_at = now
        self.bytes += size


# Stands in for a session while tracking is off, so callers never branch on it.
_NOBODY = Person(key="", name="", via="address")
_DETACHED = Session(
    key=("", ""), n=0, id="", via="none", person=_NOBODY,
    address="", first_seen=0.0, last_active=0.0,
)


class SessionTracker:
    def __init__(self, config: TrackingConfig) -> None:
        # Least recently active first, so eviction reads from the front.
        self._sessions: OrderedDict[tuple[str, str], Session] = OrderedDict()
        self._people: dict[str, Person] = {}
        # Every name a person answers to -> their key.
        self._alias: dict[str, str] = {}
        self._by_n: dict[int, Session] = {}
        self._active: dict[int, Tracked] = {}
        self._recent: deque[Tracked] = deque(maxlen=RECENT_OVERALL)
        self._request_ids = itertools.count(1)
        self._session_numbers = itertools.count(1)
        self.enabled = True
        # Whether a backend reports a prompt fill in progress. A request sent to
        # it that has heard nothing back is waiting on that fill, not stuck, so it
        # is not flagged. Set by the router; nothing reports fills without it.
        self.prefilling: Callable[[str], bool] = lambda backend: False
        self.reconfigure(config)

    def reconfigure(self, config: TrackingConfig) -> None:
        self.enabled = config.enabled
        self.slow_after_s = config.slow_after_s
        self.stuck_after_s = config.stuck_after_s
        self._retain_s = config.retain_s
        self._max_sessions = config.max_sessions
        # ASGI hands header names over lowercased, as bytes.
        self._user_headers = tuple(h.encode("latin-1", "replace") for h in config.user_headers)
        self._wanted = frozenset((*self._user_headers, _OWUI_NAME, _USER_AGENT))
        if self.enabled:
            self._evict(time.monotonic())
        else:
            # Nothing is recorded while off; don't keep showing what was.
            self._sessions.clear()
            self._people.clear()
            self._alias.clear()
            self._by_n.clear()
            self._active.clear()
            self._recent.clear()

    # ------------------------------------------------------------ request path

    def begin(
        self,
        headers: Iterable[tuple[bytes, bytes]],
        address: str | None,
        body: dict[str, Any],
        model: str,
        explicit: ExplicitSession | None,
        keys: list[str],
    ) -> Tracked:
        now = time.monotonic()
        stream = bool(body.get("stream"))
        if not self.enabled:
            return Tracked(0, _DETACHED, model, stream, None, now)

        # One pass over the raw headers for everything wanted, rather than a
        # lookup -- itself a scan of every header -- per name.
        wanted = self._wanted
        found: dict[bytes, bytes] = {}
        open_webui = False
        for name, value in headers:
            if name in wanted:
                found[name] = value
            if name.startswith(_OWUI_PREFIX):
                open_webui = True

        names: list[str] = []
        for header in self._user_headers:
            value = found.get(header)
            if value:
                cleaned = _clean(value.decode("latin-1"))
                if cleaned and cleaned not in names:
                    names.append(cleaned)
        given = found.get(_OWUI_NAME)
        person = self._person(
            names,
            display=(_clean(given.decode("latin-1")) if given else ""),
            open_webui=open_webui,
            address=address,
        )

        agent = None
        if explicit is not None:
            session_id = explicit.id[:MAX_VALUE_CHARS]
            if explicit.source == CLAUDE_CODE:
                via = CLAUDE_CODE
                agent = explicit.agent[:MAX_VALUE_CHARS] if explicit.agent else None
            else:
                via = "open-webui" if open_webui else "header"
        elif keys:
            session_id, via = inferred_session_id(body, keys), "inferred"
        else:
            session_id, via = "", "none"

        key = (person.key, session_id)
        session = self._sessions.get(key)
        if session is None:
            session = Session(
                key=key,
                n=next(self._session_numbers),
                id=session_id,
                via=via,
                person=person,
                address=address or "",
                first_seen=now,
                last_active=now,
            )
            self._sessions[key] = session
            self._by_n[session.n] = session
            person.sessions += 1
            self._evict(now)
        else:
            session.last_active = now
            self._sessions.move_to_end(key)

        raw_agent = found.get(_USER_AGENT)
        user_agent = raw_agent.decode("latin-1")[:MAX_VALUE_CHARS] if raw_agent else ""
        if user_agent != session.user_agent or not session.client:
            session.user_agent = user_agent
            session.client = (
                "Claude Code" if via == CLAUDE_CODE else client_label(user_agent, open_webui)
            )

        model = model[:MAX_VALUE_CHARS]
        models = session.models
        if model not in models:
            if len(models) >= MAX_MODELS_PER_SESSION:
                models.pop(0)
            models.append(model)
        if agent is not None and len(session.agents) < MAX_AGENTS_PER_SESSION:
            session.agents.add(agent)
        session.requests += 1

        tracked = Tracked(next(self._request_ids), session, model, stream, agent, now, state_at=now)
        tracked.effort, tracked.thinking, tracked.budget, tracked.max_tokens = reasoning_settings(body)
        session.effort, session.thinking = tracked.effort, tracked.thinking
        session.budget, session.max_tokens = tracked.budget, tracked.max_tokens
        session.active[tracked.id] = tracked
        self._active[tracked.id] = tracked
        return tracked

    def _person(
        self, names: list[str], display: str, open_webui: bool, address: str | None
    ) -> Person:
        """Who this request is from, linking the names they arrive under.

        Anything a request says about who sent it -- an Open WebUI email, id and
        name, or whatever a coding agent put in its user header -- is an alias.
        Sharing one makes two identities the same person, even when the link
        only shows up later, which is the usual way round: somebody's agent
        turns up before they open a chat.
        """
        aliases: list[str] = []
        for name in names:
            for alias in aliases_of(name):
                if alias not in aliases:
                    aliases.append(alias)
        if not aliases:
            # Nothing but an address. Never linked to a name: addresses are
            # reassigned, shared, and say nothing about who is behind them.
            shown = address or "unknown"
            key = "ip:" + shown
            person = self._people.get(key)
            if person is None:
                person = self._people[key] = Person(key=key, name=shown, via="address")
            return person

        known: list[Person] = []
        for alias in aliases:
            match = self._people.get(self._alias.get(alias, ""))
            if match is not None and match not in known:
                known.append(match)
        if known:
            person = known[0]
            for other in known[1:]:
                self._absorb(person, other)
        else:
            person = Person(key="u:" + aliases[0], name=display or names[0],
                            via="open-webui" if open_webui else "header")
            self._people[person.key] = person
        for alias in aliases:
            self._alias[alias] = person.key
        person.aliases.update(aliases)

        # A name someone chose beats an address or an id.
        shown = display or names[0]
        if display or (not person.named and _is_handle(shown)):
            person.name, person.named = shown, True
        return person

    def _absorb(self, keeper: Person, other: Person) -> None:
        """Fold one identity into another, now that they are known to be one."""
        for alias in other.aliases:
            self._alias[alias] = keeper.key
        keeper.aliases.update(other.aliases)
        if other.named and not keeper.named:
            keeper.name, keeper.named = other.name, True
        for key, session in [(k, s) for k, s in self._sessions.items() if s.person is other]:
            del self._sessions[key]
            session.person = keeper
            session.key = (keeper.key, session.id)
            existing = self._sessions.get(session.key)
            if existing is None:
                self._sessions[session.key] = session
            else:
                # The same session id under both identities: one conversation.
                self._fold(existing, session)
        self._people.pop(other.key, None)
        keeper.sessions = sum(1 for s in self._sessions.values() if s.person is keeper)

    def _fold(self, keeper: Session, other: Session) -> None:
        for counter in ("requests", "errors", "prompt_tokens", "completion_tokens",
                        "cached_tokens", "reasoning_tokens", "cache_basis",
                        "slot_s", "contended_s", "queued_s"):
            setattr(keeper, counter, getattr(keeper, counter) + getattr(other, counter))
        keeper.last_active = max(keeper.last_active, other.last_active)
        for tracked in other.active.values():
            tracked.session = keeper
            keeper.active[tracked.id] = tracked
        for tracked in other.recent:
            keeper.recent.append(tracked)
        self._by_n.pop(other.n, None)

    def _forget(self, session: Session) -> None:
        """Drop a session, and the person with their last one."""
        del self._by_n[session.n]
        person = session.person
        person.sessions -= 1
        if person.sessions <= 0 and self._people.get(person.key) is person:
            for alias in person.aliases:
                if self._alias.get(alias) == person.key:
                    del self._alias[alias]
            del self._people[person.key]

    def finish(self, tracked: Tracked, status: int | None, outcome: str | None = None) -> None:
        """Record how a request ended. Safe to call more than once."""
        if self._active.pop(tracked.id, None) is None:
            # Already finished, or tracking was switched off while it ran.
            return
        tracked.release_slot()
        now = time.monotonic()
        if outcome is None:
            outcome = CANCELLED if status is None else OK if status < 400 else ERROR
        tracked.ended_at = now
        tracked.status = status
        tracked.outcome = outcome

        session = tracked.session
        session.active.pop(tracked.id, None)
        session.last_active = now
        session.slot_s += tracked.slot_s
        session.contended_s += tracked.contended_s
        session.queued_s += tracked.queue_s
        if outcome == ERROR:
            session.errors += 1
        usage = tracked.usage
        if usage is not None and usage.prompt_tokens >= 0:
            session.prompt_tokens += usage.prompt_tokens
            session.completion_tokens += max(0, usage.completion_tokens)
            if usage.cached_tokens is not None and usage.cached_tokens >= 0:
                session.cached_tokens += min(usage.cached_tokens, usage.prompt_tokens)
                session.cache_basis += usage.prompt_tokens
            if usage.reasoning_tokens:
                session.reasoning_tokens += max(0, usage.reasoning_tokens)
        session.recent.append(tracked)
        self._recent.append(tracked)
        if self._sessions.get(session.key) is session:
            self._sessions.move_to_end(session.key)

    def _evict(self, now: float) -> None:
        """Forget sessions idle past `retain_s`, and the oldest beyond `max_sessions`.

        A session with a request in flight is never forgotten, however old.
        """
        sessions = self._sessions
        cutoff = now - self._retain_s
        for _ in range(len(sessions)):
            key, oldest = next(iter(sessions.items()))
            if len(sessions) <= self._max_sessions and oldest.last_active >= cutoff:
                return
            if oldest.active:
                sessions.move_to_end(key)
                continue
            del sessions[key]
            self._forget(oldest)

    # ---------------------------------------------------------------- snapshot

    def snapshot(self) -> dict[str, Any]:
        """Everything the dashboard shows. O(tracked sessions); never on the request path."""
        now = time.monotonic()
        thresholds = {
            "slow_s": self.slow_after_s,
            "stuck_s": self.stuck_after_s,
            "retain_s": self._retain_s,
        }
        if not self.enabled:
            return {
                "enabled": False, "thresholds": thresholds, "summary": {},
                "in_flight": [], "users": [], "sessions": [], "recent": [],
            }
        self._evict(now)

        in_flight = [self._request_view(t, now) for t in self._active.values()]
        in_flight.sort(key=lambda v: v["waiting_s"], reverse=True)
        by_request = {v["id"]: v for v in in_flight}

        by_state = {QUEUED: 0, HOLDING: 0, PROCESSING: 0, STREAMING: 0}
        slow = stuck = prefilling = 0
        for view in in_flight:
            by_state[view["state"]] += 1
            stuck += view["severity"] == STUCK
            slow += view["severity"] == SLOW
            prefilling += view["prefilling"]

        busy: dict[int, Session] = {}
        for tracked in self._active.values():
            busy[tracked.session.n] = tracked.session
        shown = list(busy.values())
        limit = SNAPSHOT_SESSIONS + len(shown)
        for session in reversed(self._sessions.values()):
            if len(shown) >= limit:
                break
            if session.n not in busy:
                shown.append(session)

        return {
            "enabled": True,
            "thresholds": thresholds,
            "summary": {
                "in_flight": len(in_flight),
                "by_state": by_state,
                "slow": slow,
                "stuck": stuck,
                "prefilling": prefilling,
                "longest_wait_s": in_flight[0]["waiting_s"] if in_flight else None,
                "sessions": len(self._sessions),
                "busy_sessions": len(busy),
            },
            "in_flight": in_flight,
            "users": self._users(now, in_flight),
            "sessions": [self._session_view(s, now, by_request) for s in shown],
            "recent": [
                self._request_view(t, now)
                for t in itertools.islice(reversed(self._recent), SNAPSHOT_RECENT)
            ],
        }

    def session_detail(self, n: int) -> dict[str, Any] | None:
        """One session with its recent requests, for when it is opened up."""
        session = self._by_n.get(n)
        if session is None:
            return None
        now = time.monotonic()
        active = [self._request_view(t, now) for t in session.active.values()]
        view = self._session_view(session, now, {v["id"]: v for v in active})
        view["active"] = active
        view["recent"] = [self._request_view(t, now) for t in reversed(session.recent)]
        view["agent_ids"] = sorted(session.agents)
        view["user_agent"] = session.user_agent
        return view

    def _users(self, now: float, in_flight: list[dict[str, Any]]) -> list[dict[str, Any]]:
        users: dict[str, dict[str, Any]] = {}
        for s in self._sessions.values():
            user = users.get(s.person.key)
            if user is None:
                user = users[s.person.key] = {
                    "user": s.person.key,
                    "name": s.person.name,
                    "via": s.person.via,
                    "clients": [],
                    "addresses": [],
                    "sessions": 0,
                    "busy_sessions": 0,
                    "in_flight": 0,
                    "slow": 0,
                    "stuck": 0,
                    "longest_wait_s": None,
                    "requests": 0,
                    "errors": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "reasoning_tokens": 0,
                    "slot_s": 0.0,
                    "contended_s": 0.0,
                    "queued_s": 0.0,
                    "efforts": [],
                    "thinking": None,
                    "budget": None,
                    "idle_s": now - s.last_active,
                }
            user["sessions"] += 1
            if s.active:
                user["busy_sessions"] += 1
            user["requests"] += s.requests
            user["errors"] += s.errors
            user["prompt_tokens"] += s.prompt_tokens
            user["completion_tokens"] += s.completion_tokens
            user["reasoning_tokens"] += s.reasoning_tokens
            user["slot_s"] += s.slot_s
            user["contended_s"] += s.contended_s
            user["queued_s"] += s.queued_s
            if s.effort and s.effort not in user["efforts"] and len(user["efforts"]) < 4:
                user["efforts"].append(s.effort)
            # Thinking at all outweighs not, and the largest budget asked for stands.
            if s.thinking is not None and not user["thinking"]:
                user["thinking"] = s.thinking
            if s.budget and s.budget > (user["budget"] or 0):
                user["budget"] = s.budget
            user["idle_s"] = min(user["idle_s"], now - s.last_active)
            if s.client and s.client not in user["clients"] and len(user["clients"]) < 4:
                user["clients"].append(s.client)
            if s.address and s.address not in user["addresses"] and len(user["addresses"]) < 4:
                user["addresses"].append(s.address)

        for view in in_flight:
            user = users.get(view["user"])
            if user is None:
                continue
            user["in_flight"] += 1
            user["stuck"] += view["severity"] == STUCK
            user["slow"] += view["severity"] == SLOW
            if user["longest_wait_s"] is None or view["waiting_s"] > user["longest_wait_s"]:
                user["longest_wait_s"] = view["waiting_s"]

        # Whoever has something stuck first, then whoever is busiest.
        # A user's in-flight requests are on their sessions' views, not here.
        for view in in_flight:
            user = users.get(view["user"])
            if user is not None:
                user["slot_s"] += view["slot_s"]
                user["contended_s"] += view["contended_s"]
        ordered = sorted(
            users.values(),
            key=lambda u: (-u["stuck"], -u["slow"], -u["in_flight"], u["idle_s"]),
        )
        for user in ordered:
            for key in ("idle_s", "slot_s", "contended_s", "queued_s"):
                user[key] = _r(user[key])
        return ordered

    def _session_view(
        self, s: Session, now: float, by_request: dict[int, dict[str, Any]]
    ) -> dict[str, Any]:
        last = s.recent[-1] if s.recent else None
        view: dict[str, Any] = {
            "n": s.n,
            "id": s.id,
            "via": s.via,
            "user": s.person.key,
            "user_name": s.person.name,
            "client": s.client,
            "address": s.address,
            "models": list(s.models),
            "backend": s.backend,
            "agents": len(s.agents),
            "requests": s.requests,
            "errors": s.errors,
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "reasoning_tokens": s.reasoning_tokens,
            "cache_rate": (s.cached_tokens / s.cache_basis) if s.cache_basis else None,
            "effort": s.effort,
            "thinking": s.thinking,
            "budget": s.budget,
            "max_tokens": s.max_tokens,
            "queued_s": _r(s.queued_s),
            "first_seen_s": _r(now - s.first_seen),
            "idle_s": _r(now - s.last_active),
            "in_flight": len(s.active),
            "last_outcome": last.outcome if last else None,
            "last_status": last.status if last else None,
            "state": "idle",
            "waiting_s": None,
            "silence_s": None,
            "severity": None,
        }
        # Slots its finished requests held, plus what it is holding right now.
        slot_s, contended_s = s.slot_s, s.contended_s
        # A session is as far along as its most worrying request: the one that
        # has heard nothing for longest.
        worst = None
        for request_id in s.active:
            current = by_request.get(request_id)
            if current is None:
                continue
            slot_s += current["slot_s"]
            contended_s += current["contended_s"]
            if view["waiting_s"] is None or current["waiting_s"] > view["waiting_s"]:
                view["waiting_s"] = current["waiting_s"]
            if worst is None or current["silence_s"] > worst["silence_s"]:
                worst = current
            if SEVERITY_RANK[current["severity"]] > SEVERITY_RANK[view["severity"]]:
                view["severity"] = current["severity"]
        if worst is not None:
            view["state"] = worst["state"]
            view["silence_s"] = worst["silence_s"]
            view["stream"] = worst["stream"]
            view["pinned"] = worst["pinned"]
        view["slot_s"] = _r(slot_s)
        view["contended_s"] = _r(contended_s)
        return view

    def _severity(self, silence_s: float) -> str | None:
        if silence_s >= self.stuck_after_s:
            return STUCK
        if silence_s >= self.slow_after_s:
            return SLOW
        return None

    def _request_view(self, t: Tracked, now: float) -> dict[str, Any]:
        s = t.session
        view: dict[str, Any] = {
            "id": t.id,
            "session": s.n,
            "session_id": s.id,
            "session_via": s.via,
            "user": s.person.key,
            "user_name": s.person.name,
            "client": s.client,
            "agent": t.agent,
            "model": t.model,
            "stream": t.stream,
            "backend": t.backend,
            "attempts": t.attempts,
            "queue_s": _r(t.queue_s),
            "ttft_s": _r(t.first_byte_at - t.started_at) if t.first_byte_at is not None else None,
            "bytes": t.bytes,
            "effort": t.effort,
            "thinking": t.thinking,
            "budget": t.budget,
            "max_tokens": t.max_tokens,
            "slot_s": _r(t.slot_held(now)),
            "contended_s": _r(t.contended_held()),
        }
        if t.ended_at is None:
            state = t.state
            if state == QUEUED and t.pinned is not None and now < t.hold_until:
                state = HOLDING
            heard = t.last_byte_at if t.last_byte_at is not None else t.started_at
            view["state"] = state
            view["pinned"] = t.pinned
            view["waiting_s"] = _r(now - t.started_at)
            view["state_s"] = _r(now - t.state_at)
            view["silence_s"] = _r(now - heard)
            # Nothing back yet from a backend busy filling prompts: its own, or
            # one it is queued behind inside the engine. Slow, but not stuck.
            view["prefilling"] = bool(
                state == PROCESSING and t.first_byte_at is None
                and t.backend is not None and self.prefilling(t.backend)
            )
            view["severity"] = None if view["prefilling"] else self._severity(now - heard)
        else:
            usage = t.usage
            view["state"] = t.outcome
            view["status"] = t.status
            view["note"] = t.note
            view["duration_s"] = _r(t.ended_at - t.started_at)
            view["ended_s"] = _r(now - t.ended_at)
            view["prompt_tokens"] = usage.prompt_tokens if usage else None
            view["completion_tokens"] = usage.completion_tokens if usage else None
            view["cached_tokens"] = usage.cached_tokens if usage else None
            view["reasoning_tokens"] = usage.reasoning_tokens if usage else None
            view["tokens_per_s"] = t.tokens_per_s()
        return view
