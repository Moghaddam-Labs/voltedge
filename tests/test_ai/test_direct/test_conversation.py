"""
A whole conversation with a pretend Anthropic API.

It refuses requests without the right key, as the real one does. Dry-run tests
can't catch a missing key or a tool that finds no data, because they never get that far.
"""

from __future__ import annotations

import json

import httpx
import pytest

import voltedge.ai.assistant as assistant_module
import voltedge.ai.direct as direct
from voltedge.ai.assistant import EnergyAssistant

KEY = "test-key"
ASKS_FOR_TOOLS = {
    "stop_reason": "tool_use",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "abc"},
        {"type": "tool_use", "id": "t1", "name": "get_peak_hours", "input": {"site_id": "A"}},
        {"type": "tool_use", "id": "t2", "name": "get_anomalies", "input": {}},
    ],
}
ANSWERS = {
    "stop_reason": "end_turn",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "def"},
        {"type": "text", "text": "Usage peaks at 14:00."},
    ],
}


class FakeExecutor:
    def execute(self, name, arguments):
        return {"tool": name, **arguments}


@pytest.fixture
def requests(monkeypatch):
    """The requests sent to the pretend API."""
    sent: list[dict] = []

    def reply(request: httpx.Request) -> httpx.Response:
        if request.headers.get("x-api-key") != KEY:
            return httpx.Response(401, json={"error": {"type": "authentication_error"}})
        sent.append(json.loads(request.content))
        return httpx.Response(200, json=ASKS_FOR_TOOLS if len(sent) == 1 else ANSWERS)

    client = httpx.Client
    monkeypatch.setattr(
        assistant_module.httpx,
        "Client",
        lambda **options: client(transport=httpx.MockTransport(reply), **options),
    )
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    return sent


def test_answers_a_question_using_tools(requests):
    answer = EnergyAssistant(executor=FakeExecutor()).chat("When do we peak?")
    assert answer == "Usage peaks at 14:00."
    assert len(requests) == 2


def test_sends_back_claudes_turn_unchanged_and_all_results_together(requests):
    EnergyAssistant(executor=FakeExecutor()).chat("When do we peak?")
    question, claude, results = requests[1]["messages"]
    assert question == {"role": "user", "content": "When do we peak?"}
    assert claude["content"] == ASKS_FOR_TOOLS["content"]
    assert [block["tool_use_id"] for block in results["content"]] == ["t1", "t2"]


def test_tells_claude_the_date_and_keeps_it_the_same(requests):
    EnergyAssistant(executor=FakeExecutor()).chat("What happened last Thursday?")
    assert "This conversation started on" in requests[0]["system"]
    assert requests[0]["system"] == requests[1]["system"]


def test_streaming_uses_tools_too(requests):
    answer = "".join(EnergyAssistant(executor=FakeExecutor()).stream_chat("When do we peak?"))
    assert answer == "Usage peaks at 14:00."


def test_a_wrong_key_is_explained(requests, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "wrong")
    with pytest.raises(httpx.HTTPStatusError) as error:
        EnergyAssistant(executor=FakeExecutor()).chat("Hello")
    assert "didn't accept the API key" in direct.explain_error(error.value)


@pytest.mark.parametrize(
    ("code", "words"), [(404, "VOLTEDGE_AI_MODEL"), (429, "usage limit"), (529, "having trouble")]
)
def test_other_failures_are_explained(code, words):
    request = httpx.Request("POST", "https://example.com")
    error = httpx.HTTPStatusError("", request=request, response=httpx.Response(code))
    assert words in direct.explain_error(error)


def test_unexpected_errors_dont_show_their_details():
    assert "secret" not in direct.explain_error(RuntimeError("secret"))


def test_the_dashboard_assistant_uses_the_database(monkeypatch):
    from voltedge.db.store import DatabaseStore

    direct._get_assistant.cache_clear()
    assert isinstance(direct._get_assistant()._executor._store, DatabaseStore)
    direct._get_assistant.cache_clear()


# ── What the dashboard shows ─────────────────────────────────────────────────


@pytest.fixture
def send():
    """The dashboard's own function for the Send button."""
    import dash

    from voltedge.dashboard.ai_panel import register_ai_callbacks

    app = dash.Dash(__name__, suppress_callback_exceptions=True)
    register_ai_callbacks(app)
    callbacks = app.callback_map or {}
    callbacks = {**callbacks, **dash._callback.GLOBAL_CALLBACK_MAP}
    name = next(key for key in callbacks if "ai-chat-history.children" in key)
    return callbacks[name]["callback"].__wrapped__


def test_dashboard_shows_the_answer(send, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(direct, "chat", lambda text, session: ("Usage peaks at 14:00.", "s1"))
    history, _, session, _ = send(1, "When do we peak?", [], None)
    assert "Usage peaks at 14:00." in str(history[-1])
    assert session == "s1"


def test_dashboard_says_what_went_wrong_when_a_key_is_set(send, monkeypatch):
    def refuse(text, session):
        request = httpx.Request("POST", "https://example.com")
        raise httpx.HTTPStatusError("", request=request, response=httpx.Response(401))

    monkeypatch.setenv("ANTHROPIC_API_KEY", "wrong")
    monkeypatch.setattr(direct, "chat", refuse)
    history, *_ = send(1, "Hello", [], None)
    assert "accept the API key" in str(history[-1])
    assert "sk-ant-your-key-here" not in str(history[-1])


def test_losing_the_connection_is_explained(send, monkeypatch):
    def drop(text, session):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    monkeypatch.setattr(direct, "chat", drop)
    history, *_ = send(1, "Hello", [], None)
    assert "couldn't reach Anthropic" in str(history[-1])
    assert "8000" not in str(history[-1])
