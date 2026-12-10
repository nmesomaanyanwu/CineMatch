"""End-to-end tests of /api/chat that stub out the OpenAI client.

The stub returns a canned ``preferences`` block, so each test exercises the
real retrieval, merge, explanation, and session-state logic without
touching the paid model.
"""

import json
from typing import Any, Dict, List

import pytest

import app as app_module


class _StubResponse:
    def __init__(self, payload: Dict[str, Any]):
        self.choices = [type("C", (), {"message": type("M", (), {"content": json.dumps(payload)})})]


class _StubClient:
    def __init__(self, scripted: List[Dict[str, Any]]):
        self.scripted = list(scripted)
        self.chat = type("Chat", (), {"completions": self})

    def create(self, **_kwargs):  # type: ignore[override]
        if not self.scripted:
            raise AssertionError("no scripted responses left")
        return _StubResponse(self.scripted.pop(0))


@pytest.fixture
def client(monkeypatch):
    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


def test_single_turn_comedy_pre_2000(client, monkeypatch):
    stub = _StubClient([
        {
            "message": "On it.",
            "preferences": {
                "required_genres": ["Comedy"],
                "excluded_genres": ["Horror"],
                "year_max": 1999,
                "reference_title": "Groundhog Day",
            },
            "recommend": True,
        }
    ])
    monkeypatch.setattr(app_module, "openai_client", lambda: stub)

    resp = client.post("/api/chat", json={
        "message": "I liked Groundhog Day. Give me another comedy from before 2000, but no horror.",
        "history": [],
    })
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["recommend"] is True
    assert "recommendations" in data and len(data["recommendations"]) >= 1
    for card in data["recommendations"]:
        assert card["year"] <= 1999
        assert "Comedy" in card["genres"].split("|")
        assert "Horror" not in card["genres"].split("|")
        assert card["movie_id"] != 40  # reference excluded
        assert card["reason"]
    assert data["preferences"]["reference_movie_id"] == 40


def test_follow_up_preserves_other_constraints(client, monkeypatch):
    stub = _StubClient([
        # Turn 1: full constraints
        {
            "message": "Sure.",
            "preferences": {
                "required_genres": ["Comedy"],
                "excluded_genres": ["Horror"],
                "year_max": 1999,
                "reference_title": "Groundhog Day",
            },
            "recommend": True,
        },
        # Turn 2: only the decade changes
        {
            "message": "Switching decades.",
            "preferences": {
                "year_min": 2000,
                "year_max": 2009,
            },
            "recommend": True,
        },
    ])
    monkeypatch.setattr(app_module, "openai_client", lambda: stub)

    r1 = client.post("/api/chat", json={
        "message": "I liked Groundhog Day. Comedy from before 2000, no horror.",
        "history": [],
    })
    assert r1.status_code == 200

    r2 = client.post("/api/chat", json={
        "message": "Actually, make it from the 2000s.",
        "history": [
            {"role": "user", "content": "I liked Groundhog Day. Comedy from before 2000, no horror."},
            {"role": "assistant", "content": "Sure."},
        ],
    })
    assert r2.status_code == 200
    data = r2.get_json()
    prefs = data["preferences"]
    assert prefs["required_genres"] == ["Comedy"]
    assert prefs["excluded_genres"] == ["Horror"]
    assert prefs["year_min"] == 2000
    assert prefs["year_max"] == 2009
    assert prefs["reference_movie_id"] == 40
    for card in data["recommendations"]:
        assert 2000 <= card["year"] <= 2009
        assert "Comedy" in card["genres"].split("|")
        assert "Horror" not in card["genres"].split("|")


def test_no_matches_offers_relaxation(client, monkeypatch):
    stub = _StubClient([
        {
            "message": "Narrow set.",
            "preferences": {
                "required_genres": ["Horror"],
                "excluded_genres": ["Horror"],
            },
            "recommend": True,
        }
    ])
    monkeypatch.setattr(app_module, "openai_client", lambda: stub)

    resp = client.post("/api/chat", json={"message": "impossible", "history": []})
    data = resp.get_json()
    assert data["recommend"] is True
    assert data.get("recommendations", []) == []
    assert data["no_match_explanation"]["suggest_relax"]


def test_unknown_title_is_reported(client, monkeypatch):
    stub = _StubClient([
        {
            "message": "Which?",
            "preferences": {
                "required_genres": ["Comedy"],
                "reference_title": "Nonexistent Flick",
            },
            "recommend": True,
        }
    ])
    monkeypatch.setattr(app_module, "openai_client", lambda: stub)

    resp = client.post("/api/chat", json={"message": "something like Nonexistent Flick", "history": []})
    data = resp.get_json()
    assert "Nonexistent Flick" in data.get("unknown_titles", [])
    assert data["preferences"]["reference_movie_id"] is None


def test_missing_api_key_returns_friendly_message(client, monkeypatch):
    monkeypatch.setattr(app_module, "openai_client", lambda: None)
    resp = client.post("/api/chat", json={"message": "hi", "history": []})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["recommend"] is False
    assert "model" in data["message"].lower()


def test_empty_message_does_not_call_model(client, monkeypatch):
    called = {"n": 0}

    def _should_not_run():
        called["n"] += 1
        return None

    monkeypatch.setattr(app_module, "openai_client", _should_not_run)
    resp = client.post("/api/chat", json={"message": "   ", "history": []})
    assert resp.status_code == 200
    assert called["n"] == 0


def test_history_is_bounded(client, monkeypatch):
    # Long history should be truncated to <= MAX_HISTORY_TURNS * 2 entries.
    import app as app_module_local
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(60)]
    truncated = app_module_local._coerce_history(history)
    assert len(truncated) <= app_module_local.MAX_HISTORY_TURNS * 2
