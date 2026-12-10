"""CineMatch Flask app.

The chat endpoint turns the user's message into a ``Preferences`` object
via the LLM, merges it with the session's previous preferences, applies
hard filters locally, and returns up to three real films with
catalogue-grounded explanations. The LLM never names films directly.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv
    load_dotenv()  # read .env in the project root, if present
except ImportError:
    pass  # python-dotenv is optional in production (Render injects env vars)

from flask import Flask, jsonify, render_template, request, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from openai import APITimeoutError, OpenAI, OpenAIError

from models.preferences import Preferences, canonical_genre, supported_genres
from models.recommender import MovieRecommender


_LOG = logging.getLogger(__name__)
logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))

MAX_MESSAGE_CHARS = 1000
MAX_HISTORY_TURNS = 10
MODEL_TIMEOUT_SECONDS = 20.0
MODEL_NAME = os.environ.get("CINEMATCH_MODEL", "gpt-4o-mini")

app = Flask(__name__)
app.secret_key = os.environ.get("SESSION_SECRET", "dev_secret_key_change_in_production")

# Trust the X-Forwarded-For header from one proxy hop (Render's edge) so
# rate-limiting keys on the real client IP rather than the load balancer.
try:
    from werkzeug.middleware.proxy_fix import ProxyFix
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)
except Exception:  # pragma: no cover - werkzeug is a Flask dep
    pass

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)

_OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
_openai_client: Optional[OpenAI] = None


def openai_client() -> Optional[OpenAI]:
    """Create the OpenAI client lazily so import-time is cheap and testable."""
    global _openai_client
    if _openai_client is not None:
        return _openai_client
    if not _OPENAI_API_KEY:
        return None
    _openai_client = OpenAI(api_key=_OPENAI_API_KEY, timeout=MODEL_TIMEOUT_SECONDS)
    return _openai_client


recommender = MovieRecommender()


EXAMPLE_PROMPTS: List[Dict[str, str]] = [
    {
        "label": "Comedy like Groundhog Day, pre-2000, no horror",
        "message": "I liked Groundhog Day. Give me another comedy from before 2000, but no horror.",
    },
    {
        "label": "Something thoughtful after a long week",
        "message": "I want something thoughtful and slow. A drama, no thrillers.",
    },
    {
        "label": "Family-friendly adventure",
        "message": "Pick an animated adventure the whole family can watch.",
    },
]


def _system_prompt() -> str:
    genres = ", ".join(supported_genres())
    return (
        "You are CineMatch, a movie recommendation assistant. Your job is to "
        "turn the user's latest message into a JSON preferences object the "
        "backend will use to search the real catalogue. Do NOT name films "
        "yourself; the backend picks them.\n\n"
        "Return strict JSON with these keys (omit values you did not learn):\n"
        "{\n"
        '  "message": "<one short conversational line, no film titles>",\n'
        '  "preferences": {\n'
        '    "required_genres": [],     // genres the user wants\n'
        '    "excluded_genres": [],     // genres to avoid\n'
        '    "year_min": null,          // inclusive\n'
        '    "year_max": null,          // inclusive\n'
        '    "reference_title": null,   // one film the user said they liked\n'
        '    "mood": null,              // optional soft hint\n'
        '    "unknown_titles": [],      // titles the user named but you are unsure of\n'
        '    "unsupported_fields": []   // dimensions we do not support (e.g. "language", "runtime")\n'
        "  },\n"
        '  "recommend": true|false      // true once the backend can search\n'
        "}\n\n"
        f"Allowed genres (use these spellings exactly): {genres}.\n"
        "Decade phrases map to year ranges (e.g. '90s' -> 1990..1999, 'before 2000' -> year_max 1999, "
        "'2000s' -> 2000..2009). When the user changes one preference in a follow-up, set only that "
        "field and leave the rest unspecified so the backend preserves prior constraints."
    )


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat")
def chat():
    return render_template("chat.html", example_prompts=EXAMPLE_PROMPTS)


@app.route("/api/chat", methods=["POST"])
@limiter.limit("20 per minute; 200 per hour")
def chat_api():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or "").strip()
    if not user_message:
        return jsonify({
            "message": "Tell me what kind of film you're in the mood for.",
            "recommend": False,
        })
    if len(user_message) > MAX_MESSAGE_CHARS:
        user_message = user_message[:MAX_MESSAGE_CHARS]

    history: List[Dict[str, str]] = _coerce_history(data.get("history"))
    prior_prefs = Preferences.from_json(session.get("preferences"))

    client = openai_client()
    if client is None:
        return jsonify({
            "message": (
                "The recommendation model isn't configured on this server yet. "
                "Browse the top picks on the home page in the meantime."
            ),
            "recommend": False,
            "clear_recommendations": True,
        })

    messages: List[Dict[str, str]] = [{"role": "system", "content": _system_prompt()}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_message})

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            response_format={"type": "json_object"},
            timeout=MODEL_TIMEOUT_SECONDS,
        )
    except APITimeoutError:
        return jsonify({
            "message": "I'm taking too long to think. Try that again in a moment.",
            "recommend": False,
            "clear_recommendations": True,
        }), 504
    except OpenAIError as exc:
        _LOG.warning("Model call failed: %s", exc.__class__.__name__)
        return jsonify({
            "message": "I hit a snag talking to the model. Give it another try.",
            "recommend": False,
            "clear_recommendations": True,
        }), 502

    raw = response.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {}

    reply = parsed.get("message") or "Here's what I've got."
    update = Preferences.from_json(parsed.get("preferences"))

    # Resolve a reference title to a catalogue id so later turns stay stable.
    if update.reference_title and update.reference_movie_id is None:
        resolved = recommender.resolve_title(update.reference_title)
        if resolved is not None:
            update.reference_movie_id = resolved
        else:
            if update.reference_title not in update.unknown_titles:
                update.unknown_titles.append(update.reference_title)
            update.reference_title = None

    merged = prior_prefs.merge(update)
    session["preferences"] = merged.to_json()

    should_recommend = bool(parsed.get("recommend")) or _has_actionable_filters(merged)

    out: Dict[str, Any] = {
        "message": reply,
        "recommend": bool(should_recommend),
        "preferences": merged.to_json(),
    }

    if should_recommend:
        ref_title = None
        if merged.reference_movie_id is not None:
            ref = recommender.get_movie_by_id(merged.reference_movie_id)
            if ref:
                ref_title = ref.get("title")
        cards, stats = recommender.search(merged, n=3)
        for card in cards:
            card["reason"] = recommender.explain(card, merged, ref_title)
        out["recommendations"] = cards
        out["no_match_explanation"] = _no_match_explanation(merged, stats) if not cards else None
        out["filters_applied"] = _filters_summary(merged, ref_title)
    else:
        out["clear_recommendations"] = True

    if merged.unknown_titles:
        out["unknown_titles"] = merged.unknown_titles
    if merged.unsupported_fields:
        out["unsupported_fields"] = merged.unsupported_fields
    return jsonify(out)


@app.route("/api/chat/reset", methods=["POST"])
def chat_reset():
    session.pop("preferences", None)
    return jsonify({"ok": True})


@app.route("/api/recommendations/top")
def get_top_recommendations():
    n = _clamp_int(request.args.get("n", 20), 1, 50)
    return jsonify(recommender.get_top_rated_movies(n))


@app.route("/api/recommendations/genre")
def get_genre_recommendations():
    genres = [g.strip() for g in (request.args.get("genres") or "").split(",") if g.strip()]
    n = _clamp_int(request.args.get("n", 20), 1, 50)
    min_rating = float(request.args.get("min_rating", 7.0))
    return jsonify(recommender.get_recommendations_by_genres(genres, n, min_rating))


@app.route("/api/recommendations/mood")
def get_mood_recommendations():
    mood = request.args.get("mood", "happy")
    n = _clamp_int(request.args.get("n", 15), 1, 50)
    return jsonify(recommender.get_recommendations_by_mood(mood, n))


@app.route("/api/recommendations/similar/<int:movie_id>")
def get_similar_movies(movie_id: int):
    n = _clamp_int(request.args.get("n", 10), 1, 50)
    return jsonify(recommender.get_content_based_recommendations(movie_id, n))


@app.route("/api/movie/<int:movie_id>")
def get_movie(movie_id: int):
    movie = recommender.get_movie_by_id(movie_id)
    if movie:
        return jsonify(movie)
    return jsonify({"error": "Movie not found"}), 404


@app.route("/api/search")
def search_movies():
    query = request.args.get("q", "")
    n = _clamp_int(request.args.get("n", 20), 1, 50)
    if not query:
        return jsonify([])
    return jsonify(recommender.search_movies(query, n))


@app.route("/api/random")
def get_random():
    n = _clamp_int(request.args.get("n", 10), 1, 50)
    return jsonify(recommender.get_random_movies(n))


@app.route("/api/recommendations/collaborative/<int:user_id>")
def get_collaborative_recommendations_api(user_id: int):
    n = _clamp_int(request.args.get("n", 10), 1, 50)
    return jsonify(recommender.get_collaborative_recommendations(user_id, n))


@app.route("/api/recommendations/hybrid/<int:user_id>")
def get_hybrid_recommendations_api(user_id: int):
    n = _clamp_int(request.args.get("n", 20), 1, 50)
    return jsonify(recommender.get_hybrid_recommendations(user_id, n))


# ---------------------------------------------------------------- helpers


def _coerce_history(raw: Any) -> List[Dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: List[Dict[str, str]] = []
    for item in raw[-(MAX_HISTORY_TURNS * 2):]:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str):
            continue
        out.append({"role": role, "content": content[:MAX_MESSAGE_CHARS]})
    return out


def _clamp_int(value: Any, lo: int, hi: int) -> int:
    try:
        v = int(value)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, v))


def _has_actionable_filters(prefs: Preferences) -> bool:
    return any([
        prefs.required_genres,
        prefs.excluded_genres,
        prefs.year_min is not None,
        prefs.year_max is not None,
        prefs.reference_movie_id is not None,
        prefs.mood,
    ])


def _no_match_explanation(prefs: Preferences, stats: Dict[str, int]) -> Dict[str, Any]:
    applied: List[str] = []
    if prefs.required_genres:
        applied.append(f"genres include {', '.join(prefs.required_genres)}")
    if prefs.excluded_genres:
        applied.append(f"excluding {', '.join(prefs.excluded_genres)}")
    if prefs.year_min is not None or prefs.year_max is not None:
        lo = prefs.year_min if prefs.year_min is not None else "any"
        hi = prefs.year_max if prefs.year_max is not None else "any"
        applied.append(f"year {lo}-{hi}")
    if prefs.reference_movie_id is not None:
        applied.append("similar to your reference film")

    # Pick the single filter that cut the most candidates as the one to relax.
    suggestion: Optional[str] = None
    biggest_drop = 0
    previous = stats.get("start", 0)
    for key, label in [
        ("after_required_genres", "the required-genre filter"),
        ("after_excluded_genres", "the excluded-genre filter"),
        ("after_year", "the year range"),
        ("after_excluded_ids", "the exclusion list"),
    ]:
        if key not in stats:
            continue
        drop = max(0, previous - stats[key])
        if drop > biggest_drop:
            biggest_drop = drop
            suggestion = label
        previous = stats[key]
    return {
        "applied": applied,
        "suggest_relax": suggestion,
    }


def _filters_summary(prefs: Preferences, ref_title: Optional[str]) -> Dict[str, Any]:
    return {
        "required_genres": prefs.required_genres,
        "excluded_genres": prefs.excluded_genres,
        "year_min": prefs.year_min,
        "year_max": prefs.year_max,
        "reference_title": ref_title,
    }


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG") == "1"
    port = int(os.environ.get("PORT", "5050"))
    app.run(host="0.0.0.0", port=port, debug=debug)
