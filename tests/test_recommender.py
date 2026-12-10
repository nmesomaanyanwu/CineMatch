import os

import pytest

from models.preferences import Preferences
from models.recommender import MovieRecommender


@pytest.fixture(scope="module")
def recommender():
    path = os.path.join(os.path.dirname(__file__), "..", "data", "movies_real.csv")
    return MovieRecommender(data_path=os.path.normpath(path))


def test_catalogue_loaded(recommender):
    # Fixture: curated real catalogue of 50 films.
    assert len(recommender.df) == 50
    assert recommender.get_movie_by_id(40)["title"] == "Groundhog Day"


def test_resolve_title_exact_and_case_insensitive(recommender):
    assert recommender.resolve_title("Groundhog Day") == 40
    assert recommender.resolve_title("groundhog day") == 40
    assert recommender.resolve_title("Not A Real Film") is None


def test_year_upper_bound_is_inclusive_and_excludes_newer(recommender):
    prefs = Preferences(
        required_genres=["Comedy"],
        excluded_genres=["Horror"],
        year_max=1999,
        reference_movie_id=40,
    )
    cards, _stats = recommender.search(prefs, n=3)
    assert cards, "expected at least one pre-2000 comedy similar to Groundhog Day"
    for card in cards:
        assert card["year"] <= 1999
        assert "Comedy" in card["genres"].split("|")
        assert "Horror" not in card["genres"].split("|")
        assert card["movie_id"] != 40  # reference film excluded


def test_follow_up_decade_switch_preserves_other_constraints(recommender):
    prior = Preferences(
        required_genres=["Comedy"],
        excluded_genres=["Horror"],
        year_max=1999,
        reference_movie_id=40,
    )
    # "Actually, make it from the 2000s."
    update = Preferences(year_min=2000, year_max=2009)
    merged = prior.merge(update)
    cards, _stats = recommender.search(merged, n=3)
    for card in cards:
        assert 2000 <= card["year"] <= 2009
        assert "Comedy" in card["genres"].split("|")
        assert "Horror" not in card["genres"].split("|")
        assert card["movie_id"] != 40


def test_impossible_constraints_return_empty(recommender):
    # Horror required AND excluded -> nothing qualifies.
    prefs = Preferences(required_genres=["Horror"], excluded_genres=["Horror"])
    cards, stats = recommender.search(prefs, n=3)
    assert cards == []
    assert stats["after_excluded_genres"] == 0


def test_excluded_ids_are_honoured(recommender):
    prefs = Preferences(
        required_genres=["Drama"],
        excluded_movie_ids=[1],  # Shawshank
    )
    cards, _stats = recommender.search(prefs, n=5)
    assert all(c["movie_id"] != 1 for c in cards)


def test_results_are_distinct(recommender):
    prefs = Preferences(required_genres=["Drama"])
    cards, _stats = recommender.search(prefs, n=5)
    ids = [c["movie_id"] for c in cards]
    assert len(ids) == len(set(ids))


def test_no_dense_similarity_matrix_at_startup(recommender):
    # The optimised recommender should not build an N x N matrix at init.
    assert not hasattr(recommender, "cosine_sim") or getattr(recommender, "cosine_sim", None) is None


def test_collaborative_data_is_lazy(recommender):
    assert recommender._user_movie_matrix is None
    recs = recommender.get_collaborative_recommendations(user_id=0, n=3)
    assert recommender._user_movie_matrix is not None
    assert len(recs) >= 1


def test_explain_uses_catalogue_facts(recommender):
    prefs = Preferences(required_genres=["Comedy"], reference_movie_id=40)
    cards, _stats = recommender.search(prefs, n=3)
    ref = recommender.get_movie_by_id(40)
    for card in cards:
        reason = recommender.explain(card, prefs, ref["title"])
        # Every explanation should at least mention the year (a catalogue fact).
        assert str(card["year"]) in reason
