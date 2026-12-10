from models.preferences import Preferences, canonical_genre


def test_canonical_genre_handles_common_aliases():
    assert canonical_genre("sci fi") == "Sci-Fi"
    assert canonical_genre("SCI-FI") == "Sci-Fi"
    assert canonical_genre("rom com") == "Romance"
    assert canonical_genre("space opera") is None


def test_from_json_cleans_bad_input():
    prefs = Preferences.from_json({
        "required_genres": ["Comedy", "nonsense", "comedy"],  # dedup + ignore unknown
        "excluded_genres": ["Horror", 42],
        "year_min": "1990",
        "year_max": 2200,  # out of range -> None
        "excluded_movie_ids": [1, "2", "x"],
        "reference_movie_id": "40",
        "mood": "  nostalgic  ",
    })
    assert prefs.required_genres == ["Comedy"]
    assert prefs.excluded_genres == ["Horror"]
    assert prefs.year_min == 1990
    assert prefs.year_max is None
    assert prefs.excluded_movie_ids == [1, 2]
    assert prefs.reference_movie_id == 40
    assert prefs.mood == "nostalgic"


def test_merge_preserves_unspecified_fields():
    prior = Preferences(
        required_genres=["Comedy"],
        excluded_genres=["Horror"],
        year_max=1999,
        reference_movie_id=40,
        reference_title="Groundhog Day",
    )
    # Follow-up changes only the year range.
    update = Preferences(year_min=2000, year_max=2009)
    merged = prior.merge(update)
    assert merged.required_genres == ["Comedy"]
    assert merged.excluded_genres == ["Horror"]
    assert merged.year_min == 2000
    assert merged.year_max == 2009
    assert merged.reference_movie_id == 40
    assert merged.reference_title == "Groundhog Day"


def test_merge_accumulates_excluded_ids():
    prior = Preferences(excluded_movie_ids=[1, 2])
    update = Preferences(excluded_movie_ids=[2, 3])
    merged = prior.merge(update)
    assert merged.excluded_movie_ids == [1, 2, 3]
