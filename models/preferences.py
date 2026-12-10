"""Structured user preferences for CineMatch chat.

A ``Preferences`` object captures everything the backend needs to run a
recommendation: genres in/out, year range, films to avoid, and an optional
reference film the user liked. ``Preferences.merge`` applies the next turn's
changes while preserving unchanged constraints (so "actually, from the 2000s"
keeps the comedy preference and horror exclusion from the previous turn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Set


_SUPPORTED_GENRES: Set[str] = {
    "Action", "Adventure", "Animation", "Biography", "Comedy", "Crime",
    "Documentary", "Drama", "Family", "Fantasy", "History", "Horror",
    "Music", "Musical", "Mystery", "Romance", "Sci-Fi", "Sport",
    "Thriller", "War", "Western",
}

_GENRE_ALIASES = {
    "sci fi": "Sci-Fi", "scifi": "Sci-Fi", "science fiction": "Sci-Fi",
    "rom com": "Romance", "romcom": "Romance",
    "doc": "Documentary", "docs": "Documentary",
    "bio": "Biography",
}


def canonical_genre(name: str) -> Optional[str]:
    if not name:
        return None
    key = name.strip().lower()
    if key in _GENRE_ALIASES:
        return _GENRE_ALIASES[key]
    for g in _SUPPORTED_GENRES:
        if g.lower() == key:
            return g
    return None


def supported_genres() -> List[str]:
    return sorted(_SUPPORTED_GENRES)


@dataclass
class Preferences:
    """Hard filters the retrieval step applies, plus a soft mood hint.

    Every field is independently updatable: ``merge`` replaces fields the new
    turn specified and leaves the rest alone.
    """

    required_genres: List[str] = field(default_factory=list)
    excluded_genres: List[str] = field(default_factory=list)
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    excluded_movie_ids: List[int] = field(default_factory=list)
    reference_movie_id: Optional[int] = None
    reference_title: Optional[str] = None
    mood: Optional[str] = None
    unknown_titles: List[str] = field(default_factory=list)
    unsupported_fields: List[str] = field(default_factory=list)

    def with_excluded(self, movie_id: int) -> "Preferences":
        if movie_id in self.excluded_movie_ids:
            return self
        return Preferences(
            required_genres=list(self.required_genres),
            excluded_genres=list(self.excluded_genres),
            year_min=self.year_min,
            year_max=self.year_max,
            excluded_movie_ids=self.excluded_movie_ids + [movie_id],
            reference_movie_id=self.reference_movie_id,
            reference_title=self.reference_title,
            mood=self.mood,
            unknown_titles=list(self.unknown_titles),
            unsupported_fields=list(self.unsupported_fields),
        )

    def merge(self, update: "Preferences") -> "Preferences":
        """Return self updated with every field the next turn specified.

        A field counts as "specified" when the next turn set a non-empty value
        for it. Lists replace rather than accumulate (except
        ``excluded_movie_ids``, which grow); unspecified fields carry forward.
        """
        return Preferences(
            required_genres=update.required_genres or list(self.required_genres),
            excluded_genres=update.excluded_genres or list(self.excluded_genres),
            year_min=update.year_min if update.year_min is not None else self.year_min,
            year_max=update.year_max if update.year_max is not None else self.year_max,
            excluded_movie_ids=_merge_unique(
                self.excluded_movie_ids, update.excluded_movie_ids
            ),
            reference_movie_id=(
                update.reference_movie_id
                if update.reference_movie_id is not None
                else self.reference_movie_id
            ),
            reference_title=(
                update.reference_title
                if update.reference_title is not None
                else self.reference_title
            ),
            mood=update.mood if update.mood else self.mood,
            unknown_titles=list(update.unknown_titles),
            unsupported_fields=list(update.unsupported_fields),
        )

    def to_json(self) -> dict:
        return {
            "required_genres": self.required_genres,
            "excluded_genres": self.excluded_genres,
            "year_min": self.year_min,
            "year_max": self.year_max,
            "excluded_movie_ids": self.excluded_movie_ids,
            "reference_movie_id": self.reference_movie_id,
            "reference_title": self.reference_title,
            "mood": self.mood,
            "unknown_titles": self.unknown_titles,
            "unsupported_fields": self.unsupported_fields,
        }

    @classmethod
    def from_json(cls, data: Optional[dict]) -> "Preferences":
        if not isinstance(data, dict):
            return cls()
        return cls(
            required_genres=_clean_genres(data.get("required_genres")),
            excluded_genres=_clean_genres(data.get("excluded_genres")),
            year_min=_clean_year(data.get("year_min")),
            year_max=_clean_year(data.get("year_max")),
            excluded_movie_ids=_clean_int_list(data.get("excluded_movie_ids")),
            reference_movie_id=_clean_optional_int(data.get("reference_movie_id")),
            reference_title=_clean_str(data.get("reference_title")),
            mood=_clean_str(data.get("mood")),
            unknown_titles=_clean_str_list(data.get("unknown_titles")),
            unsupported_fields=_clean_str_list(data.get("unsupported_fields")),
        )


def _merge_unique(a: Iterable[int], b: Iterable[int]) -> List[int]:
    out: List[int] = []
    seen: Set[int] = set()
    for src in (a, b):
        for v in src:
            if v not in seen:
                out.append(v)
                seen.add(v)
    return out


def _clean_genres(values) -> List[str]:
    if not isinstance(values, list):
        return []
    out: List[str] = []
    for v in values:
        if isinstance(v, str):
            canon = canonical_genre(v)
            if canon and canon not in out:
                out.append(canon)
    return out


def _clean_year(value) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        y = int(value)
    except (TypeError, ValueError):
        return None
    if y < 1850 or y > 2100:
        return None
    return y


def _clean_int_list(values) -> List[int]:
    if not isinstance(values, list):
        return []
    out: List[int] = []
    for v in values:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def _clean_optional_int(value) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_str(value) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _clean_str_list(values) -> List[str]:
    if not isinstance(values, list):
        return []
    return [v.strip() for v in values if isinstance(v, str) and v.strip()]
