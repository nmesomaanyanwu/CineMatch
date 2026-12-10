"""CineMatch recommendation engine.

Content-based ranking uses a sparse TF-IDF matrix and scores a single
reference film against the candidates that survive the user's hard filters;
no dense O(N^2) similarity matrix is built at startup. Collaborative-
filtering state (the 1000-user synthetic rating matrix) is built on first
use, not at import time, so the hot chat path stays fast.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, linear_kernel

from .preferences import Preferences, canonical_genre


_LOG = logging.getLogger(__name__)
_CARD_FIELDS = [
    "movie_id", "title", "genres", "rating", "year",
    "description", "director", "cast", "poster_url", "trailer_link",
]


class MovieRecommender:
    """Content-first recommender with optional lazy collaborative filtering."""

    def __init__(self, data_path: str = "data/movies_real.csv"):
        self.data_path = data_path
        self.df: pd.DataFrame = pd.DataFrame()
        self.tfidf_matrix = None
        self._id_to_row: Dict[int, int] = {}
        self._title_to_id: Dict[str, int] = {}
        self._user_movie_matrix: Optional[np.ndarray] = None
        self._user_similarity: Optional[np.ndarray] = None
        self.load_and_process_data(data_path)

    # ------------------------------------------------------------------ data
    def load_and_process_data(self, data_path: str) -> None:
        if not os.path.exists(data_path):
            # Backward compatibility: fall back to the full catalogue if the
            # curated real file is missing (e.g. an older checkout).
            legacy = os.path.join(os.path.dirname(data_path) or ".", "movies.csv")
            if os.path.exists(legacy):
                data_path = legacy
            else:
                raise FileNotFoundError(data_path)

        df = pd.read_csv(data_path)
        df["movie_id"] = df["movie_id"].astype(int)
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

        df = df.dropna(subset=["title", "genres", "description"]).reset_index(drop=True)
        df["genres"] = df["genres"].fillna("")
        df["description"] = df["description"].fillna("")
        df["director"] = df["director"].fillna("Unknown")
        df["cast"] = df["cast"].fillna("Unknown")

        df["genre_list"] = df["genres"].map(_split_pipe)
        df["combined_features"] = (
            df["genres"].str.replace("|", " ", regex=False) + " "
            + df["description"] + " "
            + df["director"] + " "
            + df["cast"]
        )

        self.df = df
        self._id_to_row = {int(mid): i for i, mid in enumerate(df["movie_id"])}
        self._title_to_id = {}
        for mid, title in zip(df["movie_id"], df["title"]):
            if isinstance(title, str):
                self._title_to_id[title.lower()] = int(mid)
        self._build_tfidf()

    def _build_tfidf(self) -> None:
        tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = tfidf.fit_transform(self.df["combined_features"])

    # ------------------------------------------------------- title resolution
    def resolve_title(self, title: str) -> Optional[int]:
        if not isinstance(title, str) or not title.strip():
            return None
        key = title.strip().lower()
        if key in self._title_to_id:
            return self._title_to_id[key]
        matches = self.df[self.df["title"].str.lower() == key]
        if not matches.empty:
            return int(matches.iloc[0]["movie_id"])
        # Loose contains fallback (fuzzy-adjacent): pick the highest-rated hit.
        contains = self.df[self.df["title"].str.lower().str.contains(
            re.escape(key), na=False
        )]
        if not contains.empty:
            best = contains.sort_values("rating", ascending=False).iloc[0]
            return int(best["movie_id"])
        return None

    # ----------------------------------------------------------- structured
    def search(self, prefs: Preferences, n: int = 3) -> Tuple[List[dict], Dict[str, int]]:
        """Apply hard filters and rank by similarity to the reference film.

        Returns (cards, stats). ``stats`` reports how many candidates each
        filter left, so the UI can tell the user which constraint ran out.
        """
        df = self.df
        start = len(df)
        stats = {"start": start}

        if prefs.required_genres:
            mask = df["genre_list"].apply(
                lambda gs: all(g in gs for g in prefs.required_genres)
            )
            df = df[mask]
        stats["after_required_genres"] = len(df)

        if prefs.excluded_genres:
            mask = df["genre_list"].apply(
                lambda gs: not any(g in gs for g in prefs.excluded_genres)
            )
            df = df[mask]
        stats["after_excluded_genres"] = len(df)

        if prefs.year_min is not None:
            df = df[df["year"].notna() & (df["year"] >= prefs.year_min)]
        if prefs.year_max is not None:
            df = df[df["year"].notna() & (df["year"] <= prefs.year_max)]
        stats["after_year"] = len(df)

        excluded = set(prefs.excluded_movie_ids or [])
        if prefs.reference_movie_id is not None:
            excluded.add(prefs.reference_movie_id)
        if excluded:
            df = df[~df["movie_id"].isin(excluded)]
        stats["after_excluded_ids"] = len(df)

        if df.empty:
            return [], stats

        candidate_rows = [self._id_to_row[int(mid)] for mid in df["movie_id"]]

        if prefs.reference_movie_id is not None and prefs.reference_movie_id in self._id_to_row:
            scores = self._similarity_against(prefs.reference_movie_id, candidate_rows)
        else:
            scores = df["rating"].fillna(0.0).to_numpy()

        # Tie-break by ascending movie_id (documented, deterministic).
        order = np.lexsort((df["movie_id"].to_numpy(), -scores))
        picked = order[:n]
        cards: List[dict] = []
        for idx in picked:
            row = df.iloc[int(idx)]
            cards.append(self._card(row, score=float(scores[int(idx)])))
        stats["returned"] = len(cards)
        return cards, stats

    def _similarity_against(self, reference_id: int, candidate_rows: Sequence[int]) -> np.ndarray:
        """Cosine similarity between one reference vector and N candidate rows."""
        if not candidate_rows:
            return np.zeros(0)
        assert self.tfidf_matrix is not None
        ref_row = self._id_to_row[reference_id]
        ref_vec = self.tfidf_matrix[ref_row]
        cands = self.tfidf_matrix[list(candidate_rows)]
        # linear_kernel on L2-normalized TF-IDF rows is cosine similarity.
        sims = linear_kernel(cands, ref_vec).ravel()
        return sims

    # ------------------------------------------------- explanations for cards
    @staticmethod
    def explain(card: dict, prefs: Preferences, reference_title: Optional[str]) -> str:
        """Short reason grounded in the card's own metadata."""
        parts: List[str] = []
        genres = (card.get("genres") or "").split("|")
        genres = [g for g in genres if g]
        if reference_title and card.get("similarity_score", 0) > 0:
            if genres:
                parts.append(f"Shares {_join_genres(genres)} with {reference_title}.")
            else:
                parts.append(f"Picks up on themes from {reference_title}.")
        elif prefs.required_genres and genres:
            parts.append(f"{_join_genres(prefs.required_genres)} — matches your pick.")
        elif genres:
            parts.append(f"{_join_genres(genres)}.")
        year = card.get("year")
        if year:
            parts.append(f"Released {year}.")
        rating = card.get("rating")
        if rating:
            parts.append(f"Rated {rating}/10.")
        return " ".join(parts)

    def _card(self, row: pd.Series, score: Optional[float] = None) -> dict:
        card: dict = {}
        for col in _CARD_FIELDS:
            val = row.get(col) if col in row else None
            if isinstance(val, (pd.Timestamp,)):
                val = str(val)
            if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
                card[col] = None
                continue
            # Coerce numpy scalars so Flask's JSON encoder is happy.
            if isinstance(val, np.integer):
                card[col] = int(val)
            elif isinstance(val, np.floating):
                card[col] = float(val)
            else:
                card[col] = val
        if card.get("year") is not None:
            try:
                card["year"] = int(card["year"])
            except (TypeError, ValueError):
                pass
        if score is not None:
            card["similarity_score"] = float(score)
        return card

    # -------------------------------------------- legacy / browsing endpoints
    def get_content_based_recommendations(self, movie_id: int, n: int = 10) -> List[dict]:
        if movie_id not in self._id_to_row:
            return []
        candidate_rows = [i for i in range(len(self.df)) if i != self._id_to_row[movie_id]]
        scores = self._similarity_against(movie_id, candidate_rows)
        order = np.argsort(-scores)[:n]
        results: List[dict] = []
        for pos in order:
            row_idx = candidate_rows[int(pos)]
            card = self._card(self.df.iloc[row_idx], score=float(scores[int(pos)]))
            results.append(card)
        return results

    def get_recommendations_by_genres(self, genres_list: Iterable[str], n: int = 20,
                                      min_rating: float = 7.0) -> List[dict]:
        if not genres_list:
            return self.get_top_rated_movies(n)
        genres = [canonical_genre(g) or g for g in genres_list]
        pattern = "|".join(re.escape(g) for g in genres)
        filtered = self.df[self.df["genres"].str.contains(pattern, case=False, na=False)]
        filtered = filtered[filtered["rating"].fillna(0) >= min_rating]
        top = filtered.nlargest(n, "rating")
        return [self._card(r) for _, r in top.iterrows()]

    def get_recommendations_by_mood(self, mood: str, n: int = 15) -> List[dict]:
        mapping = {
            "happy": ["Comedy", "Romance", "Animation", "Family", "Adventure"],
            "sad": ["Drama", "Romance"],
            "excited": ["Action", "Adventure", "Thriller", "Sci-Fi"],
            "relaxed": ["Comedy", "Romance", "Animation", "Family"],
            "scared": ["Horror", "Thriller", "Mystery"],
            "motivated": ["Biography", "Sport", "Drama"],
            "thoughtful": ["Drama", "Mystery", "Sci-Fi", "Biography"],
            "romantic": ["Romance", "Drama", "Comedy"],
            "adventurous": ["Adventure", "Action", "Fantasy", "Sci-Fi"],
            "nostalgic": ["Drama", "Biography", "Family"],
        }
        mood_lower = (mood or "").lower()
        genres: List[str] = []
        for key, vals in mapping.items():
            if key in mood_lower:
                genres = vals
                break
        if not genres:
            genres = mapping["happy"]
        return self.get_recommendations_by_genres(genres, n=n, min_rating=7.0)

    def get_top_rated_movies(self, n: int = 20) -> List[dict]:
        top = self.df.nlargest(n, "rating")
        return [self._card(r) for _, r in top.iterrows()]

    def get_movie_by_id(self, movie_id: int) -> Optional[dict]:
        if movie_id not in self._id_to_row:
            return None
        return self._card(self.df.iloc[self._id_to_row[movie_id]])

    def search_movies(self, query: str, n: int = 20) -> List[dict]:
        q = (query or "").lower().strip()
        if not q:
            return []
        df = self.df
        mask = (
            df["title"].str.lower().str.contains(q, na=False)
            | df["genres"].str.lower().str.contains(q, na=False)
            | df["description"].str.lower().str.contains(q, na=False)
            | df["director"].str.lower().str.contains(q, na=False)
        )
        results = df[mask].nlargest(n, "rating")
        return [self._card(r) for _, r in results.iterrows()]

    def get_random_movies(self, n: int = 10) -> List[dict]:
        sample = self.df.sample(n=min(n, len(self.df)))
        return [self._card(r) for _, r in sample.iterrows()]

    # ----------------------------- lazy collaborative filtering (unchanged UX)
    def _ensure_collaborative(self) -> None:
        if self._user_movie_matrix is not None:
            return
        _LOG.info("Building synthetic collaborative-filtering matrix (lazy init).")
        rng = np.random.default_rng(42)
        num_users = 1000
        num_movies = len(self.df)
        ratings = np.zeros((num_users, num_movies))
        base = self.df["rating"].fillna(7.0).to_numpy()
        genre_lists = self.df["genre_list"].tolist()
        for user_id in range(num_users):
            urng = np.random.default_rng(user_id * 7 + 13)
            num_ratings = int(urng.integers(20, 100))
            movie_indices = urng.choice(num_movies, size=min(num_ratings, num_movies), replace=False)
            prefs = {g: float(urng.uniform(0.5, 1.5))
                     for g in ["Action", "Comedy", "Drama", "Romance", "Thriller", "Sci-Fi"]}
            for idx in movie_indices:
                boost = 1.0
                for g in genre_lists[idx]:
                    if g in prefs:
                        boost *= prefs[g]
                noise = float(urng.normal(0, 0.8))
                r = base[idx] * min(boost, 1.3) + noise
                ratings[user_id, idx] = float(np.clip(r, 1.0, 10.0))
        self._user_movie_matrix = ratings
        normalised = ratings.copy()
        for i in range(num_users):
            rated = ratings[i] > 0
            if rated.any():
                normalised[i, rated] -= ratings[i, rated].mean()
        self._user_similarity = cosine_similarity(normalised)

    def get_collaborative_recommendations(self, user_id: int, n: int = 10) -> List[dict]:
        self._ensure_collaborative()
        assert self._user_movie_matrix is not None and self._user_similarity is not None
        if user_id >= len(self._user_movie_matrix):
            user_id = user_id % len(self._user_movie_matrix)
        user_ratings = self._user_movie_matrix[user_id]
        unrated = np.where(user_ratings == 0)[0]
        if len(unrated) == 0:
            return self.get_top_rated_movies(n)
        similar = self._user_similarity[user_id]
        top_users = np.argsort(similar)[::-1][1:51]
        predicted = np.zeros(len(self.df))
        for movie_idx in unrated:
            weighted = 0.0
            sim_sum = 0.0
            for u in top_users:
                r = self._user_movie_matrix[u, movie_idx]
                if r > 0:
                    s = similar[u]
                    weighted += s * r
                    sim_sum += abs(s)
            if sim_sum > 0:
                predicted[movie_idx] = weighted / sim_sum
        top_indices = [idx for idx in np.argsort(predicted)[::-1] if predicted[idx] > 0][:n]
        if not top_indices:
            return self.get_top_rated_movies(n)
        out: List[dict] = []
        for idx in top_indices:
            card = self._card(self.df.iloc[int(idx)])
            card["predicted_rating"] = float(predicted[idx])
            out.append(card)
        return out

    def get_hybrid_recommendations(self, user_id: int, n: int = 20) -> List[dict]:
        collab = self.get_collaborative_recommendations(user_id, n=n)
        if collab:
            content = self.get_content_based_recommendations(collab[0]["movie_id"], n=n)
        else:
            content = self.get_top_rated_movies(n)
        collab_ids: Set[int] = {int(m["movie_id"]) for m in collab}
        results: List[dict] = []
        for m in collab[: max(1, n // 2)]:
            results.append(m)
        for m in content:
            if int(m["movie_id"]) in collab_ids:
                continue
            if len(results) >= n:
                break
            results.append(m)
        return results[:n]


def _split_pipe(value: object) -> List[str]:
    if not isinstance(value, str):
        return []
    return [p.strip() for p in value.split("|") if p.strip()]


def _join_genres(genres: Sequence[str]) -> str:
    gs = [g for g in genres if g]
    if not gs:
        return ""
    if len(gs) == 1:
        return gs[0]
    if len(gs) == 2:
        return f"{gs[0]} and {gs[1]}"
    return ", ".join(gs[:-1]) + f", and {gs[-1]}"
