"""Finds the books whose descriptions are closest in meaning to a request."""

import json
from pathlib import Path

import numpy as np

from app.embedder import Embedder
from app.schemas import Book, Category, Mood

ASSETS_DIR = Path(__file__).parent / "assets"

# only books that already match the request compete on mood
MOOD_CANDIDATES = 50
MOOD_WEIGHT = 0.2


class Recommender:
    def __init__(self):
        records = json.loads((ASSETS_DIR / "books.json").read_text(encoding="utf-8"))
        self._books = [Book.model_validate(record) for record in records]
        self._categories = np.array([record["category"] for record in records])
        # books without a year never pass the year filter
        self._years = np.array([book.published_year or 0 for book in self._books])
        self._moods = {
            mood: np.array([record["moods"][mood] for record in records], dtype=np.float32)
            for mood in Mood
        }
        self._vectors = np.load(ASSETS_DIR / "embeddings.npy").astype(np.float32)
        self._embedder = Embedder()

    def recommend(
        self,
        query: str,
        mood: Mood | None = None,
        category: Category | None = None,
        min_year: int | None = None,
        limit: int = 5,
    ) -> list[Book]:
        scores = self._vectors @ self._embedder.embed([query])[0]
        allowed = np.ones(len(self._books), dtype=bool)
        if category:
            allowed &= self._categories == category
        if min_year:
            allowed &= self._years >= min_year

        ranking = np.argsort(-scores)
        ranking = ranking[allowed[ranking]]
        if mood:
            candidates = ranking[:MOOD_CANDIDATES]
            combined = scores[candidates] + MOOD_WEIGHT * self._moods[mood][candidates]
            ranking = candidates[np.argsort(-combined)]

        return [self._books[i] for i in ranking[:limit]]
