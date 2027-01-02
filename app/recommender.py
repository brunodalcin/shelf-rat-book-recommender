"""Finds the books closest to a request, by meaning and by the words they share."""

import numpy as np

from app.embedder import ASSETS_DIR, VECTOR_FILES
from app.glossary import only_words, remove_introduction
from app.keywords import KeywordSearch, split_portuguese_words
from app.schemas import Book, Category, Mood
from app.similar import CitedBooks, same_work
from app.storage import read_json

# only books that already match the request compete on mood
MOOD_CANDIDATES = 50
# moods go from 0 to 1, while the scores of the best matches are several points apart
MOOD_WEIGHT = 10


def standardize(scores: np.ndarray) -> np.ndarray:
    """Put scores on the same scale, so that each search has the same say."""
    spread = scores.std()
    return (scores - scores.mean()) / spread if spread else np.zeros_like(scores)


class Recommender:
    def __init__(self):
        records = read_json(ASSETS_DIR / "books.json.gz")
        portuguese = read_json(ASSETS_DIR / "descriptions_pt.json.gz")
        self._books = [
            Book(**record, description_pt=portuguese.get(record["isbn13"])) for record in records
        ]
        names = {name for book in self._books for name in (book.title, *book.authors)}
        self._names = f" {' | '.join(only_words(name) for name in names)} "
        self._categories = np.array([record["category"] for record in records])
        self._for_children = np.char.startswith(self._categories, "Children's")
        # books without a year never pass the year filter
        self._years = np.array([book.published_year or 0 for book in self._books])
        self._moods = {
            mood: np.array([record["moods"][mood] for record in records], dtype=np.float32)
            for mood in Mood
        }
        self._searches = [
            (load_model(), np.load(ASSETS_DIR / name).astype(np.float32))
            for name, load_model in VECTOR_FILES.items()
        ]
        self._keywords = KeywordSearch(ASSETS_DIR / "keywords.npz")
        self._portuguese_keywords = KeywordSearch(
            ASSETS_DIR / "keywords_pt.npz", split_portuguese_words
        )
        self._cited_books = CitedBooks(self._books, read_json(ASSETS_DIR / "titles_pt.json.gz"))

    def find_name(self, request: str) -> str | None:
        """The author or title in requests such as "harry potter" or "livros do stephen king".

        Names must not be translated. One word is not enough: "cobra" is also part of a title.
        """
        name = only_words(remove_introduction(request))
        return name if " " in name and f" {name} " in self._names else None

    def find_cited(self, request: str) -> list[int] | None:
        """The book that the reader gives as an example, in requests such as "tipo Gone Girl"."""
        return self._cited_books.find(request)

    def _score(self, query: str, portuguese: str | None = None) -> np.ndarray:
        """Add up three searches: two models that make different mistakes, plus keywords.

        portuguese: the request before the translation. Its words are searched in the Portuguese
        descriptions, which makes up for what the translator gets wrong.
        """
        scores = [vectors @ model.embed_query(query) for model, vectors in self._searches]
        keywords = standardize(self._keywords.score(query))
        if portuguese:
            # half each, so that keywords still count as one search
            keywords = (keywords + standardize(self._portuguese_keywords.score(portuguese))) / 2
        return sum(standardize(score) for score in scores) + keywords

    def _score_similar(self, cited: list[int]) -> np.ndarray:
        """Compare the books with the cited one, using the average of its editions.

        Books on the same side, for children or for adults, get some extra points.
        """
        scores = [vectors @ vectors[cited].mean(axis=0) for _, vectors in self._searches]
        same_side = self._for_children == self._for_children[cited[0]]
        return sum(standardize(score) for score in [*scores, same_side])

    def _rank(
        self,
        scores: np.ndarray,
        allowed: np.ndarray,
        mood: Mood | None,
        category: Category | None,
        min_year: int | None,
    ) -> np.ndarray:
        """The allowed books that pass the filters, from the best to the worst."""
        if category:
            allowed = allowed & (self._categories == category)
        if min_year:
            allowed = allowed & (self._years >= min_year)

        ranking = np.argsort(-scores)
        ranking = ranking[allowed[ranking]]
        if mood:
            candidates = ranking[:MOOD_CANDIDATES]
            combined = scores[candidates] + MOOD_WEIGHT * self._moods[mood][candidates]
            ranking = candidates[np.argsort(-combined)]
        return ranking

    def recommend(
        self,
        query: str,
        mood: Mood | None = None,
        category: Category | None = None,
        min_year: int | None = None,
        limit: int = 5,
        portuguese: str | None = None,
    ) -> list[Book]:
        scores = self._score(query, portuguese)
        everything = np.ones(len(self._books), dtype=bool)
        ranking = self._rank(scores, everything, mood, category, min_year)
        return [self._books[i] for i in ranking[:limit]]

    def recommend_similar(
        self,
        cited: list[int],
        mood: Mood | None = None,
        category: Category | None = None,
        min_year: int | None = None,
        limit: int = 5,
    ) -> list[Book]:
        """Books close to the cited one, never the book itself or others by the same author."""
        allowed = ~self._cited_books.excluded(cited)
        ranking = self._rank(self._score_similar(cited), allowed, mood, category, min_year)
        found = []
        for i in ranking:
            if not any(same_work(self._books[i], other) for other in found):
                found.append(self._books[i])
            if len(found) == limit:
                break
        return found
