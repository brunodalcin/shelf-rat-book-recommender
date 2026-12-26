"""Build the files the web app needs from the CSVs in data/.

Run from the project root: python -m scripts.build_index
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from app.embedder import Embedder
from app.recommender import ASSETS_DIR
from app.schemas import Mood
from scripts.open_library import FIRST_YEAR

DATA_DIR = Path(__file__).parent.parent / "data"
CLASSIC_BOOKS = DATA_DIR / "books_w_emotions.csv"  # made by the notebooks
RECENT_BOOKS = DATA_DIR / "recent_books.csv"  # made by update_catalog
BATCH_SIZE = 32


def optional(value, convert):
    return None if pd.isna(value) else convert(value)


def to_record(row) -> dict:
    return {
        "isbn13": str(row.isbn13),
        "title": row.title_and_subtitle,
        "authors": [] if pd.isna(row.authors) else row.authors.split(";"),
        "description": row.description,
        "category": row.simple_categories,
        # browsers block http images on an https site
        "thumbnail": optional(row.thumbnail, lambda url: url.replace("http://", "https://", 1)),
        "published_year": optional(row.published_year, int),
        "average_rating": optional(row.average_rating, float),
        "num_pages": optional(row.num_pages, int) or None,
        "moods": {mood: round(float(getattr(row, mood)), 3) for mood in Mood},
    }


def to_text(record: dict) -> str:
    return f"{record['title']} by {', '.join(record['authors'])}. {record['description']}"


def embed_all(texts: list[str]) -> np.ndarray:
    embedder = Embedder(threads=max(1, (os.cpu_count() or 2) // 2))
    # similar lengths together means less padding and less work
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 384), dtype=np.float16)
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start : start + BATCH_SIZE]
        vectors[batch] = embedder.embed([texts[i] for i in batch])
    return vectors


def load_books() -> pd.DataFrame:
    classics = pd.read_csv(CLASSIC_BOOKS)
    # this dataset has the year of the edition: its few "recent" books are reprints of old ones
    classics.loc[classics["published_year"] >= FIRST_YEAR, "published_year"] = None
    recent = [pd.read_csv(RECENT_BOOKS)] if RECENT_BOOKS.exists() else []
    books = pd.concat([classics, *recent], ignore_index=True)

    # keep only the most rated edition of each book
    books = books.sort_values("ratings_count", ascending=False)
    same_book = [
        books["title"].str.lower().str.replace(r"\W+", "", regex=True),
        books["authors"].str.split(";").str[0].str.lower().str.replace(r"\W+", "", regex=True),
    ]
    repeated = pd.concat(same_book, axis=1).duplicated() | books.duplicated("isbn13")
    return books[~repeated].sort_values("isbn13")


def main() -> None:
    books = load_books()

    records = [to_record(row) for row in books.itertuples(index=False)]
    vectors = embed_all([to_text(record) for record in records])

    (ASSETS_DIR / "books.json").write_text(
        json.dumps(records, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    np.save(ASSETS_DIR / "embeddings.npy", vectors)
    print(f"Indexed {len(records)} books")


if __name__ == "__main__":
    main()
