"""Build the files the web app needs from the CSVs in data/.

Run from the project root: python -m scripts.build_index
"""

import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

from app.embedder import ASSETS_DIR, VECTOR_FILES, load_minilm
from app.keywords import build_keywords, split_portuguese_words
from app.schemas import Mood
from app.storage import read_json, write_json

DATA_DIR = Path(__file__).parent.parent / "data"
CLASSIC_BOOKS = DATA_DIR / "books_w_emotions.csv"  # made by the notebooks
RECENT_BOOKS = DATA_DIR / "recent_books.csv"  # made by update_catalog
HOME_PAGE = Path(__file__).parent.parent / "frontend" / "index.html"
TRANSLATIONS = ASSETS_DIR / "descriptions_pt.json.gz"
# titles that the sources got wrong, by ISBN, each one with the page that proves the right title
TITLE_CORRECTIONS = Path(__file__).parent / "title_corrections.json"
BATCH_SIZE = 32


def optional(value, convert):
    return None if pd.isna(value) else convert(value)


def load_title_corrections() -> dict[str, str]:
    corrections = json.loads(TITLE_CORRECTIONS.read_text(encoding="utf-8"))
    return {isbn13: correction["title"] for isbn13, correction in corrections.items()}


def to_record(row, corrections: dict[str, str]) -> dict:
    isbn13 = str(row.isbn13)
    return {
        "isbn13": isbn13,
        "title": corrections.get(isbn13, row.title_and_subtitle),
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


def embed_all(texts: list[str], load_model=load_minilm) -> np.ndarray:
    embedder = load_model(threads=max(1, (os.cpu_count() or 2) // 2))
    # similar lengths together means less padding and less work
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    vectors = np.empty((len(texts), 384), dtype=np.float16)
    for start in range(0, len(order), BATCH_SIZE):
        batch = order[start : start + BATCH_SIZE]
        vectors[batch] = embedder.embed([texts[i] for i in batch])
    return vectors


def build_portuguese_keywords(records: list[dict]) -> None:
    """Books not translated yet keep the English text, so that names still match."""
    translations = read_json(TRANSLATIONS) if TRANSLATIONS.exists() else {}
    texts = [
        to_text({**record, "description": translations.get(record["isbn13"], record["description"])})
        for record in records
    ]
    build_keywords(texts, ASSETS_DIR / "keywords_pt.npz", split_portuguese_words)


def load_books() -> pd.DataFrame:
    # the classics have the year of the edition, the recent books the year of the first one
    sources = [path for path in (CLASSIC_BOOKS, RECENT_BOOKS) if path.exists()]
    books = pd.concat([pd.read_csv(path) for path in sources], ignore_index=True)

    # keep only the most rated edition of each book
    books = books.sort_values("ratings_count", ascending=False, kind="stable")
    same_book = [
        books["title"].str.lower().str.replace(r"\W+", "", regex=True),
        books["authors"].str.split(";").str[0].str.lower().str.replace(r"\W+", "", regex=True),
    ]
    repeated = pd.concat(same_book, axis=1).duplicated() | books.duplicated("isbn13")
    return books[~repeated].sort_values("isbn13")


def show_book_count(count: int) -> None:
    """Keep the total on the home page close to the catalog, rounded to the nearest hundred."""
    page = HOME_PAGE.read_text(encoding="utf-8")
    page, found = re.subn(r'(id="book-count">)[\d,]*', rf"\g<1>{round(count, -2):,}", page)
    if not found:
        print("Warning: the home page has no #book-count element")
    HOME_PAGE.write_text(page, encoding="utf-8", newline="\n")


def main() -> None:
    books = load_books()

    corrections = load_title_corrections()
    records = [to_record(row, corrections) for row in books.itertuples(index=False)]
    texts = [to_text(record) for record in records]

    write_json(ASSETS_DIR / "books.json.gz", records)
    for name, load_model in VECTOR_FILES.items():
        np.save(ASSETS_DIR / name, embed_all(texts, load_model))
    build_keywords(texts, ASSETS_DIR / "keywords.npz")
    build_portuguese_keywords(records)
    show_book_count(len(records))
    print(f"Indexed {len(records)} books")


if __name__ == "__main__":
    main()
