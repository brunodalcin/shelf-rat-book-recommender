"""Add recent books to the site, from the free monthly Open Library data.

Run from the project root: python -m scripts.update_catalog
It downloads about 4 GB and deletes it at the end. Use --reuse to keep the
downloaded files and to skip the download when they are already there.
"""

import argparse
import json

import pandas as pd

from scripts import build_index
from scripts.enrich import add_categories, add_emotions
from scripts.open_library import (
    download_dump,
    fetch_candidates,
    read_descriptions,
    select_books,
)

MAX_BOOKS = 5000
WORK_DIR = build_index.DATA_DIR / "openlibrary"
DUMP = WORK_DIR / "works.txt.gz"
CANDIDATES = WORK_DIR / "candidates.json"


def load_candidates(reuse: bool) -> list[dict]:
    if not (reuse and CANDIDATES.exists()):
        print("Listing recent books...")
        CANDIDATES.write_text(json.dumps(fetch_candidates()), encoding="utf-8")
    return json.loads(CANDIDATES.read_text(encoding="utf-8"))


def to_table(books: list[dict]) -> pd.DataFrame:
    """Use the same columns as the notebooks' output."""
    return pd.DataFrame(
        {
            "isbn13": int(book["isbn13"]),
            "title": book["title"],
            "title_and_subtitle": book["title"],
            "authors": ";".join(book["author_name"]),
            "description": book["description"],
            "subject": book.get("subject", []),
            "thumbnail": f"https://covers.openlibrary.org/b/id/{book['cover_i']}-M.jpg",
            "published_year": book["first_publish_year"],
            "average_rating": round(book.get("ratings_average") or 0, 2) or None,
            "ratings_count": book.get("ratings_count", 0),
            "num_pages": book.get("number_of_pages_median"),
        }
        for book in books
    ).drop_duplicates("isbn13", ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse", action="store_true", help="keep and reuse the downloaded files")
    reuse = parser.parse_args().reuse

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates(reuse)
    if not (reuse and DUMP.exists()):
        download_dump(DUMP)

    print("Reading descriptions, this takes a few minutes...")
    descriptions = read_descriptions(DUMP, {book["key"] for book in candidates})
    # candidates come most read first
    selected = select_books(candidates, descriptions)[:MAX_BOOKS]
    print(f"Selected {len(selected)} of {len(candidates)} recent books")

    books = add_emotions(add_categories(to_table(selected)))
    books.drop(columns="subject").to_csv(build_index.RECENT_BOOKS, index=False)
    build_index.main()

    if not reuse:
        DUMP.unlink()


if __name__ == "__main__":
    main()
