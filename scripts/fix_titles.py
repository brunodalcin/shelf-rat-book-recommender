"""Apply title_corrections.json to app/assets/ without the CSVs in data/.

Run from the project root: python -m scripts.fix_titles
"""

import numpy as np

from app.embedder import ASSETS_DIR, VECTOR_FILES
from app.keywords import build_keywords
from app.storage import read_json, write_json
from scripts.build_index import (
    build_portuguese_keywords,
    embed_all,
    load_title_corrections,
    to_text,
)


def main() -> None:
    records = read_json(ASSETS_DIR / "books.json.gz")
    corrections = load_title_corrections()
    changed = []
    for position, record in enumerate(records):
        title = corrections.get(record["isbn13"], record["title"])
        if title != record["title"]:
            record["title"] = title
            changed.append(position)
    if not changed:
        print("Every title is already correct")
        return

    # the title is part of the text that the search reads, so the search files change too
    texts = [to_text(record) for record in records]
    for name, load_model in VECTOR_FILES.items():
        vectors = np.load(ASSETS_DIR / name)
        vectors[changed] = embed_all([texts[position] for position in changed], load_model)
        np.save(ASSETS_DIR / name, vectors)
    build_keywords(texts, ASSETS_DIR / "keywords.npz")
    build_portuguese_keywords(records)
    write_json(ASSETS_DIR / "books.json.gz", records)
    print(f"Fixed {len(changed)} titles")


if __name__ == "__main__":
    main()
