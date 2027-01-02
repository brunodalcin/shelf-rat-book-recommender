import json

from app.embedder import ASSETS_DIR
from app.storage import read_json
from scripts.build_index import TITLE_CORRECTIONS


def test_the_catalog_has_the_corrected_titles():
    titles = {book["isbn13"]: book["title"] for book in read_json(ASSETS_DIR / "books.json.gz")}
    corrections = json.loads(TITLE_CORRECTIONS.read_text(encoding="utf-8"))
    for isbn13, correction in corrections.items():
        assert titles[isbn13] == correction["title"]
        assert correction["source"].startswith("https://")
