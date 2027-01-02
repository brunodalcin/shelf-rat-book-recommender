"""Find the Brazilian titles of the books in Wikidata (CC0) and save them for the search.

titles_pt_extra.json has the ones that Wikidata doesn't have, written by hand with the page that
shows each name, for the 300 books of the catalog that the most Open Library readers have on their
shelves.

Run from the project root, after changing the catalog: python -m scripts.portuguese_titles
"""

import json
import re
import urllib.parse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.embedder import ASSETS_DIR
from app.similar import find_author, find_authors, main_title, split_works, title_key
from app.storage import read_json, write_json
from scripts.open_library import open_url, with_retries

URL = "https://query.wikidata.org/sparql"
OUTPUT = ASSETS_DIR / "titles_pt.json.gz"
EXTRA_TITLES = Path(__file__).with_name("titles_pt_extra.json")
BATCH_SIZE = 150
CONNECTIONS = 3
# the labels must match exactly, and the catalog also has "It Ends With Us"
SMALL_WORDS = re.compile(r"(?<!^)\b(?:With|And|Of|The|In|A|To|For|From|On)\b")
QUERY = """SELECT DISTINCT ?title ?author ?name ?links WHERE {
  VALUES ?title { %s }
  ?work rdfs:label|skos:altLabel ?title; wdt:P50 ?person; wikibase:sitelinks ?links.
  ?person rdfs:label ?author. FILTER(lang(?author) IN ("en", "mul"))
  { ?work rdfs:label|skos:altLabel ?name }
  UNION { ?page schema:about ?work; schema:isPartOf <https://pt.wikipedia.org/>; schema:name ?name }
  FILTER(lang(?name) IN ("pt", "pt-br", "mul"))
}"""


def list_titles(books: list[dict]) -> list[str]:
    titles = {name for book in books for name in (book["title"], main_title(book["title"]))}
    # both sides of "Animal Farm and 1984"; the ones that aren't titles find nothing
    titles |= {work for title in titles for work in split_works(title) or ()}
    titles |= {SMALL_WORDS.sub(lambda word: word[0].lower(), title) for title in titles}
    return sorted(titles)


def fetch(titles: list[str]) -> list[dict[str, str]]:
    labels = " ".join(
        f"{json.dumps(title, ensure_ascii=False)}@{language}"
        for title in titles
        for language in ("en", "mul")
    )
    body = urllib.parse.urlencode({"query": QUERY % labels}).encode()

    def request() -> list[dict]:
        with open_url(URL, data=body, Accept="application/sparql-results+json") as response:
            return json.load(response)["results"]["bindings"]

    return [{key: cell["value"] for key, cell in row.items()} for row in with_retries(request)]


def read_extra_titles() -> list[dict[str, str]]:
    return [{**row, "links": "0"} for row in json.loads(EXTRA_TITLES.read_text("utf-8"))]


def match_books(rows: list[dict[str, str]], books: list[dict]) -> dict[str, dict]:
    """Give each name to the books with the same title and author.

    Also to the ones that start with the title, such as "The Hunger Games Trilogy", which get the
    English title as one more name.
    """
    by_author = defaultdict(list)
    for book in books:
        for author in find_authors(book["authors"]):
            by_author[author].append((book["isbn13"], book["title"]))
    author_keys = {
        author: {title_key(main_title(title)) for _, title in own} for author, own in by_author.items()
    }
    found = defaultdict(lambda: {"names": set(), "links": 0})
    for row in rows:
        title = title_key(row["title"])
        # the names of articles may end with "(livro)"
        name = re.sub(r"\s*\([^)]*\)$", "", row["name"])
        author = find_author(row["author"])
        for isbn13, full_title in by_author.get(author, []):
            keys = {title_key(full_title), title_key(main_title(full_title))}
            works = split_works(main_title(full_title))
            if works and title_key(works[1]) in author_keys[author]:
                keys.add(title_key(works[0]))
            longer = " " in title and any(key.startswith(f"{title} ") for key in keys)
            if title not in keys and not longer:
                continue
            found[isbn13]["links"] = max(found[isbn13]["links"], int(row["links"]))
            if title not in keys:
                found[isbn13]["names"].add(row["title"])
            if title_key(name) and title_key(name) not in keys | {title}:
                found[isbn13]["names"].add(name)
    return {
        isbn13: {"names": sorted(book["names"]), "links": book["links"]}
        for isbn13, book in sorted(found.items())
    }


def main() -> None:
    books = read_json(ASSETS_DIR / "books.json.gz")
    titles = list_titles(books)
    batches = [titles[i : i + BATCH_SIZE] for i in range(0, len(titles), BATCH_SIZE)]
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        rows = [row for batch in pool.map(fetch, batches) for row in batch]
    found = match_books(rows + read_extra_titles(), books)
    write_json(OUTPUT, found)
    print(f"{sum(bool(book['names']) for book in found.values())} books with a Portuguese title")


if __name__ == "__main__":
    main()
