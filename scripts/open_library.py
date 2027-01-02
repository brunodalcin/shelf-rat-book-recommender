"""Finds recent, well-read English books in the free Open Library data."""

import gzip
import json
import re
import shutil
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from http.client import HTTPException
from pathlib import Path

DUMP_URL = "https://openlibrary.org/data/ol_dump_works_latest.txt.gz"
SEARCH_URL = "https://openlibrary.org/search.json"
HEADERS = {"User-Agent": "book-recommender/1.0"}
FIELDS = (
    "key,title,author_name,first_publish_year,cover_i,isbn,subject,"
    "ratings_average,ratings_count,readinglog_count,number_of_pages_median"
)
PAGE_SIZE = 500
PART_SIZE = 64 << 20
CONNECTIONS = 4

FIRST_YEAR = 2010
MIN_READERS = 25
MIN_WORDS = 25

ADULT_SUBJECT = re.compile(
    r"erotic|erótic|\bsmut|dark romance|bdsm|sexual dominance|reverse harem|"
    r"mafia romance|\bspicy\b|sexually explicit",
    re.I,
)
ADULT_DESCRIPTION = re.compile(
    r"\berotic|\bsmut|dark romance|\bbdsm\b|\b18\s?\+|explicit (sexual|content|scenes)|"
    r"sexually explicit|mature (audiences|readers|content)|sexual content",
    re.I,
)
# summaries and box sets of other books, or titles in another alphabet
BAD_TITLE = re.compile(r"^(summary|workbook|study guide)\b|collection set|box(ed)? set|^[^a-z0-9]*$", re.I)
COMMON_ENGLISH = set("the of and to a in is that for with his her he she it as on by from who".split())


def open_url(url: str, timeout: int = 90, data: bytes | None = None, **headers: str):
    request = urllib.request.Request(url, data, HEADERS | headers)
    return urllib.request.urlopen(request, timeout=timeout)


def with_retries(action, attempts: int = 6):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except (OSError, HTTPException):
            if attempt == attempts:
                raise
            time.sleep(5 * attempt)


def download_dump(path: Path) -> None:
    """Download in a few parallel parts, which is much faster than a single connection."""
    with open_url(DUMP_URL) as response:
        # the redirect points to this month's file, so every part comes from the same one
        url = response.url
        size = int(response.headers["Content-Length"])

    partial = path.with_suffix(".part")
    with partial.open("wb") as file:
        file.truncate(size)

    def download_part(start: int) -> None:
        end = min(start + PART_SIZE, size) - 1
        with open_url(url, Range=f"bytes={start}-{end}") as response, partial.open("r+b") as file:
            if response.status != 206:
                raise RuntimeError("The server doesn't support partial downloads.")
            file.seek(start)
            shutil.copyfileobj(response, file, length=1 << 20)
            if file.tell() != end + 1:
                raise OSError("Incomplete part")

    starts = range(0, size, PART_SIZE)
    with ThreadPoolExecutor(CONNECTIONS) as pool:
        parts = pool.map(lambda start: with_retries(lambda: download_part(start)), starts)
        for done, _ in enumerate(parts, 1):
            print(f"\rDownloading: {done * 100 // len(starts)}%", end="", flush=True)
    print()
    partial.replace(path)


def fetch_page(page: int) -> list[dict]:
    query = (
        f"first_publish_year:[{FIRST_YEAR} TO {date.today().year}] "
        f"language:eng readinglog_count:[{MIN_READERS} TO *]"
    )
    parameters = {
        "q": query, "sort": "readinglog", "fields": FIELDS, "limit": PAGE_SIZE, "page": page,
    }

    def request() -> list[dict]:
        with open_url(f"{SEARCH_URL}?{urllib.parse.urlencode(parameters)}") as response:
            return json.load(response)["docs"]

    return with_retries(request)


def fetch_candidates() -> list[dict]:
    """List the books, most read first. Descriptions come later, from the dump."""
    books = {}
    page = 1
    while docs := fetch_page(page):
        books.update({doc["key"]: doc for doc in docs if doc["key"] not in books})
        page += 1
        time.sleep(1)
    return list(books.values())


def read_descriptions(dump: Path, keys: set[str]) -> dict[str, str]:
    descriptions = {}
    with gzip.open(dump, "rt", encoding="utf-8") as file:
        for line in file:
            # columns: type, key, revision, date, JSON
            if line.split("\t", 2)[1] not in keys:
                continue
            work = json.loads(line.split("\t", 4)[4])
            description = work.get("description")
            if isinstance(description, dict):
                description = description.get("value")
            if description:
                descriptions[work["key"]] = description
    return descriptions


def clean_description(text: str) -> str:
    """Remove the markdown and the source notes that contributors add."""
    text = re.split(r"\n\s*-{4,}|\n\s*(?:also )?contained in:?|\(\[source", text, flags=re.I)[0]
    text = re.sub(r"^\s*\[\d+\]:.*$", "", text, flags=re.M)
    text = re.sub(r"\[([^\]]+)\](?:\([^)]*\)|\[\d+\])", r"\1", text)
    text = re.sub(r"https?://\S+|<[^>]+>|[*_#`\\]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def is_english(text: str) -> bool:
    words = re.findall(r"[a-z']+", text.lower())
    return bool(words) and sum(word in COMMON_ENGLISH for word in words) / len(words) > 0.15


def is_adult(book: dict) -> bool:
    subjects = " | ".join(book.get("subject", []))
    return bool(ADULT_SUBJECT.search(subjects) or ADULT_DESCRIPTION.search(book["description"]))


def remove_adult(books: list[dict]) -> list[dict]:
    """Drop erotic books, plus everything by authors who mostly write them."""
    flagged = {book["key"] for book in books if is_adult(book)}
    total = Counter(name for book in books for name in book["author_name"])
    adult = Counter(
        name for book in books if book["key"] in flagged for name in book["author_name"]
    )
    adult_authors = {
        name for name, count in adult.items() if count >= 2 and count / total[name] >= 0.2
    }
    return [
        book
        for book in books
        if book["key"] not in flagged and not adult_authors.intersection(book["author_name"])
    ]


def find_isbn13(book: dict) -> str | None:
    codes = [code for code in book.get("isbn", []) if re.fullmatch(r"97[89]\d{10}", code)]
    # 978-0 and 978-1 are the English-language groups
    return next((code for code in codes if code.startswith(("9780", "9781"))), next(iter(codes), None))


def select_books(candidates: list[dict], descriptions: dict[str, str]) -> list[dict]:
    """Keep complete, English, non-erotic books."""
    books = []
    for candidate in candidates:
        description = clean_description(descriptions.get(candidate["key"], ""))
        isbn13 = find_isbn13(candidate)
        if (
            isbn13
            and not BAD_TITLE.search(candidate["title"])
            and candidate.get("author_name")
            and candidate.get("cover_i")
            and len(description.split()) >= MIN_WORDS
            and is_english(description)
        ):
            books.append(candidate | {"description": description, "isbn13": isbn13})
    return remove_adult(books)
