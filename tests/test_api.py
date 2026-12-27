import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import pytest
from fastapi.testclient import TestClient

from app import main
from app.embedder import ASSETS_DIR
from app.main import app
from app.schemas import Category, Mood
from app.storage import read_json

client = TestClient(app)


def recommend(**body):
    return client.post("/api/recommendations", json=body)


def test_finds_a_book_by_its_meaning():
    response = recommend(query="an old preacher writing letters to his young son")
    assert response.status_code == 200
    books = response.json()["books"]
    assert len(books) == 5
    assert any(book["title"].startswith("Gilead") for book in books)


def test_finds_a_book_from_a_request_in_portuguese():
    books = recommend(
        query="um astronauta acorda sem memória em uma missão para salvar a humanidade", language="pt"
    ).json()["books"]
    assert any(book["title"] == "Project Hail Mary" for book in books)


@pytest.mark.parametrize("limit", [3, 4, 5])
def test_returns_the_requested_number_of_different_books(limit):
    books = recommend(query="space adventure", limit=limit).json()["books"]
    assert len({book["isbn13"] for book in books}) == limit


@pytest.mark.parametrize(
    "category", ["Fiction", "Nonfiction", "Children's Fiction", "Children's Nonfiction"]
)
def test_category_filter(category):
    books = recommend(query="animals", category=category, mood="joy").json()["books"]
    assert [book["category"] for book in books] == [category] * 5


@pytest.mark.parametrize("min_year", [2010, 2020])
def test_year_filter(min_year):
    books = recommend(query="animals", min_year=min_year, mood="joy").json()["books"]
    assert len(books) == 5
    assert all(book["published_year"] >= min_year for book in books)


def test_filters_without_matches_return_no_books():
    assert recommend(query="animals", min_year=2100).json()["books"] == []


def test_names_are_not_translated():
    books = recommend(query="livros do Stephen King", language="pt").json()["books"]
    # books by the author or about the author
    assert all("Stephen King" in book["title"] + str(book["authors"]) for book in books)


def test_simultaneous_first_requests_load_the_models_once(monkeypatch):
    loads = []

    def slow_load():
        loads.append(1)
        time.sleep(0.1)
        return "recommender"

    monkeypatch.setattr(main, "load_recommender", lru_cache(maxsize=1)(slow_load))
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda _: main.get_recommender(), range(5)))
    assert len(loads) == 1


def test_mood_changes_the_ranking():
    plain = recommend(query="a family story").json()["books"]
    sad = recommend(query="a family story", mood="sadness").json()["books"]
    assert plain != sad


@pytest.mark.parametrize(
    "body",
    [{"query": "     "}, {"query": "x" * 501}, {"query": "ok then", "limit": 50}, {"query": "ok then", "mood": "bored"}, {"query": "ok then", "language": "xx"}, {}],
)
def test_rejects_invalid_requests(body):
    assert recommend(**body).status_code == 422


def test_accepts_broken_unicode():
    response = client.post(
        "/api/recommendations",
        content=r'{"query": "\ud800 dragons"}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 200


def test_home_page_shows_the_catalog_size():
    count = len(read_json(ASSETS_DIR / "books.json.gz"))
    assert f'id="book-count">{round(count, -2):,}<' in client.get("/").text


def test_books_have_a_description_in_portuguese():
    books = recommend(query="a dragon and a young wizard").json()["books"]
    assert all(book["description_pt"] and book["description_pt"] != book["description"] for book in books)


def test_site_filters_match_the_api():
    page = client.get("/").text
    assert all(f'<option value="{value}">' in page for value in [*Category, *Mood])


def test_serves_the_site():
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
