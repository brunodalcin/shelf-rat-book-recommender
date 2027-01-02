import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app
from app.schemas import Book, Category, Mood
from app.similar import CitedBooks, find_author, same_work
from scripts.portuguese_titles import match_books, read_extra_titles

client = TestClient(app)


def make_book(title, author="Jane Doe", isbn13="1", **changes):
    return Book(
        **{
            "isbn13": isbn13,
            "title": title,
            "authors": [author] if author else [],
            "description": "A story.",
            "category": "Fiction",
            "thumbnail": "",
            "published_year": 2000,
            "average_rating": 4,
            "num_pages": 200,
            **changes,
        }
    )


@pytest.fixture(scope="module")
def recommender():
    return main.get_recommender()


def find_titles(recommender, request):
    found = recommender.find_cited(request)
    return found and [recommender._books[position].title for position in found]


@pytest.mark.parametrize(
    "request_text",
    [
        "quero um livro tipo Gone Girl",
        "um livro como Gone Girl",
        "livros parecidos com Gone Girl",
        "algo semelhante a Gone Girl",
        "um livro igual a Gone Girl",
        "algo no estilo de Garota Exemplar",
        "na linha de Garota Exemplar",
        "na pegada de Garota Exemplar",
        "um livro que lembre Garota Exemplar",
        "gostei de Garota Exemplar, quero mais",
        "gostei muito de Garota Exemplar",
        "curti Garota Exemplar",
        "pra quem curtiu Garota Exemplar, o que ler agora?",
        "para quem gostou de garota exemplar",
        "livro para quem amou Gone Girl",
        "something like Gone Girl",
        "a book similar to gone girl, but shorter",
        "in the vein of Gone Girl",
        "along the lines of Gone Girl",
        "books that remind me of Gone Girl",
        "for fans of Gone Girl",
        "I loved Gone Girl, what next?",
    ],
)
def test_finds_the_cited_book_in_each_form(recommender, request_text):
    assert "Gone Girl" in find_titles(recommender, request_text)[0]


@pytest.mark.parametrize(
    "request_text, title, author",
    [
        ("something like the road", "The Road", "McCarthy"),
        ("tipo Harry Potter, mas para adultos", "Harry Potter", "Rowling"),
        ("something similar to animal farm", "Animal Farm and 1984", "Orwell"),
        ("algo parecido com a revolução dos bichos", "Animal Farm and 1984", "Orwell"),
        ("pra quem curtiu Jogos Vorazes", "The Hunger Games Trilogy", "Collins"),
        ("for fans of The Hunger Games", "The Hunger Games Trilogy", "Collins"),
        ("um livro parecido com Rápido e Devagar", "Thinking, Fast and Slow", "Kahneman"),
        ("livros como 1984", "1984", "Orwell"),
        ("something like a little princess", "A Little Princess", "Burnett"),
        ("i loved the shining, want more like it", "The Shining", "King"),
        ("I loved The Road, want another book", "The Road", "McCarthy"),
    ],
)
def test_finds_the_right_book(recommender, request_text, title, author):
    books = [recommender._books[position] for position in recommender.find_cited(request_text)]
    assert title in books[0].title
    assert all(author in " ".join(book.authors) for book in books)


@pytest.mark.parametrize(
    "request_text",
    [
        "Gone Girl",
        "Like Water for Chocolate",
        "histórias sobre pessoas como eu",
        "I want to read Harry Potter",
        "algo tipo terror",
        "livro tipo fantasia",
        "stories that take place on the road",
        "um livro tipo Título Que Não Existe",
        "li Garota Exemplar e odiei",
        "nada tipo Garota Exemplar",
        "nada parecido com Garota Exemplar",
        "detesto livros como Garota Exemplar",
        "I read Gone Girl and did not like it, something like The Shining",
        "I hate books like Gone Girl",
        "nothing like Gone Girl",
        "but not like Gone Girl",
        "something like a fairy tale",
        "I loved the sea and want another adventure",
        "i loved the road, want another book",
        "autores como Stephen King",
        "pessoas como Steve Jobs",
        "gênios como Leonardo da Vinci, mas de hoje",
    ],
)
def test_other_requests_are_left_to_the_normal_search(recommender, request_text):
    assert recommender.find_cited(request_text) is None


def test_finds_a_book_after_the_name_of_an_author(recommender):
    request = "autores como Stephen King, algo tipo Garota Exemplar"
    assert "Gone Girl" in find_titles(recommender, request)[0]


@pytest.mark.parametrize(
    "name, same_name",
    [
        ("Sir Arthur Conan Doyle", "Arthur Conan Doyle"),
        ("Saint Thomas Aquinas", "Thomas Aquinas"),
        ("Professor J. M. Coetzee", "Coetzee, J. M."),
    ],
)
def test_forms_of_address_are_not_part_of_the_name(name, same_name):
    assert find_author(name) == find_author(same_name)


def test_one_side_of_a_title_is_not_a_book():
    books = [
        make_book("Pride and Prejudice", "Jane Austen"),
        make_book("Ghosts and Goblins", "Ann Poe"),
        make_book("Goblins", "Ann Poe"),
    ]
    cited = CitedBooks(books, {})
    assert cited.find("something like Pride") is None
    assert cited.find("something like Ghosts") == [1]


def test_never_answers_the_book_its_guides_or_its_author():
    books = [
        make_book("Dark Castle", "Ann Shelley"),
        make_book("Dark Castle (Deluxe)", "Ann Shelley"),
        make_book("White Tower", "Ann Shelley"),
        make_book("The Making of Dark Castle", "Bob Ray"),
        make_book("Beyond the White Tower", "Bob Ray"),
        make_book("Ann Shelley and Others", "Carl Lee"),
        make_book("Gone", "Dan Fox"),
        make_book("A Gone Handbook", "Eva Kim"),
        make_book("Gone Fishing", "Eva Kim"),
        make_book("Dark", "Eva Kim"),
    ]
    cited = CitedBooks(books, {})
    assert np.flatnonzero(~cited.excluded([0])).tolist() == [6, 7, 8, 9]
    # one word is part of many good titles, but not of guides
    assert np.flatnonzero(cited.excluded([6])).tolist() == [6, 7]


def test_removes_a_guide_with_the_start_of_the_title(recommender):
    cited = recommender.find_cited("for fans of The Hunger Games")
    excluded = recommender._cited_books.excluded(cited)
    guides = [i for i, book in enumerate(recommender._books) if book.authors == ["Kate Egan"]]
    assert guides and all(excluded[guides])


def test_removes_books_about_the_series(recommender):
    excluded = recommender._cited_books.excluded(recommender.find_cited("tipo Harry Potter"))
    titles = [book.title for book, out in zip(recommender._books, excluded) if not out]
    assert not any("Harry Potter" in title for title in titles)


@pytest.mark.parametrize(
    "first, second, same",
    [
        ("The Dark Castle", "Dark Castle Read-Aloud Edition", True),
        ("Twilight", "Twilight Special Tenth Anniversary Edition", True),
        ("Caesar", "Caesar's Women", False),
        ("Dark Castle", "Dark Castles", False),
    ],
)
def test_same_work(first, second, same):
    assert same_work(make_book(first), make_book(second)) == same
    assert not same_work(make_book(first), make_book(second, "Another Person"))


def test_prefers_books_for_the_same_age(recommender, monkeypatch):
    cited = recommender.find_cited("like Charlotte's Web")
    # every book is equally close, so only the age counts
    same = [(None, np.ones_like(vectors)) for _, vectors in recommender._searches]
    monkeypatch.setattr(recommender, "_searches", same)
    books = recommender.recommend_similar(cited)
    assert all(book.category.startswith("Children's") for book in books)


def test_filters_work_and_the_list_is_never_completed_with_excluded_books(recommender):
    cited = recommender.find_cited("like Gone Girl")
    books = recommender.recommend_similar(
        cited, Mood.joy, Category.nonfiction, min_year=2015, limit=3
    )
    assert len(books) == 3
    assert all(
        book.category == Category.nonfiction and book.published_year >= 2015 for book in books
    )
    assert recommender.recommend_similar(cited, min_year=3000) == []


def test_similar_requests_are_not_translated(monkeypatch):
    def fail():
        raise AssertionError("the title would be translated")

    monkeypatch.setattr(main, "get_translator", fail)
    response = client.post(
        "/api/recommendations",
        json={"query": "quero um livro tipo Garota Exemplar", "language": "pt", "limit": 4},
    )
    books = response.json()["books"]
    assert len(books) == 4
    assert not any("Gillian Flynn" in book["authors"] for book in books)


def test_other_requests_reach_the_search_as_before(recommender, monkeypatch):
    received = []
    monkeypatch.setattr(recommender, "recommend", lambda *values: received.append(values) or [])
    client.post("/api/recommendations", json={"query": "a cozy mystery", "min_year": 2010})
    client.post("/api/recommendations", json={"query": "livros sobre robôs", "language": "pt"})
    assert received == [
        ("a cozy mystery", None, None, 2010, 5, None),
        ("robots", None, None, None, 5, "livros sobre robôs"),
    ]


def test_matches_portuguese_names_by_title_and_author():
    books = [
        {"isbn13": "1", "title": "The Dark Castle Trilogy", "authors": ["Poe, Ann"]},
        {"isbn13": "2", "title": "The Dark Castle", "authors": ["Bob Ray"]},
    ]
    row = {"title": "The Dark Castle", "author": "Ann Poe", "name": "O Castelo (livro)", "links": "7"}
    names = ["O Castelo", "The Dark Castle"]
    assert match_books([row], books) == {"1": {"names": names, "links": 7}}


def test_every_handwritten_title_has_a_source_and_finds_its_book(recommender):
    rows = read_extra_titles()
    assert len({(row["title"], row["name"]) for row in rows}) == len(rows)
    assert [row for row in rows if not row["source"].startswith("https://")] == []
    missing = []
    for row in rows:
        found = recommender.find_cited(f"quero um livro tipo {row['name']}") or []
        # the catalog may have a subtitle: "Beloved: A Novel"
        if not any(recommender._books[p].title.startswith(row["title"]) for p in found):
            missing.append(row["name"])
    assert missing == []
