from scripts.enrich import is_fiction_by_subject
from scripts.open_library import clean_description, is_english, select_books

STORY = "The story of a girl who leaves the village and goes to the sea with her brother. " * 3


def make_book(key, author="Jane Doe", **changes):
    book = {
        "key": key,
        "title": key,
        "author_name": [author],
        "cover_i": 1,
        "isbn": ["9786020667201", "9780735211292"],
        "subject": ["Fiction"],
    }
    return book | changes


def select(books, **descriptions):
    texts = {book["key"]: STORY for book in books} | descriptions
    return [book["key"] for book in select_books(books, texts)]


def test_keeps_complete_books_and_prefers_the_english_isbn():
    books = select_books([make_book("a")], {"a": STORY})
    assert books[0]["isbn13"] == "9780735211292"


def test_skips_incomplete_or_foreign_books():
    books = [make_book("no_cover", cover_i=None), make_book("no_isbn", isbn=[]), make_book("short"), make_book("es")]
    spanish = "La historia de una chica que deja su pueblo y viaja hasta el mar con su hermano. " * 3
    assert select(books, short="Too short.", es=spanish) == []


def test_removes_erotic_books_and_their_authors():
    books = [
        make_book("tagged", "X", subject=["Erotica"]),
        make_book("described", "X"),
        make_book("same_author", "X"),
        make_book("other", "Y"),
    ]
    assert select(books, described=STORY + "Contains explicit sexual content.") == ["other"]


def test_cleans_descriptions():
    text = "**Bold** [link](http://x.y) text.\r\n\r\n([source][1])\r\n\r\n  [1]: http://a.b"
    assert clean_description(text) == "Bold link text."
    assert clean_description("Good book.\n----------\nAlso contained in:\n- x") == "Good book."


def test_detects_language_and_fiction():
    assert is_english(STORY)
    assert is_fiction_by_subject(["Juvenile Fiction"]) is True
    assert is_fiction_by_subject(["Nonfiction"]) is False
    assert is_fiction_by_subject(["Trees"]) is None
