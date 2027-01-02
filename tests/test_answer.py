import io
import json
import urllib.error

import pytest

from app import llm
from app.answer import MAX_DESCRIPTION, build_prompt, check_answer, write_answer
from app.schemas import Book, Language


def make_book(number: int, title: str, **changes) -> Book:
    fields = {
        "isbn13": f"978000000000{number}",
        "title": title,
        "authors": ["Someone"],
        "description": f"English text {number}",
        "description_pt": f"Texto em português {number}",
        "category": "Fiction",
        "thumbnail": None,
        "published_year": 2000,
        "average_rating": None,
        "num_pages": None,
    }
    return Book(**fields | changes)


TITLES = ["Gilead: A Novel", "Scaling Up", "Cabin", "Five Survive", "Os Irmãos"]
BOOKS = [make_book(number, title) for number, title in enumerate(TITLES, 1)]


def ask(text: str):
    return write_answer("um pedido", BOOKS, Language.portuguese, lambda system, user: text)


def test_a_good_answer_gets_the_isbn_of_each_book_once():
    answer = ask(' "Scaling Up" [2] ajuda. “Os irmaos” [5] também, mas prefira o [2]. ')
    assert answer.problems == []
    assert [citation.number for citation in answer.citations] == [2, 5]
    assert [citation.isbn13 for citation in answer.citations] == [BOOKS[1].isbn13, BOOKS[4].isbn13]
    assert answer.text.startswith('"Scaling Up"') and answer.text.endswith("[2].")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("  \n", "empty"),
        ("Leia Cabin.", "no_citation"),
        ("Leia estes [1, 3] ou (1).", "no_citation"),
        ("Leia o [7].", "unknown_number"),
        ("Leia o [0].", "unknown_number"),
        ('Leia "Dom Casmurro" e o [1].', "unknown_title"),
        ('Leia "Dom Casmurro" [1].', "unknown_title"),
        ('Leia "Gilead" [2].', "unknown_title"),
        ('Leia **"Gilead"** [2].', "unknown_title"),
        ('Leia "Gil" [1].', "unknown_title"),
        ('Leia "" [1].', "unknown_title"),
    ],
)
def test_finds_each_problem(text, problem):
    assert ask(text).problems == [problem]


@pytest.mark.parametrize(
    "text", ['"Gilead" [1]', "«Gilead: a novel» [1]", '**"Gilead"** [1]', '"Cabin" é bom, e o [1]']
)
def test_accepts_titles_from_the_list(text):
    assert ask(text).problems == []


def test_keeps_the_good_citation_next_to_a_bad_one():
    answer = ask("Leia o [1] e o [7].")
    assert [citation.number for citation in answer.citations] == [1]
    assert answer.problems == ["unknown_number"]


def test_the_prompt_has_the_request_and_every_book():
    system, user = build_prompt("um pedido", BOOKS, Language.portuguese)
    assert "Portuguese" in system
    assert "um pedido" in user
    for number, title in enumerate(TITLES, 1):
        assert f'"{title}" [{number}]' in user
        assert f"Texto em português {number}" in user
    assert "English text" not in user


def test_the_prompt_uses_the_english_descriptions_when_needed():
    assert "Texto em português" not in build_prompt("a request", BOOKS, Language.english)[1]
    book = make_book(1, "Cabin", description_pt=None)
    assert "English text 1" in build_prompt("um pedido", [book], Language.portuguese)[1]


def test_the_prompt_cleans_and_cuts_the_books():
    book = make_book(1, 'The "Best" Book', description="Good [3] " + "x" * 2000)
    user = build_prompt("a request", [book], Language.english)[1]
    assert '"The Best Book" [1]' in user
    assert "[3]" not in user
    assert user.count("x") < MAX_DESCRIPTION
    assert check_answer('"The Best Book" [1]', [book]).problems == []


def test_does_not_call_the_model_without_books():
    with pytest.raises(ValueError):
        write_answer("a request", [], Language.english, lambda *_: pytest.fail("called the model"))


def reply_with(monkeypatch, body: bytes) -> list:
    requests = []

    def urlopen(request, timeout):
        requests.append(json.loads(request.data))
        return io.BytesIO(body)

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    return requests


def test_ollama_receives_both_messages(monkeypatch):
    requests = reply_with(monkeypatch, b'{"message": {"content": "Oi"}, "done_reason": "stop"}')
    assert llm.ask_ollama("rules", "question") == "Oi"
    assert [message["content"] for message in requests[0]["messages"]] == ["rules", "question"]
    assert requests[0]["stream"] is False
    assert requests[0]["think"] is False


@pytest.mark.parametrize(
    "body", [b'{"message": {"content": "Oi"}, "done_reason": "length"}', b"{}", b"[]", b"<html>"]
)
def test_an_incomplete_answer_is_an_error(monkeypatch, body):
    reply_with(monkeypatch, body)
    with pytest.raises(llm.GenerationError):
        llm.ask_ollama("rules", "question")


def test_ollama_turned_off_is_an_error(monkeypatch):
    def refuse(request, timeout):
        raise urllib.error.URLError(ConnectionRefusedError())

    monkeypatch.setattr(llm.urllib.request, "urlopen", refuse)
    with pytest.raises(llm.GenerationError):
        llm.ask_ollama("rules", "question")
