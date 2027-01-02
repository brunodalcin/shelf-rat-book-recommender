import io
import json
import urllib.error

import pytest

from app import llm
from app.answer import (
    MAX_DESCRIPTION,
    MAX_EXCERPT,
    WARNING,
    build_prompt,
    check_answer,
    write_answer,
)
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


def reply_in_order(*replies: str):
    """A fake model, and the messages that it receives."""
    calls, pending = [], iter(replies)

    def generate(system: str, user: str) -> str:
        calls.append((system, user))
        return next(pending)

    return generate, calls


def ask(text: str, books=BOOKS, language=Language.portuguese, fits: str = "YES"):
    return write_answer("um pedido", books, language, reply_in_order(text, fits)[0])


def numbers(answer) -> list[int]:
    return [citation.number for citation in answer.citations]


def test_a_good_answer_has_the_text_of_the_model_and_two_other_books():
    answer = ask(' "Scaling Up" [2] ajuda. Prefira o [2]. ')
    assert answer.problems == []
    assert answer.text == (
        '"Scaling Up" [2] ajuda. Prefira o [2].\n\n'
        "Outras opções da busca, que podem não atender a tudo que você pediu. "
        "O que a descrição diz:\n\n"
        '"Gilead: A Novel" [1]: Texto em português 1\n\n'
        '"Cabin" [3]: Texto em português 3'
    )
    isbns = [citation.isbn13 for citation in answer.citations]
    assert isbns == [BOOKS[1].isbn13, BOOKS[0].isbn13, BOOKS[2].isbn13]


@pytest.mark.parametrize(
    ("text", "expected"),
    [('"Gilead" [1]', [1, 2, 3]), ('"Scaling Up" [2]', [2, 1, 3]), ('"Os irmaos" [5]', [5, 1, 2])],
)
def test_the_other_books_follow_the_order_of_the_search(text, expected):
    assert numbers(ask(text)) == expected


def test_shows_fewer_books_when_the_search_found_fewer():
    assert numbers(ask('"Gilead" [1]', BOOKS[:2])) == [1, 2]
    alone = ask('"Gilead" [1]', BOOKS[:1])
    assert numbers(alone) == [1]
    assert alone.text == '"Gilead" [1]'


def test_does_not_repeat_another_edition_of_a_book():
    titles = ["Cabin", "CABIN!", "Gilead", "Gilead", "Scaling Up"]
    books = [make_book(number, title) for number, title in enumerate(titles, 1)]
    assert numbers(ask('"Cabin" [1]', books)) == [1, 3, 5]


def test_the_excerpt_is_short_and_in_the_language_of_the_answer():
    long = make_book(2, 'The "Best" Book', description_pt="Bom [3] dia, " + "restaurá-la " * 100)
    books = [BOOKS[0], long, make_book(3, "Cabin", description_pt=None)]
    *_, second, third = ask('"Gilead" [1]', books).text.split("\n\n")
    title, excerpt = second.split(": ")
    assert title == '"The Best Book" [2]'
    assert excerpt.startswith("Bom dia, restaurá-la") and excerpt.endswith("restaurá-la…")
    assert len(excerpt) <= MAX_EXCERPT
    assert third == '"Cabin" [3]: English text 3'


def test_the_other_books_in_english():
    text = ask('"Gilead" [1]', language=Language.english).text
    assert (
        "Other options from the search, which may not match everything you asked for. "
        "What the description says:"
    ) in text
    assert "English text 2" in text and "português" not in text


@pytest.mark.parametrize("reply", ["YES", " yes.\n"])
def test_a_book_that_fits_has_no_warning(reply):
    answer = ask('"Gilead" [1]', fits=reply)
    assert answer.fits is True
    assert answer.text.startswith('"Gilead" [1]\n\nOutras')


@pytest.mark.parametrize("language", Language)
@pytest.mark.parametrize("reply", ["NO", "", "Maybe", "YES and NO"])
def test_warns_when_the_book_may_not_fit(reply, language):
    answer = ask('"Gilead" [1]', language=language, fits=reply)
    assert answer.fits is False
    assert answer.problems == []
    assert numbers(answer) == [1, 2, 3]
    good = ask('"Gilead" [1]', language=language).text
    assert answer.text == f"{WARNING[language]}\n\n{good}"


def test_warns_about_the_only_book():
    answer = ask('"Gilead" [1]', BOOKS[:1], fits="NO")
    assert answer.text == (
        "Nenhum livro da busca parece atender bem ao seu pedido. O mais próximo:\n\n"
        '"Gilead" [1]'
    )


def test_judges_only_the_recommended_book():
    generate, calls = reply_in_order('"Cabin" [3]', "YES")
    write_answer("um pedido", BOOKS, Language.portuguese, generate)
    assert len(calls) == 2
    assert calls[1][1] == (
        'Request: um pedido\n\nBook:\n"Cabin" [1]\n'
        "Author: Someone (2000)\nDescription: Texto em português 3"
    )


def test_does_not_judge_a_text_with_problems():
    generate, calls = reply_in_order("Leia o [7].")
    answer = write_answer("um pedido", BOOKS, Language.portuguese, generate)
    assert answer.fits is None
    assert answer.text == "Leia o [7]."
    assert len(calls) == 1


def test_an_error_in_the_second_call_is_raised():
    def generate(system, user):
        if "YES or NO" in system:
            raise llm.GenerationError("no answer")
        return '"Gilead" [1]'

    with pytest.raises(llm.GenerationError):
        write_answer("um pedido", BOOKS, Language.portuguese, generate)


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
        ('Leia "Gilead", [2].', "unknown_title"),
        ('Leia "Gilead" e o [2].', "unknown_title"),
        ("Leia Gilead [2].", "unknown_title"),
        ("Leia o [1].", "unknown_title"),
        ('"Cabin" é bom, e o [1]', "unknown_title"),
        ('"Gilead" [1] e "Cabin" [3]', "many_books"),
    ],
)
def test_finds_each_problem_and_adds_nothing_to_the_text(text, problem):
    answer = ask(text)
    assert answer.problems == [problem]
    assert answer.text == text.strip()


@pytest.mark.parametrize(
    "text", ['"Gilead" [1]', "«Gilead: a novel» [1]", '**"Gilead"** [1]', '"Gilead", [1]']
)
def test_accepts_the_title_of_the_book(text):
    assert ask(text).problems == []


def test_keeps_the_good_citation_next_to_a_bad_one():
    answer = ask("Leia o [1] e o [7].")
    assert numbers(answer) == [1]
    assert answer.problems == ["unknown_number", "many_books"]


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
    assert user.split("Description: ")[1].startswith("Good x")
    assert len(user.split("Description: ")[1].split("\n")[0]) == MAX_DESCRIPTION == 1500
    assert check_answer('"The Best Book" [1]', [book]).problems == []


def test_quotes_leave_the_prompt_but_stay_in_the_excerpt():
    text = 'O "homem dos insetos" e a “rainha” «má»'
    books = [BOOKS[0], make_book(2, "Cabin", description_pt=text)]
    assert "O homem dos insetos e a rainha má" in build_prompt("x", books, Language.portuguese)[1]
    assert text in ask('"Gilead" [1]', books).text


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
    assert requests[0]["options"] == llm.OPTIONS


@pytest.mark.parametrize(
    "body",
    [
        b'{"message": {"content": "Oi"}, "done_reason": "length"}',
        b'{"message": {"content": null}, "done_reason": "stop"}',
        b"{}",
        b"[]",
        b"<html>",
    ],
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
