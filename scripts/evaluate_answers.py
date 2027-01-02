"""Measure how often the model recommends one book that the search found, and cites it right.

Uses 1 in every 10 requests from evals/dev.jsonl, in Portuguese, and saves the answers for a person
to read: a valid citation doesn't mean that the text is true. Needs Ollama running on this machine.
With --provider modal, uses the server of deploy/modal_app.py instead, and costs money.

Run from the project root: python -m scripts.evaluate_answers --save answers.md [--start 3 5]
"""

import argparse
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.answer import Answer, Generate, write_answer
from app.llm import MODAL_MODEL, MODEL, GenerationError, ask_modal, ask_ollama
from app.main import recommend
from app.schemas import Book, Language, RecommendationRequest
from scripts.evaluate import read_requests

PROVIDERS = {"ollama": (ask_ollama, MODEL), "modal": (ask_modal, MODAL_MODEL)}
# so many in a row mean that the server is down, and each new try can cost money
MAX_FAILURES = 3


@dataclass
class Result:
    request: str
    expected: str
    books: list[Book]
    answer: Answer | None  # None when the model failed
    error: str
    seconds: float

    @property
    def problems(self) -> list[str]:
        return list(self.answer.problems) if self.answer else ["generation_error"]


def search(request: dict) -> list[Book]:
    return recommend(RecommendationRequest(query=request["pt"], language="pt")).books


def answer_request(request: dict, books: list[Book], generate: Generate) -> Result:
    answer, error = None, ""
    start = time.perf_counter()
    try:
        answer = write_answer(request["pt"], books, Language.portuguese, generate)
    except GenerationError as failure:
        error = str(failure)
    return Result(request["pt"], request["id"], books, answer, error, time.perf_counter() - start)


def answer_requests(
    requests: list[dict], found: list[list[Book]], generate: Generate
) -> list[Result]:
    results = []
    for request, books in zip(requests, found):
        results.append(answer_request(request, books, generate))
        last = results[-MAX_FAILURES:]
        if len(last) == MAX_FAILURES and not any(result.answer for result in last):
            break
    return results


def summarize(results: list[Result], model: str) -> str:
    valid = sum(not result.problems for result in results)
    problems = Counter(str(problem) for result in results for problem in result.problems)
    # the answer can't cite the right book when the search didn't find it
    findable = [r for r in results if r.expected in {book.isbn13 for book in r.books}]
    # an answer with problems isn't shown, so it doesn't count
    shown = [(r, [c.isbn13 for c in r.answer.citations]) for r in findable if not r.problems]
    first = sum(isbns[0] == r.expected for r, isbns in shown)
    among = sum(r.expected in isbns for r, isbns in shown)
    warned = [r for r in results if not r.problems and not r.answer.fits]
    wrong_warnings = sum(r.answer.citations[0].isbn13 == r.expected for r in warned)
    # the same books without the model
    search_first = sum(r.books[0].isbn13 == r.expected for r in findable)
    search_among = sum(r.expected in [book.isbn13 for book in r.books[:3]] for r in findable)
    books = Counter(len(result.answer.citations) for result in results if result.answer)
    times = [result.seconds for result in results]
    return "\n".join([
        f"model           {model}",
        f"valid answers   {valid} of {len(results)}",
        f"problems        {dict(problems) or 'none'}",
        f"right book      found by the search in {len(findable)} requests",
        f"  recommended   {first}  (first of the search: {search_first})",
        f"  among shown   {among}  (first 3 of the search: {search_among})",
        f"warnings        {len(warned)}  (on the right book: {wrong_warnings})",
        f"books cited     {', '.join(f'{n}: {books[n]} answers' for n in sorted(books))}",
        f"time            median {np.median(times):.1f} s  slowest {max(times):.1f} s",
    ])


def write_section(number: int, result: Result) -> str:
    """One request of the report, in Portuguese, with the text exactly as the model wrote it."""
    books = [f"{n}. {b.title} ({', '.join(b.authors)})" for n, b in enumerate(result.books, 1)]
    text = result.answer.text if result.answer else result.error
    status = f"REPROVADA: {', '.join(result.problems)}" if result.problems else "sem problemas"
    place = next((n for n, b in enumerate(result.books, 1) if b.isbn13 == result.expected), None)
    return "\n\n".join([
        f"## {number}. {result.request}",
        "\n".join(books),
        "\n".join(f"> {line}" for line in text.splitlines()),
        f"- Conferência do código: {status}\n"
        f"- Livro esperado: {f'o {place} da lista' if place else 'não estava na lista'}"
        f" (ISBN {result.expected})\n"
        "- Presta? sim / não, por quê:",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=Path, required=True, help="where to save the answers")
    parser.add_argument(
        "--start", type=int, choices=range(10), nargs="+", default=[0], help="first requests"
    )
    parser.add_argument("--provider", choices=PROVIDERS, default="ollama", help="where it runs")
    arguments = parser.parse_args()

    requests = [r for start in arguments.start for r in read_requests("dev")[start::10]]
    found = [search(request) for request in requests]
    generate, model = PROVIDERS[arguments.provider]
    generate("Answer with one word.", "Hello")  # load the model before measuring the time
    results = answer_requests(requests, found, generate)

    summary = summarize(results, model)
    if len(results) < len(requests):
        summary += f"\nstopped         after {MAX_FAILURES} failures in a row, {len(results)} of"
        summary += f" {len(requests)} requests done"
    print(summary)
    sections = [write_section(number, result) for number, result in enumerate(results, 1)]
    header = f"# Respostas com citação\n\n```text\n{summary}\n```"
    arguments.save.parent.mkdir(parents=True, exist_ok=True)
    arguments.save.write_text("\n\n".join([header, *sections]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
