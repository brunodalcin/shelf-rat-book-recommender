"""Measure how often the search finds the right book, and how long it takes.

Each line of evals/*.jsonl has the isbn of a book and a request for it, without the title or the
author, in English and in Portuguese. Use dev to choose between ideas and test only at the end.

Run from the project root: python -m scripts.evaluate dev
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from app.recommender import Recommender
from app.translator import Translator

EVALS_DIR = Path(__file__).parent.parent / "evals"


def read_requests(name: str) -> list[dict]:
    lines = (EVALS_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def summarize(positions: np.ndarray) -> dict[str, float]:
    """positions: the place of the right book in each ranking, starting from 1."""
    return {
        "top 1": np.mean(positions == 1),
        "top 5": np.mean(positions <= 5),
        "MRR@10": np.mean(np.where(positions <= 10, 1 / positions, 0)),
    }


def measure(recommender: Recommender, translator: Translator, requests: list[dict], language: str):
    places = {book.isbn13: place for place, book in enumerate(recommender._books)}
    positions, times = [], []
    for request in requests:
        text, original = request[language], None
        start = time.perf_counter()
        if language == "pt":
            # not translator.translate, which remembers repeated requests
            text = recommender.find_name(text) or translator._translate(text)
            original = request[language] if text != request[language] else None
        scores = recommender._score(text, original)
        np.argsort(-scores)
        times.append(1000 * (time.perf_counter() - start))
        positions.append(1 + np.sum(scores > scores[places[request["id"]]]))
    return np.array(positions), np.array(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=["dev", "test"])
    parser.add_argument("--save", type=Path, help="save the positions, to compare two versions")
    arguments = parser.parse_args()

    recommender, translator = Recommender(), Translator()
    requests = read_requests(arguments.name)
    saved = {}
    for language in ("en", "pt"):
        measure(recommender, translator, requests[:5], language)  # warm up
        positions, times = measure(recommender, translator, requests, language)
        saved[language] = positions.tolist()
        results = "  ".join(f"{name} {value:.1%}" for name, value in summarize(positions).items())
        middle, slowest = np.percentile(times, [50, 95])
        print(f"{language}  {results}  median {middle:.0f} ms  p95 {slowest:.0f} ms")
    if arguments.save:
        arguments.save.write_text(json.dumps(saved))


if __name__ == "__main__":
    main()
