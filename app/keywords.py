"""Keyword search (BM25): scores books by the words they share with the request."""

import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# usual BM25 settings: how fast repeated words stop counting, and how much long texts lose
SATURATION = 1.2
LENGTH_PENALTY = 0.75
STOP_WORDS = set(
    "a an the of and to in is that are for with his her he she it as on by from who about how "
    "what where when my their they be was were or at this i you we".split()
)


def remove_ending(word: str) -> str:
    """The same result for 'horse' and 'horses', 'story' and 'stories', 'bee' and 'bees'."""
    if len(word) > 3:
        word = re.sub(r"(?<=[^s])s$", "", word)
    if len(word) > 4:
        word = re.sub(r"(ing|ed|e)$", "", word)
    return re.sub(r"(?<=..)i$", "y", word)


def split_words(text: str) -> list[str]:
    """Lowercase words without the most common endings, so 'dragons' finds 'dragon'."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [remove_ending(word) for word in words if word not in STOP_WORDS]


def build_keywords(texts: list[str], path: Path) -> None:
    """Save the score that each word gives to each book."""
    counts = [Counter(split_words(text)) for text in texts]
    lengths = np.array([sum(count.values()) for count in counts])
    penalties = SATURATION * (1 - LENGTH_PENALTY + LENGTH_PENALTY * lengths / lengths.mean())

    found = defaultdict(list)
    for book, count in enumerate(counts):
        for word, times in count.items():
            found[word].append((book, times))

    words = sorted(found)
    books, weights = [], []
    for word in words:
        ids, times = np.array(found[word]).T
        rarity = np.log(1 + (len(texts) - len(ids) + 0.5) / (len(ids) + 0.5))
        books.append(ids)
        weights.append(rarity * times * (SATURATION + 1) / (times + penalties[ids]))

    np.savez_compressed(
        path,
        words=np.array(" ".join(words)),
        ends=np.cumsum([len(ids) for ids in books]),
        books=np.concatenate(books).astype(np.uint16),
        weights=np.concatenate(weights).astype(np.float16),
        total=len(texts),
    )


class KeywordSearch:
    def __init__(self, path: Path):
        with np.load(path) as data:
            words = str(data["words"]).split(" ")
            ends = data["ends"].tolist()
            self._books = data["books"]
            self._weights = data["weights"].astype(np.float32)
            self._total = int(data["total"])
        self._ranges = dict(zip(words, zip([0, *ends], ends)))

    def score(self, query: str) -> np.ndarray:
        scores = np.zeros(self._total, dtype=np.float32)
        for word in set(split_words(query)):
            if word in self._ranges:
                start, end = self._ranges[word]
                scores[self._books[start:end]] += self._weights[start:end]
        return scores
