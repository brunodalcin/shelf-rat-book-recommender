"""Finds the book that a request gives as an example, as in "something like Gone Girl"."""

import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from typing import TypedDict

import numpy as np

from app.glossary import only_words, remove_introduction, simplify
from app.keywords import PORTUGUESE_STOP_WORDS, STOP_WORDS
from app.schemas import Book

Author = tuple[str, str]  # last name and first initial

ARTICLE = re.compile(r"^(?:the|an?|os?|as|uma?) ")
INDEFINITE_ARTICLE = re.compile(r"(?:an?|uma?) ")
SUBTITLE = re.compile(r"\s*(?::|\(|, or,| - )", re.I)
NAME_PREFIXES = {"sir", "saint", "professor"}
NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "phd", "md"}

# what comes before the title
STRONG = (
    r"tipo|como|parecid[oa]s? com|semelhantes? a|igua(?:l|is) a|(?:no )?estilo(?: d[eoa])?|"
    r"na (?:linha|pegada) d[eoa]|que lembr[ea]m?|"
    r"(?<!would )(?<!'d )like|similar to|in the (?:vein|style) of|along the lines of|"
    r"reminds? me of|for fans of"
)
# these don't ask for anything by themselves: "li 1984 no avião"
WEAK = (
    r"gostei (?:muito )?d[eoa]|curti|amei|adorei|(?:pra|para) quem (?:curtiu|amou|leu|gostou d[eoa])|"
    r"li|acabei(?: de ler)?|terminei(?: de ler)?|"
    r"loved|liked|enjoyed|finished"
)
COMPARISON = re.compile(
    rf"\b(?:(?P<weak>{WEAK})|{STRONG})\s+(?:(?:[oa]|the) (?:livro|s[eé]rie|saga|book|novel|series) )?",
    re.I,
)
ASKS_FOR_MORE = re.compile(
    r"\b(?:like|similar|more|another|next|else|parecid|semelhante|mais|outr[oa]|algo|tipo|assim)", re.I
)
ASKS_FOR_SIMILAR = re.compile(r"\b(?:like|similar|next|parecid|semelhante|assim)", re.I)
DISLIKED = re.compile(
    r"\b(?:odiei|odiava|detestei|detesto|nao (?:gostei|curti|amei|quero)|nada (?:tipo|como|parecid[oa])|"
    r"hated?|disliked|(?:didn.?t|did not|don.?t|do not) (?:like|love|enjoy|want)|nothing like|not like)\b"
)
# where the title may end
SEPARATOR = re.compile(
    r"[,.?!;:(]|\s(?:-|and|but|or|by|with|for|please|e|mas|ou|so que|so|por favor|para|pra|com|d[eoa])\s",
    re.I,
)
# a lowercase word this common in the descriptions is a subject, not the title of a book
COMMON_WORD = 10
LOWERCASE_WORD = re.compile(r"(?<![^\W\d_])[a-zß-öø-ÿ][^\W\d_]*")
TWO_WORKS = re.compile(r"(.+?)(?: and | & | ?/ ?| ?; )(.+)", re.I)
GUIDE = re.compile(r"\b(?:handbook|guide|companion|study|notes|sparknotes|workbook|summary)\b")
EDITION = re.compile(
    r"\b(?:edition|anniversary|movie tie in|read aloud|illustrated|deluxe|coloring book|boxed)\b"
)
NOT_NAMES = STOP_WORDS | PORTUGUESE_STOP_WORDS | {"me", "one", "voce", "nos"}


class PortugueseNames(TypedDict):
    names: list[str]
    links: int  # articles about the book in Wikipedia, to choose between books with the same name


def main_title(title: str) -> str:
    return SUBTITLE.split(title)[0].strip() or title


def remove_article(words: str) -> str:
    return ARTICLE.sub("", words)


def title_key(title: str) -> str:
    """The same result for "The Hobbit" and "hobbit"."""
    return remove_article(only_words(title))


def find_author(name: str) -> Author | None:
    """The same result for "Rowling, J.K." and "J. K. Rowling"."""
    last, _, first = name.partition(",")
    words = only_words(f"{first} {last}").replace("ph d", "phd").split()
    words = [word for word in words if word not in NAME_SUFFIXES]
    if len(words) > 1 and words[0] in NAME_PREFIXES:
        words = words[1:]
    return (words[-1], words[0][0]) if words else None


def find_authors(names: Iterable[str]) -> set[Author]:
    return {find_author(name) for name in names} - {None}


def split_works(title: str) -> tuple[str, str] | None:
    """The two sides of "Animal Farm and 1984", which may also be one title with "and"."""
    match = TWO_WORKS.fullmatch(title)
    return match.groups() if match else None


def same_work(a: Book, b: Book) -> bool:
    """Whether two books are the same work, as in "X" and "X Read-Aloud Edition"."""
    if not find_authors(a.authors) & find_authors(b.authors):
        return False
    short, long = sorted((title_key(main_title(book.title)) for book in (a, b)), key=len)
    if short == long:
        return True
    # one word is not enough: "Caesar" and "Caesar's Women" are two books
    enough = " " in short or EDITION.search(long[len(short) :])
    return long.startswith(f"{short} ") and bool(enough)


def contains(words: str, name: str) -> bool:
    return f" {name} " in f" {words} "


class CitedBooks:
    def __init__(self, books: list[Book], portuguese: dict[str, PortugueseNames]):
        self._titles = [only_words(book.title) for book in books]
        self._keys = [title_key(main_title(book.title)) for book in books]
        self._authors = [find_authors(book.authors) for book in books]
        self._links = [portuguese.get(book.isbn13, {}).get("links", 0) for book in books]
        # without the names in other alphabets, which have no words here
        self._author_names = {only_words(name) for book in books for name in book.authors} - {""}
        self._by_author = defaultdict(list)
        # names as they are written, and without the article
        self._written, self._names = defaultdict(set), defaultdict(set)
        for position, book in enumerate(books):
            for author in self._authors[position]:
                self._by_author[author].append(position)
            for title in [book.title, *portuguese.get(book.isbn13, {}).get("names", [])]:
                for name in (only_words(title), only_words(main_title(title))):
                    self._written[name].add(position)
                    self._names[remove_article(name)].add(position)
        # "Animal Farm" finds "Animal Farm and 1984", because 1984 is also a book of the author
        self._first_works = {}
        for position, book in enumerate(books):
            works = split_works(main_title(book.title))
            if works and any(
                self._keys[other] == title_key(works[1])
                for author in self._authors[position]
                for other in self._by_author[author]
            ):
                self._first_works[position] = title_key(works[0])
                self._written[only_words(works[0])].add(position)
                self._names[title_key(works[0])].add(position)
        self._sorted_keys = sorted((key, position) for position, key in enumerate(self._keys))
        self._common_words = self._find_common_words(books)

    def _find_common_words(self, books: list[Book]) -> set[str]:
        """The titles with one word that the descriptions often use as a normal word."""
        counts = Counter()
        for book in books:
            counts.update(LOWERCASE_WORD.findall(book.description))
            counts.update(LOWERCASE_WORD.findall(book.description_pt or ""))
        totals = Counter()
        for word, count in counts.items():
            totals[simplify(word)] += count
        return {name for name in self._names if totals[name] >= COMMON_WORD}

    def find(self, request: str) -> list[int] | None:
        """Positions of the editions of the cited book, or None if the request isn't of this kind."""
        if request.isupper():
            request = request.lower()
        # the request may be the title of a book: "Like Water for Chocolate"
        if title_key(remove_introduction(request)) in self._names:
            return None
        if DISLIKED.search(simplify(request)):
            return None
        for form in COMPARISON.finditer(request):
            needs_more = form["weak"] and not ASKS_FOR_MORE.search(request)
            may_be_subject = form["weak"] and not ASKS_FOR_SIMILAR.search(request)
            for name in self._possible_names(request[form.end() :]):
                # "authors like Stephen King" isn't about the book "Stephen King's Danse Macabre"
                if only_words(name) in self._author_names:
                    break
                if needs_more and " " not in title_key(name):
                    continue
                if self._is_subject(name, may_be_subject):
                    continue
                if found := self._look_up(name):
                    return self._choose_author(found)
        return None

    def _possible_names(self, text: str) -> Iterator[str]:
        """The whole text, and then shorter and shorter parts of it."""
        yield text
        for separator in reversed(list(SEPARATOR.finditer(text))):
            yield text[: separator.start()]

    def _is_subject(self, name: str, may_be_subject: bool) -> bool:
        """Whether a lowercase name with an article is a subject, as in "like a fairy tale"."""
        if name != name.lower():
            return False
        words = only_words(name)
        # "a little princess" has the article of the title
        if INDEFINITE_ARTICLE.match(words) and words not in self._written:
            return True
        # "I loved the sea and want another adventure"
        return may_be_subject and remove_article(words) in self._common_words

    def _look_up(self, name: str) -> set[int]:
        """Every book with this name, which may be of different authors."""
        words = only_words(name)
        key = remove_article(words)
        if all(word in NOT_NAMES for word in key.split()):
            return set()
        if " " in key:
            return self._names.get(key, set()) | self._find_series(key)
        if re.search(r"[^\W_]", name)[0].isupper():
            return self._names.get(key, set())
        if key.isdigit() and len(key) < 4:
            return set()
        if words != key and words in self._written:
            # "the road" has the article of the title, so it isn't any road
            return self._written[words]
        if key in self._common_words:
            return set()
        # "terror" is a subject, and "the terror" is a book
        return (self._names if words != key else self._written).get(key, set())

    def _find_series(self, key: str) -> set[int]:
        """Books that start with this name, if an author has at least two: "Harry Potter"."""
        start = bisect_left(self._sorted_keys, (f"{key} ",))
        # "!" is the next character after the space
        end = bisect_left(self._sorted_keys, (f"{key}!",))
        found = {position for _, position in self._sorted_keys[start:end]}
        named = found | self._names.get(key, set())
        counts = Counter(author for position in named for author in self._authors[position])
        return {p for p in found if any(counts[author] >= 2 for author in self._authors[p])}

    def _choose_author(self, found: set[int]) -> list[int]:
        """Keep the books of the best known author, or of the one with more editions."""
        by_author = defaultdict(list)
        for position in sorted(found):
            for author in sorted(self._authors[position]) or [None]:
                by_author[author].append(position)
        return max(
            by_author.values(),
            key=lambda books: (max(self._links[position] for position in books), len(books)),
        )

    def excluded(self, cited: list[int]) -> np.ndarray:
        """Mask of the books that can't be an answer: the book, its editions, guides and author."""
        authors = set.intersection(*(self._authors[position] for position in cited))
        own = {position for author in authors for position in self._by_author[author]}
        last_names = {last for last, _ in authors if len(last) > 3}
        cited_keys = {self._keys[position] for position in cited}
        cited_keys |= {self._first_works[p] for p in cited if p in self._first_works}
        # guides to other books of the author too; with one word, "Gone" would remove good books
        names = cited_keys | {self._keys[position] for position in own}
        names = {name for name in names if " " in name} | self._find_series_names(cited_keys, own)
        mask = np.zeros(len(self._titles), dtype=bool)
        for position, (title, key) in enumerate(zip(self._titles, self._keys)):
            mask[position] = bool(
                position in own
                or key in cited_keys
                or any(contains(title, name) for name in names)
                or (GUIDE.search(title) and any(contains(title, name) for name in cited_keys))
                # the guide "The Hunger Games", when the cited book is "The Hunger Games Trilogy"
                or (" " in key and any(name.startswith(f"{key} ") for name in cited_keys))
                or any(contains(title, last) for last in last_names)
            )
        return mask

    def _find_series_names(self, cited_keys: set[str], own: set[int]) -> set[str]:
        """What the cited book and another one of the author start with: "harry potter"."""
        series = set()
        for cited in cited_keys:
            for position in own:
                shared = []
                for word, other in zip(cited.split(), self._keys[position].split()):
                    if word != other:
                        break
                    shared.append(word)
                while shared and shared[-1] in NOT_NAMES:
                    shared.pop()
                if len(shared) > 1:
                    series.add(" ".join(shared))
        return series
