import json

import numpy as np
import pytest

from app.embedder import ASSETS_DIR, VECTOR_FILES
from app.keywords import KeywordSearch, build_keywords
from app.recommender import standardize
from app.translator import Translator, is_english


@pytest.fixture(scope="module")
def translator():
    return Translator()


def test_translates_portuguese_to_english(translator):
    translation = translator.translate("Um menino procura um tesouro em uma ilha").lower()
    assert "boy" in translation
    assert "treasure" in translation
    assert "island" in translation


def test_keeps_requests_already_in_english(translator):
    request = "How to manage money and get out of debt"
    assert translator.translate(request) == request
    assert not is_english("Um livro como The Lord of the Rings")


def test_translates_the_longest_request(translator):
    assert translator.translate("livro " * 83)


def test_keywords_prefer_the_book_that_shares_rare_words(tmp_path):
    texts = ["The dragon and the king", "The king and the queen", "A king without a crown"]
    build_keywords(texts, tmp_path / "keywords.npz")
    search = KeywordSearch(tmp_path / "keywords.npz")
    assert search.score("dragons and kings").argmax() == 0
    assert search.score("the of spaceship").tolist() == [0, 0, 0]


def test_standardize_accepts_a_search_that_found_nothing():
    assert standardize(np.zeros(3)).tolist() == [0, 0, 0]


def test_search_files_cover_the_whole_catalog():
    count = len(json.loads((ASSETS_DIR / "books.json").read_text(encoding="utf-8")))
    assert all(len(np.load(ASSETS_DIR / name)) == count for name in VECTOR_FILES)
    assert len(KeywordSearch(ASSETS_DIR / "keywords.npz").score("book")) == count
