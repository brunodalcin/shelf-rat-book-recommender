import numpy as np
import pytest

from app.embedder import ASSETS_DIR, VECTOR_FILES
from app.glossary import add_missing_terms, replace_romance
from app.keywords import KeywordSearch, build_keywords, split_portuguese_words, split_words
from app.recommender import standardize
from app.storage import read_json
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


@pytest.mark.parametrize("request_text", ["robôs", "Robos", "livro sobre robôs", "Livros de robôs."])
def test_single_terms_come_from_the_glossary(translator, request_text):
    assert translator.translate(request_text) == "robots"


def test_a_single_word_may_be_capitalized(translator):
    assert "forest" in translator.translate("Floresta").lower()


def test_adds_terms_that_the_translator_lost(translator):
    assert "holocaust" in translator.translate("sobreviventes do holocausto").lower()
    assert add_missing_terms("um dragão", "a dragon") == "a dragon"
    assert add_missing_terms("um dragão", "a 1970") == "a 1970 dragon"
    long_request = "um dragão que protege a última cidade do mundo"
    assert add_missing_terms(long_request, "a 1970") == "a 1970"


@pytest.mark.parametrize(
    "request_text, expected",
    [
        ("Um romance histórico sobre a guerra", "Um livro histórico sobre a guerra"),
        ("romances policiais", "livros policiais"),
        ("livros de romance policial", "livros de livro policial"),
        ("Romance entre dois rivais", "livro de amor entre dois rivais"),
        ("um romance proibido", "um livro de amor proibido"),
        ("fantasia com romance e dragões", "fantasia com amor e dragões"),
        ("aventura sem romance", "aventura sem amor"),
        ('algo como "Um Romance Perigoso"', 'algo como "Um Romance Perigoso"'),
        ("gostei de True Romance", "gostei de True Romance"),
        ("parecido com Romance da Pedra do Reino", "parecido com Romance da Pedra do Reino"),
        ("cartas de uma romancista", "cartas de uma romancista"),
    ],
)
def test_romance_is_a_novel_unless_the_request_is_about_love(request_text, expected):
    assert replace_romance(request_text) == expected


def test_translator_understands_romance(translator):
    translation = translator.translate("Um romance francês sobre um casal jovem dos anos sessenta")
    assert "book" in translation.lower()
    assert "expansion" not in translation.lower()


def test_understands_words_without_accents(translator):
    assert translator.translate("mansao") == translator.translate("mansão")
    assert "sister" in translator.translate("duas irmas").lower()


@pytest.mark.parametrize(
    "words", ["horse horses", "recipe recipes", "bee bees", "story stories", "witch witches"]
)
def test_plurals_match_the_singular(words):
    assert len(set(split_words(words))) == 1


@pytest.mark.parametrize(
    "words", ["dragão dragões", "animal animais", "flor flores", "acorda acordado", "mansão mansao"]
)
def test_portuguese_words_match_their_other_forms(words):
    assert len(set(split_portuguese_words(words))) == 1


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
    count = len(read_json(ASSETS_DIR / "books.json.gz"))
    assert all(len(np.load(ASSETS_DIR / name)) == count for name in VECTOR_FILES)
    for name in ("keywords.npz", "keywords_pt.npz"):
        assert len(KeywordSearch(ASSETS_DIR / name).score("book")) == count
