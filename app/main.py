"""Web app: the recommendation API plus the static site in frontend/."""

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock, Semaphore

from fastapi import FastAPI

from app.answer import write_answer
from app.llm import GenerationError, ask_modal, has_modal
from app.recommender import Recommender
from app.schemas import (
    AnswerResponse,
    Book,
    Language,
    RecommendationRequest,
    RecommendationResponse,
)
from app.translator import Translator

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# Vercel sets VERCEL=1; the interactive API docs stay available only on your machine
app = FastAPI(
    title="ShelfRat", openapi_url=None if os.getenv("VERCEL") else "/openapi.json"
)


# without it, simultaneous first requests load one copy of the models each and run out of memory
loading = Lock()
# each search needs up to 150 MB while it runs, and the server has 2 GB
searching = Semaphore(4)
load_recommender = lru_cache(maxsize=1)(Recommender)
load_translator = lru_cache(maxsize=1)(Translator)


def get_recommender() -> Recommender:
    """Load the models and the books once, on the first request."""
    with loading:
        return load_recommender()


def get_translator() -> Translator:
    """Load the translator only if someone writes in Portuguese."""
    with loading:
        return load_translator()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


def find_books(request: RecommendationRequest) -> tuple[list[Book], bool]:
    """The books, and whether the request is for books similar to another one."""
    query, original = request.query, None
    recommender = get_recommender()
    with searching:
        # before the translation, which would change the title
        if cited := recommender.find_cited(request.query):
            books = recommender.recommend_similar(
                cited, request.mood, request.category, request.min_year, request.limit
            )
        else:
            if request.language == Language.portuguese:
                query = recommender.find_name(query) or get_translator().translate(query)
                # names and requests already in English have nothing to search in Portuguese
                original = request.query if query != request.query else None
            books = recommender.recommend(
                query, request.mood, request.category, request.min_year, request.limit, original
            )
    return books, bool(cited)


@app.post("/api/recommendations")
def recommend(request: RecommendationRequest) -> RecommendationResponse:
    books, _ = find_books(request)
    return RecommendationResponse(books=books)


@app.post("/api/answer")
def answer(request: RecommendationRequest) -> AnswerResponse:
    """Why one of the books fits. Searches again, to not trust a list sent by the browser."""
    only_books = AnswerResponse(text=None)
    # the model was only evaluated in Portuguese
    if request.language != Language.portuguese or not has_modal():
        return only_books
    books, is_similar = find_books(request)
    # the model judges if the book is the one described, which makes no sense for a similar one
    if is_similar or not books:
        return only_books
    try:
        written = write_answer(request.query, books, request.language, ask_modal)
    except GenerationError as error:
        # the message never has the request, the answer or the key
        print(f"no answer: {error}")
        return only_books
    return only_books if written.problems else AnswerResponse(text=written.text)


app.frontend("/", directory=FRONTEND_DIR)
