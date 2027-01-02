"""Web app: the recommendation API plus the static site in frontend/."""

import os
from functools import lru_cache
from pathlib import Path
from threading import Lock, Semaphore

from fastapi import FastAPI

from app.recommender import Recommender
from app.schemas import Language, RecommendationRequest, RecommendationResponse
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


@app.post("/api/recommendations")
def recommend(request: RecommendationRequest) -> RecommendationResponse:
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
    return RecommendationResponse(books=books)


app.frontend("/", directory=FRONTEND_DIR)
