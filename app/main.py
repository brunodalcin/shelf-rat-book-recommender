"""Web app: the recommendation API plus the static site in frontend/."""

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI

from app.recommender import Recommender
from app.schemas import Language, RecommendationRequest, RecommendationResponse
from app.translator import Translator

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"

# Vercel sets VERCEL=1; the interactive API docs stay available only on your machine
app = FastAPI(
    title="ShelfRat", openapi_url=None if os.getenv("VERCEL") else "/openapi.json"
)


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    """Load the model and the books once, on the first request."""
    return Recommender()


@lru_cache(maxsize=1)
def get_translator() -> Translator:
    """Load the translator only if someone writes in Portuguese."""
    return Translator()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/recommendations")
def recommend(request: RecommendationRequest) -> RecommendationResponse:
    query = request.query
    if request.language == Language.portuguese:
        query = get_translator().translate(query)
    books = get_recommender().recommend(
        query, request.mood, request.category, request.min_year, request.limit
    )
    return RecommendationResponse(books=books)


app.frontend("/", directory=FRONTEND_DIR)
