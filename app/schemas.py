"""Request and response formats of the API."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, Field, StringConstraints


def drop_invalid_unicode(value):
    """Remove broken characters that JSON allows but the tokenizer can't encode."""
    return value.encode("utf-8", "ignore").decode("utf-8") if isinstance(value, str) else value


class Mood(StrEnum):
    joy = "joy"
    fear = "fear"
    sadness = "sadness"
    surprise = "surprise"
    anger = "anger"


class Category(StrEnum):
    fiction = "Fiction"
    nonfiction = "Nonfiction"
    childrens_fiction = "Children's Fiction"
    childrens_nonfiction = "Children's Nonfiction"


class Language(StrEnum):
    english = "en"
    portuguese = "pt"


class RecommendationRequest(BaseModel):
    query: Annotated[
        str,
        # first, so that the spaces are removed before counting the letters
        StringConstraints(strip_whitespace=True, min_length=3, max_length=500),
        BeforeValidator(drop_invalid_unicode),
    ]
    language: Language = Language.english
    mood: Mood | None = None
    category: Category | None = None
    min_year: int | None = Field(default=None, ge=1800, le=2100)
    limit: int = Field(default=5, ge=3, le=5)


class Book(BaseModel):
    isbn13: str
    title: str
    authors: list[str]
    description: str
    description_pt: str | None = None
    category: str
    thumbnail: str | None
    published_year: int | None
    average_rating: float | None
    num_pages: int | None


class RecommendationResponse(BaseModel):
    books: list[Book]


class AnswerResponse(BaseModel):
    text: str | None  # None = show only the books
