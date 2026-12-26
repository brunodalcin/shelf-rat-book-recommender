"""Adds the category and the emotion scores to new books, using local models."""

import re

import numpy as np
import pandas as pd

from scripts.build_index import embed_all

CHILDREN = re.compile(r"juvenile|children's|picture books|board books", re.I)
FICTION = re.compile(r"(?<!non)(?<!non-)(?<!non )\bfiction\b|\bnovels?\b|romance|fantasy|manga|comic", re.I)
NONFICTION = re.compile(
    r"non-?\s?fiction|biograph|autobiograph|memoir|self-help|business|economics|psychology|"
    r"politic|philosophy|cook|science /|mathematics|health|religion|history /|juvenile literature",
    re.I,
)
NEIGHBORS = 15

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"


def is_fiction_by_subject(subjects: list[str]) -> bool | None:
    """Read the answer from the library subjects, or None when they don't tell."""
    text = " | ".join(subjects)
    if FICTION.search(text):
        return True
    return False if NONFICTION.search(text) else None


def predict_fiction(vectors: np.ndarray, known: np.ndarray, is_fiction: np.ndarray, exclude_self=False):
    """Predict from the most similar books whose answer is known."""
    similarity = vectors @ known.T
    if exclude_self:
        np.fill_diagonal(similarity, -1)
    nearest = np.argpartition(-similarity, NEIGHBORS, axis=1)[:, :NEIGHBORS]
    # compare with the average because one class is much larger than the other
    return is_fiction[nearest].mean(axis=1) > is_fiction.mean()


def add_categories(books: pd.DataFrame) -> pd.DataFrame:
    answers = books["subject"].map(is_fiction_by_subject)
    known = answers.notna().to_numpy()
    vectors = embed_all((books["title"] + ". " + books["description"]).tolist()).astype(np.float32)
    known_answers = answers[known].astype(bool).to_numpy()

    check = predict_fiction(vectors[known], vectors[known], known_answers, exclude_self=True)
    print(f"Categories: {known.sum()} from subjects, {(~known).sum()} predicted")
    print(f"  fiction accuracy: {check[known_answers].mean():.2f}")
    print(f"  nonfiction accuracy: {(~check[~known_answers]).mean():.2f}")

    fiction = np.empty(len(books), dtype=bool)
    fiction[known] = known_answers
    fiction[~known] = predict_fiction(vectors[~known], vectors[known], known_answers)
    children = books["subject"].map(lambda s: bool(CHILDREN.search(" | ".join(s)))).to_numpy()

    names = np.where(fiction, "Fiction", "Nonfiction")
    names = np.where(children, np.char.add("Children's ", names), names)
    return books.assign(simple_categories=names)


def add_emotions(books: pd.DataFrame) -> pd.DataFrame:
    """Score every sentence and keep the average of each emotion per book."""
    import torch
    from transformers import pipeline

    gpu = torch.cuda.is_available()
    classifier = pipeline(
        "text-classification",
        model=EMOTION_MODEL,
        top_k=None,
        device=0 if gpu else -1,
        dtype=torch.float16 if gpu else torch.float32,
    )
    sentences = books["description"].str.split(r"(?<=[.!?])\s+", regex=True).explode().str.strip()
    sentences = sentences[sentences.str.len() > 0]
    print(f"Emotions: {len(sentences)} sentences")

    results = classifier(sentences.tolist(), batch_size=64, truncation=True)
    scores = pd.DataFrame(
        [{item["label"]: item["score"] for item in result} for result in results],
        index=sentences.index,
    )
    return books.join(scores.groupby(level=0).mean())
