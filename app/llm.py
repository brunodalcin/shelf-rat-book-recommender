"""Talks to the language model. To change the provider, pass another (system, user) -> str function."""

import json
import os
import urllib.request
from http.client import HTTPException

URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"
# the full name of the same file, because the short name can change to another one
MODAL_MODEL = "qwen3.5:4b-q4_K_M"
# the default context changes with the memory of the GPU
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 400}
# the first request also loads the model
TIMEOUT = 120
FAILURES = (OSError, HTTPException, ValueError, KeyError, TypeError)
# how much work the answer took, without any text. The durations are in nanoseconds
COUNTERS = ("prompt_eval_count", "eval_count", "load_duration", "total_duration")
MODAL_VARIABLES = ("MODAL_LLM_URL", "MODAL_LLM_KEY", "MODAL_LLM_SECRET")


class GenerationError(Exception):
    """The model didn't give a complete answer."""


def post(url: str, body: dict, headers: dict[str, str] | None = None) -> dict:
    headers = {"Content-Type": "application/json"} | (headers or {})
    request = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def chat(system: str, user: str, model: str = MODEL) -> tuple[str, str, dict[str, int]]:
    """Ask Ollama on this machine. Returns the text, why the model stopped and the counters."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # without think=False, this model spends the 400 tokens reasoning and the answer is cut short
    body = {"model": model, "messages": messages, "stream": False, "think": False}
    answer = post(URL, body | {"options": OPTIONS})
    stats = {name: answer[name] for name in COUNTERS if name in answer}
    return answer["message"]["content"], answer["done_reason"], stats


def check_text(text: str, reason: str) -> str:
    if not isinstance(text, str):
        raise GenerationError("the answer has no text")
    if reason == "length":
        raise GenerationError("the answer was cut short")
    return text


def ask_ollama(system: str, user: str) -> str:
    """Ask the model that Ollama runs on this machine."""
    try:
        text, reason, _ = chat(system, user)
    except FAILURES as error:
        raise GenerationError(f"Ollama failed: {error!r}") from error
    return check_text(text, reason)


def has_modal() -> bool:
    """Without the variables, the site works and shows only the books."""
    return all(os.environ.get(name) for name in MODAL_VARIABLES)


def ask_modal(system: str, user: str) -> str:
    """Ask the same model on the server of deploy/modal_app.py."""
    if not has_modal():
        raise GenerationError(f"set {', '.join(MODAL_VARIABLES)}")
    url, key, secret = (os.environ[name] for name in MODAL_VARIABLES)
    try:
        body = {"system": system, "user": user}
        answer = post(url, body, {"Modal-Key": key, "Modal-Secret": secret})
        text, reason = answer["text"], answer["done_reason"]
    except FAILURES as error:
        # only the status or the type, because the message of the error can have the key
        cause = getattr(error, "code", type(error).__name__)
        raise GenerationError(f"Modal failed: {cause}") from None
    return check_text(text, reason)
