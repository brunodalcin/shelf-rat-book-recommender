"""Talks to the language model. To change the provider, pass another (system, user) -> str function."""

import json
import urllib.request
from http.client import HTTPException

URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen3.5:4b"
# the default context changes with the memory of the GPU
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 400}
# the first request also loads the model
TIMEOUT = 120


class GenerationError(Exception):
    """The model didn't give a complete answer."""


def ask_ollama(system: str, user: str) -> str:
    """Ask the model that Ollama runs on this machine."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # without think=False, this model spends the 400 tokens reasoning and the answer is cut short
    body = {"model": MODEL, "messages": messages, "stream": False, "think": False}
    body["options"] = OPTIONS
    request = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            answer = json.load(response)
        text, reason = answer["message"]["content"], answer["done_reason"]
    except (OSError, HTTPException, ValueError, KeyError, TypeError) as error:
        raise GenerationError(f"Ollama failed: {error!r}") from error
    if not isinstance(text, str):
        raise GenerationError("the answer has no text")
    if reason == "length":
        raise GenerationError("the answer was cut short")
    return text
