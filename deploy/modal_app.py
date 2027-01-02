"""Runs the language model on Modal, behind a web address that asks for a key.

Needs the budget of the Modal workspace set first, because each request can turn on a GPU.

Run from the project root:
    modal run -m deploy.modal_app::download    # only once: saves the model in a Volume, without GPU
    modal deploy -m deploy.modal_app           # DAILY_LIMIT=90 in the environment changes the limit
    modal app stop shelfrat-llm                # turns it off
    modal container list                       # has to be empty after the stop
"""

import json
import os
import subprocess
import time
import urllib.request
from datetime import UTC, datetime

import modal
from fastapi import HTTPException
from pydantic import BaseModel

from app import llm

# the same version and the same file that were evaluated on the local machine
OLLAMA = "https://github.com/ollama/ollama/releases/download/v0.40.26/ollama-linux-amd64.tar.zst"
OLLAMA_SHA256 = "af4d3fd9162092b20626fcf1c28903d45fffe4b32a58a10343121467122a802d"
MODEL_DIGEST = "d8b0f5e9760c"
MODELS_FOLDER = "/models"

MAX_CHARACTERS = 12_000
DAILY_LIMIT = int(os.environ.get("DAILY_LIMIT", "50"))
# less than the 120 s that the app waits, so the app receives the error
MAX_WAIT = 110

base = modal.Image.debian_slim(python_version="3.13").uv_pip_install("fastapi==0.168.5")
web_image = base.add_local_python_source("app")
model_image = (
    base.apt_install("curl", "zstd")
    .run_commands(
        f"curl -fsSL {OLLAMA} -o /tmp/ollama.tar.zst"
        f" && echo '{OLLAMA_SHA256}  /tmp/ollama.tar.zst' | sha256sum -c"
        " && tar -x --zstd -f /tmp/ollama.tar.zst -C /usr"
        " && rm /tmp/ollama.tar.zst"
    )
    # cuda_v13, the default, compiles its code for the GPU at every start, and takes over a minute.
    # cuda_v12 comes compiled for the L4 and the A10
    .env({"OLLAMA_MODELS": MODELS_FOLDER, "OLLAMA_LLM_LIBRARY": "cuda_v12"})
    .add_local_python_source("app")
)

app = modal.App("shelfrat-llm")
volume = modal.Volume.from_name("shelfrat-models", create_if_missing=True, version=2)
usage = modal.Dict.from_name("shelfrat-usage", create_if_missing=True)


class Question(BaseModel):
    system: str
    user: str


def read_digests() -> dict[str, str]:
    """The name and the digest of each model that Ollama has."""
    with urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=10) as response:
        return {model["name"]: model["digest"] for model in json.load(response)["models"]}


def check_model() -> None:
    if not read_digests().get(llm.MODAL_MODEL, "").startswith(MODEL_DIGEST):
        raise RuntimeError(f"{llm.MODAL_MODEL} is missing or is not the file that was evaluated")


def start_ollama() -> subprocess.Popen:
    server = subprocess.Popen(["ollama", "serve"])
    deadline = time.monotonic() + 60
    while True:
        try:
            read_digests()
            return server
        except OSError:
            if server.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.1)


@app.function(image=model_image, volumes={MODELS_FOLDER: volume}, timeout=30 * 60)
def download() -> None:
    server = start_ollama()
    subprocess.run(["ollama", "pull", llm.MODAL_MODEL], check=True)
    check_model()
    server.terminate()
    server.wait()
    volume.commit()


@app.cls(
    image=model_image,
    volumes={MODELS_FOLDER: volume},
    gpu=["L4", "A10"],  # the A10 costs more, and is used only when there is no L4 free
    cpu=2,
    memory=8192,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    timeout=120,
    retries=0,
)
class Model:
    @modal.enter()
    def start(self) -> None:
        start_ollama()

    @modal.method()
    def generate(self, system: str, user: str) -> dict[str, str]:
        # not in start: Modal keeps restarting a container that fails to start, with the GPU on
        check_model()
        text, done_reason = llm.chat(system, user, llm.MODAL_MODEL)
        return {"text": text, "done_reason": done_reason}


def count_request() -> None:
    """Refuse the request if today's limit was reached."""
    today = datetime.now(UTC).date().isoformat()
    count = usage.get(today, 0)
    if count >= DAILY_LIMIT:
        raise HTTPException(429, "daily limit reached")
    usage[today] = count + 1


# one request at a time, because two at once could read the same count
@app.function(
    image=web_image,
    env={"DAILY_LIMIT": str(DAILY_LIMIT)},
    max_containers=1,
    timeout=120,
)
@modal.fastapi_endpoint(method="POST", requires_proxy_auth=True)
def ask(question: Question) -> dict[str, str]:
    if len(question.system) + len(question.user) > MAX_CHARACTERS:
        raise HTTPException(413, "the text is too long")
    count_request()
    call = Model().generate.spawn(question.system, question.user)
    try:
        return call.get(timeout=MAX_WAIT)
    except Exception as error:
        # without this, a request that nobody waits for would keep the GPU on
        call.cancel(terminate_containers=True)
        raise HTTPException(502, "the model failed") from error
