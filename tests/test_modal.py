import io
import json
import runpy
import sys
import traceback
import urllib.error
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import llm
from deploy import modal_app
from scripts import evaluate_answers

GOOD = {"text": "Oi", "done_reason": "stop", "stats": {}}
URL, KEY, SECRET = "https://private-address.example", "wk-private", "ws-private"


@pytest.fixture(autouse=True)
def variables(monkeypatch):
    for name, value in zip(llm.MODAL_VARIABLES, (URL, KEY, SECRET)):
        monkeypatch.setenv(name, value)


def reply_with(monkeypatch, result: bytes | Exception) -> list:
    requests = []

    def urlopen(request, timeout):
        requests.append((request, timeout))
        if isinstance(result, Exception):
            raise result
        return io.BytesIO(result)

    monkeypatch.setattr(llm.urllib.request, "urlopen", urlopen)
    return requests


def test_modal_receives_the_messages_and_the_key(monkeypatch):
    requests = reply_with(monkeypatch, b'{"text": "Oi", "done_reason": "stop"}')
    assert llm.ask_modal("rules", "question") == "Oi"
    [(request, timeout)] = requests
    assert request.full_url == URL
    assert json.loads(request.data) == {"system": "rules", "user": "question"}
    assert request.get_header("Modal-key") == KEY
    assert request.get_header("Modal-secret") == SECRET
    assert timeout == 120


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (urllib.error.HTTPError(URL, 401, KEY, {}, None), "Modal failed: 401"),
        (urllib.error.HTTPError(URL, 429, KEY, {}, None), "Modal failed: 429"),
        (urllib.error.HTTPError(URL, 502, KEY, {}, None), "Modal failed: 502"),
        (TimeoutError(SECRET), "Modal failed: TimeoutError"),
        (ValueError(f"Invalid header value {SECRET}"), "Modal failed: ValueError"),
        (b'{"text": "Oi", "done_reason": "length"}', "the answer was cut short"),
        (b'{"text": null, "done_reason": "stop"}', "the answer has no text"),
        (b"{}", "Modal failed: KeyError"),
        (b"<html>", "Modal failed: JSONDecodeError"),
    ],
)
def test_a_modal_failure_is_an_error_without_the_key(monkeypatch, result, message):
    reply_with(monkeypatch, result)
    with pytest.raises(llm.GenerationError) as error:
        llm.ask_modal("rules", "question")
    assert str(error.value) == message
    shown = "".join(traceback.format_exception(error.value))
    assert not any(private in shown for private in (URL, KEY, SECRET))


@pytest.mark.parametrize("name", llm.MODAL_VARIABLES)
def test_does_not_call_modal_without_a_variable(monkeypatch, name):
    requests = reply_with(monkeypatch, b"{}")
    monkeypatch.delenv(name)
    with pytest.raises(llm.GenerationError, match="set MODAL_LLM_URL"):
        llm.ask_modal("rules", "question")
    assert requests == []


class FakeModel:
    """Stands for the GPU container, and for the call that it runs."""

    def __init__(self, result):
        self.result, self.calls, self.cancelled = result, [], False
        self.generate = self

    def __call__(self):
        return self

    def spawn(self, system, user):
        self.calls.append((system, user))
        return self

    def get(self, timeout):
        assert timeout < llm.TIMEOUT
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    def cancel(self, terminate_containers):
        self.cancelled = terminate_containers


def serve(monkeypatch, result=None) -> tuple[TestClient, FakeModel, dict]:
    """The web function without Modal. Modal itself refuses the requests without a key."""
    model, usage = FakeModel(result or GOOD), {}
    monkeypatch.setattr(modal_app, "Model", model)
    monkeypatch.setattr(modal_app, "usage", usage)
    web = FastAPI()

    @web.post("/")
    def ask(question: modal_app.Question):
        return modal_app.ask.local(question)

    return TestClient(web), model, usage


def test_the_server_answers_and_counts(monkeypatch):
    client, model, usage = serve(monkeypatch)
    response = client.post("/", json={"system": "rules", "user": "question"})
    assert response.status_code == 200
    assert response.json() == {"text": "Oi", "done_reason": "stop"}
    assert model.calls == [("rules", "question")]
    assert list(usage.values()) == [1]


def test_the_server_refuses_a_long_text_without_the_gpu(monkeypatch):
    client, model, usage = serve(monkeypatch)
    text = "x" * (modal_app.MAX_CHARACTERS // 2)
    assert client.post("/", json={"system": text, "user": text}).status_code == 200
    assert client.post("/", json={"system": text, "user": text + "x"}).status_code == 413
    assert len(model.calls) == 1
    assert list(usage.values()) == [1]


def test_the_server_stops_at_the_daily_limit(monkeypatch):
    client, model, usage = serve(monkeypatch)
    monkeypatch.setattr(modal_app, "DAILY_LIMIT", 2)
    body = {"system": "rules", "user": "question"}
    assert [client.post("/", json=body).status_code for _ in range(4)] == [200, 200, 429, 429]
    assert len(model.calls) == 2


@pytest.mark.parametrize("failure", [TimeoutError(), RuntimeError("private")])
def test_a_model_failure_stops_the_gpu(monkeypatch, failure):
    client, model, _ = serve(monkeypatch, failure)
    response = client.post("/", json={"system": "rules", "user": "question"})
    assert response.status_code == 502
    assert "private" not in response.text
    assert model.cancelled


class FakeLangfuse:
    """Keeps all that would be sent to Langfuse. Fails in the chosen step."""

    def __init__(self, fails=None):
        self.fails, self.sent, self.ended = fails, [], 0

    def step(self, name, values):
        if self.fails == name:
            raise RuntimeError("marker")
        self.sent.append(values)

    def __call__(self, **options):
        self.step("client", options)
        return self

    def start_observation(self, **fields):
        self.step("start", fields)
        return self

    def update(self, **fields):
        self.step("update", fields)

    def end(self):
        self.step("end", {})
        self.ended += 1


def use_langfuse(monkeypatch, fails=None) -> FakeLangfuse:
    langfuse = FakeLangfuse(fails)
    module = None if fails == "import" else SimpleNamespace(Langfuse=langfuse)
    monkeypatch.setitem(sys.modules, "langfuse", module)
    return langfuse


STATS = {
    "prompt_eval_count": 900,
    "eval_count": 80,
    "load_duration": 1_500_000_000,
    "total_duration": 4_000_000_000,
}
BODY = {"system": "marker rules", "user": "marker question"}


@pytest.mark.parametrize(
    ("result", "status", "sent"),
    [
        (
            {"text": "marker", "done_reason": "stop", "stats": STATS},
            200,
            {
                "output": "marker",
                "usage_details": {"input": 900, "output": 80},
                "metadata": {"load_s": 1.5, "generate_s": 2.5, "done_reason": "stop"},
            },
        ),
        (
            {"text": "marker", "done_reason": "length", "stats": {"eval_count": 400}},
            200,
            {
                "output": "marker",
                "usage_details": {"output": 400},
                "metadata": {"done_reason": "length"},
                "level": "WARNING",
            },
        ),
        (
            RuntimeError("marker"),
            502,
            {
                "usage_details": {},
                "metadata": {},
                "level": "ERROR",
                "status_message": "RuntimeError",
            },
        ),
    ],
)
def test_the_text_goes_only_in_the_input_and_the_output(monkeypatch, capsys, result, status, sent):
    client, _, _ = serve(monkeypatch, result)
    langfuse = use_langfuse(monkeypatch)
    assert client.post("/", json=BODY).status_code == status
    assert langfuse.sent == [
        {"flush_at": 1, "timeout": 5},
        {
            "name": "answer",
            "as_type": "generation",
            "model": llm.MODAL_MODEL,
            "input": [
                {"role": "system", "content": "marker rules"},
                {"role": "user", "content": "marker question"},
            ],
        },
        sent,
        {},
    ]
    assert langfuse.ended == 1
    assert "marker" not in capsys.readouterr().out


@pytest.mark.parametrize("result", [GOOD, TimeoutError()])
@pytest.mark.parametrize(
    ("gpu_started_at", "expected"),
    [(1012.5, {"cold_start": True, "start_wait_s": 12.5}), (990.0, {"cold_start": False})],
)
def test_the_record_says_if_the_gpu_had_to_start(monkeypatch, result, gpu_started_at, expected):
    client, _, usage = serve(monkeypatch, result)
    langfuse = use_langfuse(monkeypatch)
    monkeypatch.setattr(modal_app.time, "time", lambda: 1000.0)
    usage[modal_app.GPU_STARTED_AT] = gpu_started_at
    client.post("/", json=BODY)
    metadata = langfuse.sent[2]["metadata"]
    metadata.pop("done_reason", None)
    assert metadata == expected


@pytest.mark.parametrize("fails", ["import", "client", "start", "update", "end"])
@pytest.mark.parametrize(("result", "status"), [(GOOD, 200), (TimeoutError(), 502)])
def test_a_langfuse_failure_does_not_change_the_answer(monkeypatch, capsys, fails, result, status):
    client, model, _ = serve(monkeypatch, result)
    use_langfuse(monkeypatch, fails)
    response = client.post("/", json=BODY)
    assert response.status_code == status
    if status == 200:
        assert response.json() == {"text": "Oi", "done_reason": "stop"}
    assert len(model.calls) == 1
    printed = capsys.readouterr().out
    assert "Langfuse failed: " in printed
    assert "marker" not in printed


def test_the_gpu_starts_even_if_the_time_is_not_saved(monkeypatch):
    class BrokenDict:
        def __setitem__(self, key, value):
            raise ConnectionError

    started = []
    monkeypatch.setattr(modal_app, "usage", BrokenDict())
    monkeypatch.setattr(modal_app, "start_ollama", lambda: started.append(True))
    modal_app.Model._get_user_cls().start._get_raw_f()(None)
    assert started == [True]


def test_ollama_returns_the_counters_without_the_rest(monkeypatch):
    answer = {"message": {"content": "Oi"}, "done_reason": "stop", "context": [1]} | STATS
    reply_with(monkeypatch, json.dumps(answer).encode())
    assert llm.chat("rules", "question") == ("Oi", "stop", STATS)


@pytest.mark.parametrize("digests", [{}, {llm.MODAL_MODEL: "492e37dc6907"}])
def test_does_not_use_another_file_of_the_model(monkeypatch, digests):
    monkeypatch.setattr(modal_app, "read_digests", lambda: digests)
    monkeypatch.setattr(llm, "chat", lambda *_: pytest.fail("called the model"))
    with pytest.raises(RuntimeError):
        modal_app.Model().generate.local("rules", "question")


def test_the_settings_that_limit_the_cost_and_the_access(monkeypatch):
    settings = {}

    def record(name):
        return lambda **options: settings.update({name: options}) or (lambda target: target)

    class FakeApp:
        def __init__(self, name):
            self.cls = record("Model")

        def function(self, **options):
            return lambda target: settings.update({target.__name__: options}) or target

    class FakeImage:
        """Accepts every step of an image, and keeps the variables."""

        def __getattr__(self, name):
            return lambda *_, **__: self

        def env(self, variables):
            settings["variables"] = variables
            return self

    monkeypatch.setattr(modal_app.modal, "Image", FakeImage())
    monkeypatch.setattr(modal_app.modal, "App", FakeApp)
    monkeypatch.setattr(modal_app.modal, "fastapi_endpoint", record("endpoint"))
    runpy.run_path(modal_app.__file__)

    assert settings["endpoint"] == {"method": "POST", "requires_proxy_auth": True}
    assert settings["ask"]["max_containers"] == 1
    model = settings["Model"]
    assert model["gpu"] == ["L4", "A10"]
    assert (model["min_containers"], model["max_containers"]) == (0, 1)
    assert model["scaledown_window"] == 60
    assert model["timeout"] == 120
    assert model["retries"] == 0
    assert settings["variables"]["OLLAMA_LLM_LIBRARY"] == "cuda_v12"


def evaluate(monkeypatch, path, options, generate):
    """Run the evaluation with ten requests, and return the providers that it called."""
    calls = []

    def fake(name):
        return lambda system, user: calls.append(name) or generate(len(calls))

    models = {"ollama": llm.MODEL, "modal": llm.MODAL_MODEL}
    providers = {name: (fake(name), model) for name, model in models.items()}
    monkeypatch.setattr(evaluate_answers, "PROVIDERS", providers)
    requests = [{"id": "1", "pt": "um livro sobre uma família"}] * 10
    monkeypatch.setattr(evaluate_answers, "read_requests", lambda split: requests)
    monkeypatch.setattr("sys.argv", ["evaluate_answers", "--save", str(path), *options])
    evaluate_answers.main()
    return calls


@pytest.mark.parametrize(
    ("options", "used", "model"),
    [([], "ollama", "qwen3.5:4b\n"), (["--provider", "modal"], "modal", "qwen3.5:4b-q4_K_M\n")],
)
def test_the_evaluation_uses_the_chosen_provider(monkeypatch, tmp_path, options, used, model):
    path = tmp_path / "answers.md"
    calls = evaluate(monkeypatch, path, options, lambda count: "no citation")
    assert calls == [used, used]  # one to load the model and one answer
    assert f"model           {model}" in path.read_text(encoding="utf-8")


def test_the_evaluation_loads_the_model_once_for_two_starts(monkeypatch, tmp_path):
    options = ["--start", "6", "8"]
    calls = evaluate(monkeypatch, tmp_path / "a.md", options, lambda count: "no citation")
    assert len(calls) == 1 + 2


def test_the_evaluation_stops_when_the_server_is_down(monkeypatch, tmp_path):
    def generate(count):
        if count in (2, 4, 5, 6):  # the third call works, so the count starts again
            raise llm.GenerationError("Modal failed: 502")
        return "no citation"

    path = tmp_path / "answers.md"
    starts = [str(number) for number in range(10)]
    calls = evaluate(monkeypatch, path, ["--start", *starts], generate)
    assert len(calls) == 6
    saved = path.read_text(encoding="utf-8")
    assert "valid answers   0 of 5" in saved
    assert "stopped         after 3 failures in a row, 5 of 10 requests done" in saved


def test_the_evaluation_stops_if_the_model_does_not_load(monkeypatch, tmp_path):
    def generate(count):
        assert count == 1
        raise llm.GenerationError("Modal failed: 502")

    with pytest.raises(llm.GenerationError):
        evaluate(monkeypatch, tmp_path / "answers.md", [], generate)
