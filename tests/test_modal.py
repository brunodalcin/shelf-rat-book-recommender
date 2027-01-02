import io
import json
import runpy
import traceback
import urllib.error

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import llm
from deploy import modal_app
from scripts import evaluate_answers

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
    model, usage = FakeModel(result or {"text": "Oi", "done_reason": "stop"}), {}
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

    monkeypatch.setattr(modal_app.modal, "App", FakeApp)
    monkeypatch.setattr(modal_app.modal, "fastapi_endpoint", record("endpoint"))
    runpy.run_path(modal_app.__file__)

    assert settings["endpoint"] == {"method": "POST", "requires_proxy_auth": True}
    assert settings["ask"]["max_containers"] == 1
    model = settings["Model"]
    assert model["gpu"] == ["L4", "A10"]
    assert (model["min_containers"], model["max_containers"]) == (0, 1)
    assert model["scaledown_window"] == 60
    assert model["retries"] == 0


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
    assert "valid answers   0 of 5" in path.read_text(encoding="utf-8")


def test_the_evaluation_stops_if_the_model_does_not_load(monkeypatch, tmp_path):
    def generate(count):
        assert count == 1
        raise llm.GenerationError("Modal failed: 502")

    with pytest.raises(llm.GenerationError):
        evaluate(monkeypatch, tmp_path / "answers.md", [], generate)
