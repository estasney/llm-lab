import asyncio
import json
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import override
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from llm_lab.router.client import AsyncRouterClient, RouterClient
from llm_lab.router.models import RouterErrorBody, RouterModel


@dataclass
class FakeRouter:
    models: list[str]
    loaded: set[str] = field(default_factory=set)
    waited: list[str] = field(default_factory=list)
    refusals: dict[str, int] = field(default_factory=dict)
    unknown_route_status: int = 502
    load_seconds: float = 0

    def answer(self, method: str, target: str, body: bytes) -> tuple[int, object]:
        url = urlsplit(target)
        match method, url.path:
            case "GET", "/health":
                return 200, {"status": "ok"}
            case "GET", "/models":
                return 200, {"object": "list", "data": [self.entry(model) for model in self.models]}
            case "POST", "/models/load" | "/models/unload" as route:
                model = json.loads(body)["model"]
                if model in self.refusals:
                    status = self.refusals[model]
                    return status, {"error": {"message": f"refused `{model}`", "type": "refusal", "code": status}}
                if parse_qs(url.query).get("wait") == ["true"]:
                    self.waited.append(model)
                if route == "/models/load":
                    time.sleep(self.load_seconds)
                    self.loaded.add(model)
                else:
                    self.loaded.discard(model)
                return 200, {"success": True}
            case _:
                return self.unknown_route_status, f"no route {url.path}"

    def entry(self, model: str) -> dict[str, object]:
        if model in self.loaded:
            status = {"value": "loaded", "args": ["vllm", "serve", model], "socket": f"/run/{model}.sock"}
        else:
            status = {"value": "unloaded", "args": ["vllm", "serve", model]}
        return {"id": model, "object": "model", "owned_by": "llm-lab-router", "status": status}


def serve(router: FakeRouter) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.reply()

        def do_POST(self) -> None:
            self.reply()

        def reply(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            status, answer = router.answer(self.command, self.path, body)
            match answer:
                case str():
                    content, content_type = answer.encode(), "text/plain"
                case _:
                    content, content_type = json.dumps(answer).encode(), "application/json"
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        @override
        def log_message(self, format: str, *args: object) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    return server


@dataclass
class RouterSetup:
    router: FakeRouter
    base_url: str


@pytest.fixture(
    params=[
        pytest.param(["small"], id="one-model"),
        pytest.param(["small", "large"], id="two-models"),
        pytest.param(["a", "b", "c"], id="three-models"),
    ]
)
def setup(request: pytest.FixtureRequest) -> Iterator[RouterSetup]:
    router = FakeRouter(models=request.param)
    server = serve(router)
    yield RouterSetup(router, f"http://127.0.0.1:{server.server_port}/")
    server.shutdown()
    server.server_close()


def test_list_models_parses_each_router_entry(setup: RouterSetup) -> None:
    """
    Arrange: a router with its first model loaded.
    Act: list the models.
    Assert: each listed model is the parsed router entry, in router order.
    """
    setup.router.loaded.add(setup.router.models[0])

    models = RouterClient(base_url=setup.base_url).list_models()

    assert models == [RouterModel.model_validate(setup.router.entry(model)) for model in setup.router.models]


def test_load_and_unload_change_the_router_state(setup: RouterSetup) -> None:
    """
    Arrange: a router with no loaded model.
    Act: load each model without a wait, then unload each model with a wait.
    Assert: each load left the model loaded, and only the unloads asked to wait.
    """
    client = RouterClient(base_url=setup.base_url)

    for model in setup.router.models:
        client.load_model(model)
    loaded = set(setup.router.loaded)
    for model in setup.router.models:
        client.unload_model_and_wait(model)

    assert loaded == set(setup.router.models)
    assert setup.router.loaded == set()
    assert setup.router.waited == setup.router.models


def test_async_client_changes_the_router_state(setup: RouterSetup) -> None:
    """
    Arrange: a router with no loaded model.
    Act: with the async client, check health, load each model with a wait, unload each model, and list the models.
    Assert: each load asked to wait, and each listed model is the parsed router entry.
    """
    client = AsyncRouterClient(base_url=setup.base_url)

    async def run() -> list[RouterModel]:
        await client.check_health()
        for model in setup.router.models:
            await client.load_model_and_wait(model)
        for model in setup.router.models:
            await client.unload_model(model)
        return await client.list_models()

    models = asyncio.run(run())

    assert setup.router.waited == setup.router.models
    assert models == [RouterModel.model_validate(setup.router.entry(model)) for model in setup.router.models]


@pytest.mark.parametrize("timeout", [pytest.param(0.05, id="50ms"), pytest.param(0.1, id="100ms")])
def test_client_timeout_applies_to_each_request_without_a_wait(setup: RouterSetup, timeout: float) -> None:
    """
    Arrange: a router whose load takes longer than the client timeout.
    Act: load the model without a wait, and load it with a wait.
    Assert: the load without a wait times out, and the load with a wait completes.
    """
    model = setup.router.models[0]
    setup.router.load_seconds = timeout * 4
    client = RouterClient(base_url=setup.base_url, timeout=timeout)

    with pytest.raises(httpx.ReadTimeout):
        client.load_model(model)
    client.load_model_and_wait(model)

    assert setup.router.waited == [model]


@pytest.mark.parametrize(
    ("model", "status"),
    [
        pytest.param("medium", 404, id="unknown-model"),
        pytest.param("large", 409, id="not-loaded"),
        pytest.param("small", 503, id="stopping"),
    ],
)
def test_router_error_has_the_router_message_and_status(setup: RouterSetup, model: str, status: int) -> None:
    """
    Arrange: a router that refuses the model with the status.
    Act: load the model.
    Assert: the error has the status and the message of the router error body.
    """
    setup.router.refusals[model] = status
    client = RouterClient(base_url=setup.base_url)

    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.load_model(model)

    assert caught.value.response.status_code == status
    assert str(caught.value) == RouterErrorBody.model_validate_json(caught.value.response.content).error.message


@pytest.mark.parametrize("status", [pytest.param(500, id="server-error"), pytest.param(502, id="bad-gateway")])
def test_response_without_a_router_error_body_raises_the_httpx_error(setup: RouterSetup, status: int) -> None:
    """
    Arrange: a router that answers an unknown route with the status and a text body.
    Act: check health under a base URL that the router does not know.
    Assert: the error is the httpx status error for the status.
    """
    setup.router.unknown_route_status = status
    client = RouterClient(base_url=f"{setup.base_url}{setup.router.models[0]}/")

    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.check_health()

    with pytest.raises(httpx.HTTPStatusError) as expected:
        caught.value.response.raise_for_status()
    assert caught.value.response.status_code == status
    assert str(caught.value) == str(expected.value)
