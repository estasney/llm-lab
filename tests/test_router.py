import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from llm_lab.router.client import AsyncRouterClient, RouterClient
from llm_lab.router.models import RouterErrorBody, RunningStatus, StoppedStatus


@dataclass
class FakeRouter:
    loaded: set[str] = field(default_factory=set)
    refusals: dict[str, int] = field(default_factory=dict)
    requests: list[httpx.Request] = field(default_factory=list)

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        match request.method, request.url.path:
            case "GET", "/health":
                return httpx.Response(200, json={"status": "ok"})
            case "GET", "/models":
                return httpx.Response(200, json={"object": "list", "data": [self.entry("small"), self.entry("large")]})
            case "POST", "/models/load" | "/models/unload" as path:
                model = json.loads(request.content)["model"]
                if model in self.refusals:
                    status = self.refusals[model]
                    return httpx.Response(
                        status,
                        json={"error": {"message": f"refused `{model}`", "type": "refusal", "code": status}},
                    )
                if path == "/models/load":
                    self.loaded.add(model)
                else:
                    self.loaded.discard(model)
                return httpx.Response(200, json={"success": True})
            case _:
                return httpx.Response(502, text="bad gateway")

    def entry(self, model: str) -> dict[str, object]:
        if model in self.loaded:
            status = {"value": "loaded", "args": ["vllm", "serve", model], "socket": f"/run/{model}.sock"}
        else:
            status = {"value": "unloaded", "args": ["vllm", "serve", model]}
        return {"id": model, "object": "model", "owned_by": "llm-lab-router", "status": status}


@dataclass
class RouterSetup:
    router: FakeRouter
    client: RouterClient
    async_client: AsyncRouterClient


@pytest.fixture
def setup() -> RouterSetup:
    router = FakeRouter()
    transport = httpx.MockTransport(router.handle)
    return RouterSetup(
        router,
        RouterClient(base_url="http://router:8000/", http_client=httpx.Client(transport=transport)),
        AsyncRouterClient(base_url="http://router:8000/", http_client=httpx.AsyncClient(transport=transport)),
    )


def test_load_model_changes_the_listed_status(setup: RouterSetup) -> None:
    """
    Arrange: a router with no loaded model.
    Act: load `small` and list the models.
    Assert: `small` is loaded with a socket, and `large` is stopped.
    """
    setup.client.load_model("small", wait=True)

    models = {model.id: model.status for model in setup.client.list_models()}

    assert models == {
        "small": RunningStatus(value="loaded", args=["vllm", "serve", "small"], socket=Path("/run/small.sock")),
        "large": StoppedStatus(value="unloaded", args=["vllm", "serve", "large"]),
    }


def test_async_client_reaches_the_same_routes(setup: RouterSetup) -> None:
    """
    Arrange: a router with no loaded model.
    Act: check health, load and unload `large`, and list the models with the async client.
    Assert: `large` is stopped, and each request went to its route.
    """

    async def run() -> list[str]:
        async with setup.async_client as client:
            await client.check_health()
            await client.load_model("large", wait=False)
            await client.unload_model("large", wait=True)
            return [model.status.value for model in await client.list_models()]

    assert asyncio.run(run()) == ["unloaded", "unloaded"]
    assert [(request.method, str(request.url)) for request in setup.router.requests] == [
        ("GET", "http://router:8000/health"),
        ("POST", "http://router:8000/models/load?wait=false"),
        ("POST", "http://router:8000/models/unload?wait=true"),
        ("GET", "http://router:8000/models"),
    ]


def test_timeout_applies_to_each_request_without_a_wait() -> None:
    """
    Arrange: a client with a timeout of 30 seconds, and a client without a timeout argument.
    Act: load a model with and without a wait on each client.
    Assert: a wait has no timeout, the given timeout applies, and the httpx default applies without a timeout argument.
    """
    router = FakeRouter()
    transport = httpx.MockTransport(router.handle)
    given = RouterClient(base_url="http://router:8000", timeout=30, http_client=httpx.Client(transport=transport))
    default = RouterClient(base_url="http://router:8000", http_client=httpx.Client(transport=transport))

    given.load_model("small", wait=True)
    given.load_model("small", wait=False)
    default.load_model("small", wait=False)

    assert [request.extensions["timeout"] for request in router.requests] == [
        httpx.Timeout(None).as_dict(),
        httpx.Timeout(30).as_dict(),
        httpx.Timeout(5).as_dict(),
    ]


@pytest.mark.parametrize(("model", "status"), [("medium", 404), ("large", 409), ("small", 503)])
def test_router_error_has_the_router_message_and_status(setup: RouterSetup, model: str, status: int) -> None:
    """
    Arrange: a router that refuses the model with the status.
    Act: load the model.
    Assert: the error has the status and the message of the router error body.
    """
    setup.router.refusals[model] = status

    with pytest.raises(httpx.HTTPStatusError) as caught:
        setup.client.load_model(model, wait=False)

    assert caught.value.response.status_code == status
    assert str(caught.value) == RouterErrorBody.model_validate_json(caught.value.response.content).error.message


def test_response_without_a_router_error_body_raises_the_httpx_error() -> None:
    """
    Arrange: a server that answers with a status 502 and a text body.
    Act: check the health.
    Assert: the error is the httpx status error.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(502, text="bad gateway"))

    with (
        RouterClient(base_url="http://router:8000", http_client=httpx.Client(transport=transport)) as client,
        pytest.raises(httpx.HTTPStatusError, match="502 Bad Gateway"),
    ):
        client.check_health()
