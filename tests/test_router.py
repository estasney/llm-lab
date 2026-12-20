import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import pytest

from llm_lab.router.client import RouterClient
from llm_lab.router.models import RunningStatus, StoppedStatus


@dataclass
class FakeRouter:
    loaded: set[str] = field(default_factory=set)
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
                if model not in {"small", "large"}:
                    return httpx.Response(
                        404,
                        json={
                            "error": {
                                "message": f"the router has no model `{model}`",
                                "type": "not_found_error",
                                "code": 404,
                            }
                        },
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


@pytest.fixture
def setup() -> RouterSetup:
    router = FakeRouter()
    transport = httpx.MockTransport(router.handle)
    client = RouterClient(
        "http://router:8000/",
        httpx.Client(transport=transport),
        httpx.AsyncClient(transport=transport),
    )
    return RouterSetup(router, client)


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


def test_async_methods_reach_the_same_routes(setup: RouterSetup) -> None:
    """
    Arrange: a router with no loaded model.
    Act: check health, load and unload `large`, and list the models with the async methods.
    Assert: `large` is stopped, and each request went to its route.
    """

    async def run() -> list[str]:
        await setup.client.acheck_health()
        await setup.client.aload_model("large", wait=False)
        await setup.client.aunload_model("large", wait=True)
        return [model.status.value for model in await setup.client.alist_models()]

    assert asyncio.run(run()) == ["unloaded", "unloaded"]
    assert [(request.method, str(request.url)) for request in setup.router.requests] == [
        ("GET", "http://router:8000/health"),
        ("POST", "http://router:8000/models/load?wait=false"),
        ("POST", "http://router:8000/models/unload?wait=true"),
        ("GET", "http://router:8000/models"),
    ]


def test_wait_removes_the_client_timeout(setup: RouterSetup) -> None:
    """
    Arrange: a router.
    Act: load a model with and without a wait.
    Assert: only the request with a wait has no timeout.
    """
    setup.client.load_model("small", wait=True)
    setup.client.load_model("small", wait=False)

    timeouts = [request.extensions["timeout"] for request in setup.router.requests]

    assert timeouts == [httpx.Timeout(None).as_dict(), httpx.Timeout(5).as_dict()]


def test_router_error_message_is_the_error_message(setup: RouterSetup) -> None:
    """
    Arrange: a router without the model `medium`.
    Act: load `medium`.
    Assert: the error has the message and the status of the router.
    """
    with pytest.raises(httpx.HTTPStatusError, match="the router has no model `medium`") as caught:
        setup.client.load_model("medium", wait=False)

    assert caught.value.response.status_code == 404


def test_response_without_a_router_error_body_raises_the_httpx_error() -> None:
    """
    Arrange: a server that answers with a status 502 and a text body.
    Act: check the health.
    Assert: the error is the httpx status error.
    """
    transport = httpx.MockTransport(lambda request: httpx.Response(502, text="bad gateway"))
    client = RouterClient(
        "http://router:8000", httpx.Client(transport=transport), httpx.AsyncClient(transport=transport)
    )

    with pytest.raises(httpx.HTTPStatusError, match="502 Bad Gateway"):
        client.check_health()
