import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import override
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest

from llm_lab.router.client import AsyncRouterClient, RouterClient
from llm_lab.router.models import FailedStatus, ModelDefinition, RouterErrorBody, RouterModel


@dataclass
class FakeRouter:
    definitions: dict[UUID, ModelDefinition]
    loaded: set[UUID] = field(default_factory=set)
    failed: set[UUID] = field(default_factory=set)
    waited: list[UUID] = field(default_factory=list)
    refusals: dict[UUID, int] = field(default_factory=dict)
    unknown_route_status: int = 502
    load_seconds: float = 0

    def answer(self, method: str, target: str, body: bytes) -> tuple[int, object]:
        url = urlsplit(target)
        match method, url.path:
            case "GET", "/health":
                return 200, {"status": "ok"}
            case "GET", "/models":
                return 200, {
                    "object": "list",
                    "data": [self.entry(definition_id) for definition_id in self.definitions],
                }
            case "POST", "/models":
                definition_id = uuid4()
                self.definitions[definition_id] = ModelDefinition.model_validate_json(body)
                return 201, {"definition_id": str(definition_id)}
            case "DELETE", path if path.startswith("/models/"):
                del self.definitions[UUID(path.removeprefix("/models/"))]
                return 200, {"success": True}
            case "POST", "/models/load" | "/models/unload" as route:
                definition_id = UUID(json.loads(body)["definition_id"])
                if definition_id in self.refusals:
                    status = self.refusals[definition_id]
                    message = f"refused `{definition_id}`"
                    return status, {"error": {"message": message, "type": "refusal", "code": status}}
                if parse_qs(url.query).get("wait") == ["true"]:
                    self.waited.append(definition_id)
                if route == "/models/load":
                    time.sleep(self.load_seconds)
                    self.loaded.add(definition_id)
                else:
                    self.loaded.discard(definition_id)
                return 200, {"success": True}
            case _:
                return self.unknown_route_status, f"no route {url.path}"

    def entry(self, definition_id: UUID) -> dict[str, object]:
        definition = self.definitions[definition_id]
        args = [*(definition.command or ["vllm", "serve"]), definition.source, *definition.arguments]
        if definition_id in self.loaded:
            status = {"value": "loaded", "args": args, "socket": f"/run/{definition_id}.sock"}
        elif definition_id in self.failed:
            last_stop = {"reason": "exited", "message": "the backend ended", "time": "2026-01-02T03:04:05Z"}
            status = {"value": "failed", "args": args, "last_stop": last_stop}
        else:
            status = {"value": "unloaded", "args": args}
        return {
            "id": definition.name,
            "object": "model",
            "owned_by": "llm-lab-router",
            "definition_id": str(definition_id),
            "status": status,
        }


def serve(router: FakeRouter) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.reply()

        def do_POST(self) -> None:
            self.reply()

        def do_DELETE(self) -> None:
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


@pytest.fixture
def serve_router() -> Iterator[Callable[[FakeRouter], str]]:
    servers: list[ThreadingHTTPServer] = []

    def start(router: FakeRouter) -> str:
        server = serve(router)
        servers.append(server)
        return f"http://127.0.0.1:{server.server_port}/"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def router() -> FakeRouter:
    return FakeRouter(
        definitions={uuid4(): ModelDefinition(name=name, source=f"org/{name}") for name in ("small", "large")}
    )


def test_list_models_parses_each_router_entry(router: FakeRouter, serve_router: Callable[[FakeRouter], str]) -> None:
    """
    Arrange: a router with its first model loaded and its last model failed.
    Act: list the models.
    Assert: each listed model is the parsed router entry, in router order, and the failed model has its last stop.
    """
    first, *_, last = router.definitions
    router.loaded.add(first)
    router.failed.add(last)

    models = RouterClient(base_url=serve_router(router)).list_models()

    assert models == [RouterModel.model_validate(router.entry(definition_id)) for definition_id in router.definitions]
    match models[-1].status:
        case FailedStatus(last_stop=last_stop):
            assert last_stop.reason == "exited"
        case status:
            pytest.fail(f"the status is not failed: {status}")


@pytest.mark.parametrize(
    "definition",
    [
        pytest.param(ModelDefinition(name="medium", source="org/medium"), id="router-command"),
        pytest.param(
            ModelDefinition(name="medium", source="org/medium", command=["other", "run"], arguments=["--seed", "1"]),
            id="own-command",
        ),
    ],
)
def test_define_and_remove_change_the_router_definitions(
    router: FakeRouter, serve_router: Callable[[FakeRouter], str], definition: ModelDefinition
) -> None:
    """
    Arrange: a router with definitions.
    Act: define a model, then remove it.
    Assert: the router held the definition under the returned identifier, and the removal restored the definitions.
    """
    before = dict(router.definitions)
    client = RouterClient(base_url=serve_router(router))

    definition_id = client.define_model(definition)
    defined = router.definitions.get(definition_id)
    client.remove_model(definition_id)

    assert defined == definition
    assert router.definitions == before


def test_load_and_unload_change_the_router_state(router: FakeRouter, serve_router: Callable[[FakeRouter], str]) -> None:
    """
    Arrange: a router with no loaded model.
    Act: load each model without a wait, then unload each model with a wait.
    Assert: each load left the model loaded, and only the unloads asked to wait.
    """
    client = RouterClient(base_url=serve_router(router))

    for definition_id in router.definitions:
        client.load_model(definition_id)
    loaded = set(router.loaded)
    for definition_id in router.definitions:
        client.unload_model_and_wait(definition_id)

    assert loaded == set(router.definitions)
    assert router.loaded == set()
    assert router.waited == list(router.definitions)


def test_async_client_changes_the_router_state(router: FakeRouter, serve_router: Callable[[FakeRouter], str]) -> None:
    """
    Arrange: a router with no loaded model.
    Act: with the async client, check health, define and remove a model, load each model with a wait, unload each
        model, and list the models.
    Assert: each load asked to wait, and each listed model is the parsed router entry.
    """
    client = AsyncRouterClient(base_url=serve_router(router))

    async def run() -> list[RouterModel]:
        await client.check_health()
        defined = await client.define_model(ModelDefinition(name="medium", source="org/medium"))
        await client.remove_model(defined)
        for definition_id in router.definitions:
            await client.load_model_and_wait(definition_id)
        for definition_id in router.definitions:
            await client.unload_model(definition_id)
        return await client.list_models()

    models = asyncio.run(run())

    assert router.waited == list(router.definitions)
    assert models == [RouterModel.model_validate(router.entry(definition_id)) for definition_id in router.definitions]


@pytest.mark.parametrize(
    ("timeout", "load_seconds"),
    [pytest.param(0.01, 0.03, id="load-longer-than-timeout")],
)
def test_client_timeout_applies_to_each_request_without_a_wait(
    router: FakeRouter, serve_router: Callable[[FakeRouter], str], timeout: float, load_seconds: float
) -> None:
    """
    Arrange: a router whose load takes longer than the client timeout.
    Act: load the model without a wait, and load it with a wait.
    Assert: the load without a wait times out, and the load with a wait completes.
    """
    definition_id = next(iter(router.definitions))
    router.load_seconds = load_seconds
    client = RouterClient(base_url=serve_router(router), timeout=timeout)

    with pytest.raises(httpx.ReadTimeout):
        client.load_model(definition_id)
    client.load_model_and_wait(definition_id)

    assert router.waited == [definition_id]


@pytest.mark.parametrize("status", [pytest.param(404, id="unknown-definition")])
def test_router_error_has_the_router_message_and_status(
    router: FakeRouter, serve_router: Callable[[FakeRouter], str], status: int
) -> None:
    """
    Arrange: a router that refuses a definition with the status.
    Act: load the definition.
    Assert: the error has the status and the message of the router error body.
    """
    definition_id = uuid4()
    router.refusals[definition_id] = status
    client = RouterClient(base_url=serve_router(router))

    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.load_model(definition_id)

    assert caught.value.response.status_code == status
    assert str(caught.value) == RouterErrorBody.model_validate_json(caught.value.response.content).error.message


@pytest.mark.parametrize("status", [pytest.param(502, id="bad-gateway")])
def test_response_without_a_router_error_body_raises_the_httpx_error(
    router: FakeRouter, serve_router: Callable[[FakeRouter], str], status: int
) -> None:
    """
    Arrange: a router that answers an unknown route with the status and a text body.
    Act: check health under a base URL that the router does not know.
    Assert: the error is the httpx status error for the status.
    """
    router.unknown_route_status = status
    client = RouterClient(base_url=f"{serve_router(router)}unknown/")

    with pytest.raises(httpx.HTTPStatusError) as caught:
        client.check_health()

    with pytest.raises(httpx.HTTPStatusError) as expected:
        caught.value.response.raise_for_status()
    assert caught.value.response.status_code == status
    assert str(caught.value) == str(expected.value)
