from types import TracebackType
from typing import Literal, Self, assert_never

import httpx
from pydantic import ValidationError

from llm_lab.router.models import ModelList, RouterErrorBody, RouterModel


class NotGiven:
    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "NOT_GIVEN"


NOT_GIVEN = NotGiven()


class RouterRequests:
    def __init__(self, base_url: str, timeout: float | httpx.Timeout | NotGiven | None) -> None:
        self.base_url = base_url.rstrip("/")
        match timeout:
            case NotGiven():
                self.extensions: dict[str, dict[str, float | None]] = {}
            case float() | int() | httpx.Timeout() | None:
                self.extensions = {"timeout": httpx.Timeout(timeout).as_dict()}
            case _:
                assert_never(timeout)

    def check_health(self) -> httpx.Request:
        return httpx.Request("GET", f"{self.base_url}/health", extensions=self.extensions)

    def list_models(self) -> httpx.Request:
        return httpx.Request("GET", f"{self.base_url}/models", extensions=self.extensions)

    def change_model(self, change: Literal["load", "unload"], model: str, *, wait: bool) -> httpx.Request:
        # The router limits a wait with its own load and stop timeouts.
        extensions = {"timeout": httpx.Timeout(None).as_dict()} if wait else self.extensions
        return httpx.Request(
            "POST",
            f"{self.base_url}/models/{change}",
            params={"wait": wait},
            json={"model": model},
            extensions=extensions,
        )


def raise_for_failure(response: httpx.Response) -> None:
    if response.is_success:
        return
    try:
        body = RouterErrorBody.model_validate_json(response.content)
    except ValidationError:
        response.raise_for_status()
        raise
    raise httpx.HTTPStatusError(body.error.message, request=response.request, response=response)


def read_models(response: httpx.Response) -> list[RouterModel]:
    raise_for_failure(response)
    return ModelList.model_validate_json(response.content).data


class RouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.requests = RouterRequests(base_url, timeout)
        self.http = httpx.Client() if http_client is None else http_client

    def close(self) -> None:
        self.http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def check_health(self) -> None:
        raise_for_failure(self.http.send(self.requests.check_health()))

    def list_models(self) -> list[RouterModel]:
        return read_models(self.http.send(self.requests.list_models()))

    def load_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(self.http.send(self.requests.change_model("load", model, wait=wait)))

    def unload_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(self.http.send(self.requests.change_model("unload", model, wait=wait)))


class AsyncRouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.requests = RouterRequests(base_url, timeout)
        self.http = httpx.AsyncClient() if http_client is None else http_client

    async def close(self) -> None:
        await self.http.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self.close()

    async def check_health(self) -> None:
        raise_for_failure(await self.http.send(self.requests.check_health()))

    async def list_models(self) -> list[RouterModel]:
        return read_models(await self.http.send(self.requests.list_models()))

    async def load_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(await self.http.send(self.requests.change_model("load", model, wait=wait)))

    async def unload_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(await self.http.send(self.requests.change_model("unload", model, wait=wait)))
