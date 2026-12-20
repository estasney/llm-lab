from collections.abc import Mapping
from types import TracebackType
from typing import Literal, Self

import httpx
from pydantic import ValidationError

from llm_lab.router.models import NOT_GIVEN, ModelList, NotGiven, RouterErrorBody, RouterModel


class RouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        match timeout:
            case NotGiven():
                self.timeout = httpx.USE_CLIENT_DEFAULT
            case _:
                self.timeout = timeout
        self.http = httpx.Client() if http_client is None else http_client

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.http.close()

    def _request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        wait: bool = False,
    ) -> httpx.Response:
        # The router limits a wait with its own load and stop timeouts.
        response = self.http.request(
            method, f"{self.base_url}{path}", params=params, json=json, timeout=None if wait else self.timeout
        )
        if response.is_success:
            return response
        try:
            body = RouterErrorBody.model_validate_json(response.content)
        except ValidationError:
            response.raise_for_status()
            raise
        raise httpx.HTTPStatusError(body.error.message, request=response.request, response=response)

    def check_health(self) -> None:
        self._request("GET", "/health")

    def list_models(self) -> list[RouterModel]:
        return ModelList.model_validate_json(self._request("GET", "/models").content).data

    def load_model(self, model: str) -> None:
        self._request("POST", "/models/load", json={"model": model})

    def load_model_and_wait(self, model: str) -> None:
        self._request("POST", "/models/load", params={"wait": "true"}, json={"model": model}, wait=True)

    def unload_model(self, model: str) -> None:
        self._request("POST", "/models/unload", json={"model": model})

    def unload_model_and_wait(self, model: str) -> None:
        self._request("POST", "/models/unload", params={"wait": "true"}, json={"model": model}, wait=True)


class AsyncRouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        match timeout:
            case NotGiven():
                self.timeout = httpx.USE_CLIENT_DEFAULT
            case _:
                self.timeout = timeout
        self.http = httpx.AsyncClient() if http_client is None else http_client

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, error_type: type[BaseException] | None, error: BaseException | None, traceback: TracebackType | None
    ) -> None:
        await self.http.aclose()

    async def _request(
        self,
        method: Literal["GET", "POST"],
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        wait: bool = False,
    ) -> httpx.Response:
        # The router limits a wait with its own load and stop timeouts.
        response = await self.http.request(
            method, f"{self.base_url}{path}", params=params, json=json, timeout=None if wait else self.timeout
        )
        if response.is_success:
            return response
        try:
            body = RouterErrorBody.model_validate_json(response.content)
        except ValidationError:
            response.raise_for_status()
            raise
        raise httpx.HTTPStatusError(body.error.message, request=response.request, response=response)

    async def check_health(self) -> None:
        await self._request("GET", "/health")

    async def list_models(self) -> list[RouterModel]:
        return ModelList.model_validate_json((await self._request("GET", "/models")).content).data

    async def load_model(self, model: str) -> None:
        await self._request("POST", "/models/load", json={"model": model})

    async def load_model_and_wait(self, model: str) -> None:
        await self._request("POST", "/models/load", params={"wait": "true"}, json={"model": model}, wait=True)

    async def unload_model(self, model: str) -> None:
        await self._request("POST", "/models/unload", json={"model": model})

    async def unload_model_and_wait(self, model: str) -> None:
        await self._request("POST", "/models/unload", params={"wait": "true"}, json={"model": model}, wait=True)
