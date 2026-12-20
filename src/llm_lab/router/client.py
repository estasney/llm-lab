from collections.abc import Mapping
from http import HTTPMethod
from types import TracebackType
from typing import Self
from urllib.parse import urljoin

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
        self.base_url = base_url.rstrip("/") + "/"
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
        method: HTTPMethod,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        request_timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> httpx.Response:
        match request_timeout:
            case NotGiven():
                response = self.http.request(
                    method, urljoin(self.base_url, path), params=params, json=json, timeout=self.timeout
                )
            case _:
                response = self.http.request(
                    method, urljoin(self.base_url, path), params=params, json=json, timeout=request_timeout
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
        self._request(HTTPMethod.GET, "health")

    def list_models(self) -> list[RouterModel]:
        response = self._request(HTTPMethod.GET, "models")
        model_list = ModelList.model_validate_json(response.content)
        return model_list.data

    def load_model(self, model: str) -> None:
        self._request(HTTPMethod.POST, "models/load", json={"model": model})

    def load_model_and_wait(self, model: str) -> None:
        # The router limits a wait with its own load and stop timeouts.
        self._request(
            HTTPMethod.POST, "models/load", params={"wait": "true"}, json={"model": model}, request_timeout=None
        )

    def unload_model(self, model: str) -> None:
        self._request(HTTPMethod.POST, "models/unload", json={"model": model})

    def unload_model_and_wait(self, model: str) -> None:
        self._request(
            HTTPMethod.POST, "models/unload", params={"wait": "true"}, json={"model": model}, request_timeout=None
        )


class AsyncRouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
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
        method: HTTPMethod,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        request_timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> httpx.Response:
        match request_timeout:
            case NotGiven():
                response = await self.http.request(
                    method, urljoin(self.base_url, path), params=params, json=json, timeout=self.timeout
                )
            case _:
                response = await self.http.request(
                    method, urljoin(self.base_url, path), params=params, json=json, timeout=request_timeout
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
        await self._request(HTTPMethod.GET, "health")

    async def list_models(self) -> list[RouterModel]:
        response = await self._request(HTTPMethod.GET, "models")
        model_list = ModelList.model_validate_json(response.content)
        return model_list.data

    async def load_model(self, model: str) -> None:
        await self._request(HTTPMethod.POST, "models/load", json={"model": model})

    async def load_model_and_wait(self, model: str) -> None:
        # The router limits a wait with its own load and stop timeouts.
        await self._request(
            HTTPMethod.POST, "models/load", params={"wait": "true"}, json={"model": model}, request_timeout=None
        )

    async def unload_model(self, model: str) -> None:
        await self._request(HTTPMethod.POST, "models/unload", json={"model": model})

    async def unload_model_and_wait(self, model: str) -> None:
        await self._request(
            HTTPMethod.POST, "models/unload", params={"wait": "true"}, json={"model": model}, request_timeout=None
        )
