from collections.abc import Mapping
from http import HTTPMethod
from urllib.parse import urljoin
from uuid import UUID

import httpx
from pydantic import ValidationError

from llm_lab.router.models import (
    NOT_GIVEN,
    DefinedModel,
    ModelDefinition,
    ModelList,
    NotGiven,
    RouterErrorBody,
    RouterModel,
)


class RouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

    def _request(
        self,
        method: HTTPMethod,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        request_timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> httpx.Response:
        url = urljoin(self.base_url, path)
        match self.timeout:
            case NotGiven():
                http = httpx.Client()
            case _:
                http = httpx.Client(timeout=self.timeout)
        with http:
            match request_timeout:
                case NotGiven():
                    response = http.request(method, url, params=params, json=json)
                case _:
                    response = http.request(method, url, params=params, json=json, timeout=request_timeout)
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

    def define_model(self, definition: ModelDefinition) -> UUID:
        response = self._request(HTTPMethod.POST, "models", json=definition.model_dump(exclude_none=True))
        return DefinedModel.model_validate_json(response.content).definition_id

    def remove_model(self, definition_id: UUID) -> None:
        self._request(HTTPMethod.DELETE, f"models/{definition_id}")

    def load_model(self, definition_id: UUID) -> None:
        self._request(HTTPMethod.POST, "models/load", json={"definition_id": str(definition_id)})

    def load_model_and_wait(self, definition_id: UUID) -> None:
        # The router limits a wait with its own load and stop timeouts.
        self._request(
            HTTPMethod.POST,
            "models/load",
            params={"wait": "true"},
            json={"definition_id": str(definition_id)},
            request_timeout=None,
        )

    def unload_model(self, definition_id: UUID) -> None:
        self._request(HTTPMethod.POST, "models/unload", json={"definition_id": str(definition_id)})

    def unload_model_and_wait(self, definition_id: UUID) -> None:
        self._request(
            HTTPMethod.POST,
            "models/unload",
            params={"wait": "true"},
            json={"definition_id": str(definition_id)},
            request_timeout=None,
        )


class AsyncRouterClient:
    def __init__(
        self,
        *,
        base_url: str,
        timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> None:
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

    async def _request(
        self,
        method: HTTPMethod,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        json: object = None,
        request_timeout: float | httpx.Timeout | NotGiven | None = NOT_GIVEN,
    ) -> httpx.Response:
        url = urljoin(self.base_url, path)
        match self.timeout:
            case NotGiven():
                http = httpx.AsyncClient()
            case _:
                http = httpx.AsyncClient(timeout=self.timeout)
        async with http:
            match request_timeout:
                case NotGiven():
                    response = await http.request(method, url, params=params, json=json)
                case _:
                    response = await http.request(method, url, params=params, json=json, timeout=request_timeout)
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

    async def define_model(self, definition: ModelDefinition) -> UUID:
        response = await self._request(HTTPMethod.POST, "models", json=definition.model_dump(exclude_none=True))
        return DefinedModel.model_validate_json(response.content).definition_id

    async def remove_model(self, definition_id: UUID) -> None:
        await self._request(HTTPMethod.DELETE, f"models/{definition_id}")

    async def load_model(self, definition_id: UUID) -> None:
        await self._request(HTTPMethod.POST, "models/load", json={"definition_id": str(definition_id)})

    async def load_model_and_wait(self, definition_id: UUID) -> None:
        # The router limits a wait with its own load and stop timeouts.
        await self._request(
            HTTPMethod.POST,
            "models/load",
            params={"wait": "true"},
            json={"definition_id": str(definition_id)},
            request_timeout=None,
        )

    async def unload_model(self, definition_id: UUID) -> None:
        await self._request(HTTPMethod.POST, "models/unload", json={"definition_id": str(definition_id)})

    async def unload_model_and_wait(self, definition_id: UUID) -> None:
        await self._request(
            HTTPMethod.POST,
            "models/unload",
            params={"wait": "true"},
            json={"definition_id": str(definition_id)},
            request_timeout=None,
        )
