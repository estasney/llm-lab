from pathlib import Path
from typing import Annotated, Literal

import httpx
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict


class RouterSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_LAB_ROUTER_")

    url: str = Field(default="http://127.0.0.1:8000", description="Address of `llm-lab-router`.")


class StoppedStatus(BaseModel):
    value: Literal["unloaded"]
    args: list[str]


class RunningStatus(BaseModel):
    value: Literal["loading", "loaded", "unloading"]
    args: list[str]
    socket: Path


class RouterModel(BaseModel):
    id: str
    status: Annotated[StoppedStatus | RunningStatus, Field(discriminator="value")]


class ModelList(BaseModel):
    data: list[RouterModel]


class RouterErrorDetail(BaseModel):
    message: str
    type: str
    code: int


class RouterErrorBody(BaseModel):
    error: RouterErrorDetail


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


def build_change_request(url: str, change: Literal["load", "unload"], model: str, *, wait: bool) -> httpx.Request:
    # The router limits a wait with its own load and stop timeouts.
    extensions = {"timeout": httpx.Timeout(None).as_dict()} if wait else {}
    return httpx.Request(
        "POST", f"{url}/models/{change}", params={"wait": wait}, json={"model": model}, extensions=extensions
    )


class RouterClient:
    def __init__(self, settings: RouterSettings, http: httpx.Client, async_http: httpx.AsyncClient) -> None:
        self.url = settings.url.rstrip("/")
        self.http = http
        self.async_http = async_http

    def check_health(self) -> None:
        raise_for_failure(self.http.get(f"{self.url}/health"))

    async def acheck_health(self) -> None:
        raise_for_failure(await self.async_http.get(f"{self.url}/health"))

    def list_models(self) -> list[RouterModel]:
        return read_models(self.http.get(f"{self.url}/models"))

    async def alist_models(self) -> list[RouterModel]:
        return read_models(await self.async_http.get(f"{self.url}/models"))

    def load_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(self.http.send(build_change_request(self.url, "load", model, wait=wait)))

    async def aload_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(await self.async_http.send(build_change_request(self.url, "load", model, wait=wait)))

    def unload_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(self.http.send(build_change_request(self.url, "unload", model, wait=wait)))

    async def aunload_model(self, model: str, *, wait: bool) -> None:
        raise_for_failure(await self.async_http.send(build_change_request(self.url, "unload", model, wait=wait)))
