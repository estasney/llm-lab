from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class NotGiven:
    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "NOT_GIVEN"


NOT_GIVEN = NotGiven()


class UnloadStop(BaseModel):
    reason: Literal["unload_requested", "evicted", "replaced"]
    message: str
    time: datetime


class FailureStop(BaseModel):
    reason: Literal["did_not_start", "exited", "load_timeout", "stalled"]
    message: str
    time: datetime


type LastStop = Annotated[UnloadStop | FailureStop, Field(discriminator="reason")]


class StoppedStatus(BaseModel):
    value: Literal["unloaded"]
    args: list[str]
    last_stop: UnloadStop | None = None


class FailedStatus(BaseModel):
    value: Literal["failed"]
    args: list[str]
    last_stop: FailureStop


class RunningStatus(BaseModel):
    value: Literal["loading", "loaded", "unloading"]
    args: list[str]
    socket: Path
    last_stop: LastStop | None = None


class RouterModel(BaseModel):
    id: str
    definition_id: UUID
    status: Annotated[StoppedStatus | FailedStatus | RunningStatus, Field(discriminator="value")]


class ModelList(BaseModel):
    data: list[RouterModel]


class ModelDefinition(BaseModel):
    name: str
    source: str
    command: list[str] | None = None
    arguments: list[str] = []


class DefinedModel(BaseModel):
    definition_id: UUID


class RouterErrorDetail(BaseModel):
    message: str
    type: str
    code: int


class RouterErrorBody(BaseModel):
    error: RouterErrorDetail
