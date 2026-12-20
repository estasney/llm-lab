from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field


class NotGiven:
    def __bool__(self) -> Literal[False]:
        return False

    def __repr__(self) -> str:
        return "NOT_GIVEN"


NOT_GIVEN = NotGiven()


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
