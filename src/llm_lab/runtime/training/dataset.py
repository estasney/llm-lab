from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_lab.runtime.training.hub import BucketName, BucketPath, HubRepositoryName


class DatasetSourceKind(StrEnum):
    hub = "hub"
    bucket = "bucket"
    local = "local"


class DatasetFileFormat(StrEnum):
    jsonl = "jsonl"
    parquet = "parquet"


class HubDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[DatasetSourceKind.hub]
    name: HubRepositoryName
    config_name: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, description="Configuration of the dataset. Without it, the dataset must have one configuration."
    )
    revision: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, description="Branch, tag or commit of the dataset repository. Without it, the default branch."
    )
    split: Annotated[str, Field(min_length=1)] = Field(default="train", description="Split that holds the records.")


class BucketDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[DatasetSourceKind.bucket]
    bucket: BucketName
    path: BucketPath
    format: DatasetFileFormat


class LocalDataset(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[DatasetSourceKind.local]
    path: Path = Field(
        description="File on the instance. A relative path starts at the directory of the experiment file."
    )
    format: DatasetFileFormat


type DatasetSource = Annotated[HubDataset | BucketDataset | LocalDataset, Field(discriminator="kind")]
