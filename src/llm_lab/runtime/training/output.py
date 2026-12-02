from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from llm_lab.runtime.training.hub import BucketName, BucketPath, HubRepositoryName


class UploadKind(StrEnum):
    hub = "hub"
    bucket = "bucket"


class HubUpload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[UploadKind.hub]
    repository: HubRepositoryName
    private: bool = Field(default=True, description="Create the repository as private if it does not exist.")


class BucketUpload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[UploadKind.bucket]
    bucket: BucketName
    path: BucketPath


class TrainingOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    directory: Annotated[str, Field(pattern=r"^/")] = Field(
        description="Directory on the instance for the adapter, the checkpoints and the metrics. Use the "
        "artifacts_directory of the job manifest, or a directory in it, to let `llm-lab jobs destroy` download the "
        "result."
    )
    upload: Annotated[HubUpload | BucketUpload, Field(discriminator="kind")] | None = Field(
        default=None,
        description="Place on the Hugging Face Hub that receives the directory after the training. Without it, the "
        "result stays on the instance.",
    )
