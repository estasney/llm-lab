from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

from llm_lab.keyring_settings import SecretName

type JobName = Annotated[str, Field(pattern=r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")]
type EnvironmentName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


class JobSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: JobName
    image: Annotated[str, Field(min_length=1)]
    command: Annotated[tuple[str, ...], Field(min_length=1)]
    environment: Mapping[EnvironmentName, str] = Field(default_factory=dict)
    secret_environment: tuple[SecretName, ...] = ()
    disk_gb: PositiveFloat
    after_command: Annotated[tuple[str, ...], Field(min_length=1)] | None = Field(
        default=None,
        description="Command that the instance runs one time after the command ends. LLM_LAB_JOB_EXIT_CODE holds "
        "the exit code of the command.",
    )

    @model_validator(mode="after")
    def reject_names_in_both_environments(self) -> Self:
        repeated = sorted(set(self.environment) & set(self.secret_environment))
        if repeated:
            raise ValueError(f"names {repeated!r} are in environment and in secret_environment")
        return self


# The observations of a job: no instance has the label of the job, the command runs, the instance log reports the
# exit code of the command, or the instance stopped or disappeared before its log reported an exit code.
@dataclass(frozen=True)
class Absent:
    pass


@dataclass(frozen=True)
class Active:
    instance_id: int


@dataclass(frozen=True)
class Completed:
    instance_id: int
    exit_code: int


@dataclass(frozen=True)
class Halted:
    instance_id: int
    instance_state: str
