from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Discriminator, Field, PositiveFloat, PositiveInt, Tag, model_validator

type JobName = Annotated[str, Field(pattern=r"^[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?$")]
type EnvironmentName = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")]


class KeyringItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    service: Annotated[str, Field(min_length=1)]
    username: Annotated[str, Field(min_length=1)]


class KeyringSecretSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    keyring: KeyringItem = Field(description="Keyring entry that holds the value.")


class EnvironmentSecretSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    env: EnvironmentName = Field(
        description="Environment variable that holds the value in the shell that runs `llm-lab jobs submit`."
    )


def find_secret_source_kind(value: object) -> str | None:
    # Pydantic reports the custom error of the discriminator when this returns None.
    match value:
        case KeyringSecretSource():
            return "keyring"
        case EnvironmentSecretSource():
            return "env"
        case Mapping():
            match [kind for kind in ("keyring", "env") if kind in value]:
                case [kind]:
                    return kind
                case _:
                    return None
        case _:
            return None


type SecretSource = Annotated[
    Annotated[KeyringSecretSource, Tag("keyring")] | Annotated[EnvironmentSecretSource, Tag("env")],
    Discriminator(
        find_secret_source_kind,
        custom_error_type="secret_source",
        custom_error_message="Expected an object with exactly one of the keys keyring or env",
    ),
]


class JobSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: JobName
    image: Annotated[str, Field(min_length=1)]
    command: Annotated[tuple[str, ...], Field(min_length=1)] | None = Field(
        default=None,
        description="Command that the instance runs one time. Without a command, the instance starts sshd and waits.",
    )
    environment: Mapping[EnvironmentName, str] = Field(default_factory=dict)
    secret_environment: Mapping[EnvironmentName, SecretSource] = Field(
        default_factory=dict,
        description="Environment variables of the instance whose values `llm-lab jobs submit` reads from a local "
        "keyring entry or a local environment variable.",
    )
    disk_gb: PositiveFloat
    after_command: Annotated[tuple[str, ...], Field(min_length=1)] | None = Field(
        default=None,
        description="Command that the instance runs one time after the command ends. LLM_LAB_JOB_EXIT_CODE holds "
        "the exit code of the command.",
    )
    stop_seconds_after_finished: PositiveInt | None = Field(
        default=None,
        description="Time in seconds that the instance stays after the command and the after_command end. Then the "
        "instance stops itself. Without it, the instance stays up until it is destroyed.",
    )

    @model_validator(mode="after")
    def reject_names_in_both_environments(self) -> Self:
        repeated = sorted(set(self.environment) & set(self.secret_environment))
        if repeated:
            raise ValueError(f"names {repeated!r} are in environment and in secret_environment")
        return self

    @model_validator(mode="after")
    def reject_after_command_without_command(self) -> Self:
        if self.after_command is not None and self.command is None:
            raise ValueError("after_command needs a command, because it runs after the command ends")
        return self

    @model_validator(mode="after")
    def reject_ttl_without_command(self) -> Self:
        if self.stop_seconds_after_finished is not None and self.command is None:
            raise ValueError(
                "stop_seconds_after_finished needs a command, because its time starts after the command ends"
            )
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


class OfferSort(StrEnum):
    """Offer sort. Price low first; others high first."""

    price = "price"
    perf_per_dollar = "perf_per_dollar"
    reliability = "reliability"
    download = "download"


@dataclass(frozen=True)
class OfferQuery:
    """Offer filters and sort for `jobs run`."""

    gpu_names: tuple[str, ...]
    num_gpus: int
    disk_gb: float
    min_reliability: float
    min_cuda: float
    limit: int
    sort: OfferSort


@dataclass(frozen=True)
class Offer:
    """Offer row for `jobs run`."""

    offer_id: int
    gpu_name: str
    num_gpus: int
    gpu_ram_gb: float
    dph_total: float
    perf_per_dollar: float
    reliability: float
    geolocation: str | None
    inet_down_mbps: float
