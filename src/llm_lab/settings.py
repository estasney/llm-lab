import os
from functools import cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from llm_lab.dependencies import Depends
from llm_lab.keyring_settings import KeyringEntry, SecretSettingsSource, read_keyring_password


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_LAB_")

    vast_api_key: Annotated[SecretStr | None, KeyringEntry(service="llm-lab", username="VAST_API_KEY")] = Field(
        default=None,
        description="Vast.ai account API key that each request to the Vast.ai API sends. "
        "Set it with `llm-lab secrets set VAST_API_KEY`.",
    )
    vast_api_url: str = Field(
        default="https://console.vast.ai/api",
        description="Base address of the Vast.ai API, without the version path.",
        examples=["https://console.vast.ai/api"],
    )
    vast_request_timeout_seconds: PositiveFloat = Field(
        default=60, description="Time limit in seconds for one HTTP request to Vast.ai.", examples=[60, 15.5]
    )
    vast_request_attempts: PositiveInt = Field(
        default=5,
        description="Maximum number of sends of one request when Vast.ai returns a rate limit or a server error.",
        examples=[5],
    )
    vast_retry_delay_seconds: PositiveFloat = Field(
        default=2,
        description="Delay in seconds before the second send of a request. "
        "Each later send multiplies the delay by the number of sends made.",
        examples=[2, 0.5],
    )
    vast_log_tail_lines: PositiveInt = Field(
        default=200,
        description="Number of last log lines that are read from an instance to find the exit code of the job.",
        examples=[200],
    )
    vast_ssh_port: PositiveInt = Field(
        default=2222,
        description="Port of the SSH server in the container of a job. Vast.ai maps it to a public port.",
        examples=[2222],
    )
    job_poll_seconds: PositiveFloat = Field(
        default=15,
        description="Seconds between log reads in `jobs run`.",
        examples=[15],
    )
    job_access_dir: Path = Field(
        default_factory=lambda: Path.home() / ".local" / "state" / "llm-lab" / "access",
        description="Directory that holds the throwaway SSH key and the pinned host key of each job. "
        "`llm-lab jobs submit` creates them, and `llm-lab jobs destroy` removes them. The default is "
        "`~/.local/state/llm-lab/access`. A relative path is relative to the working directory of each command.",
        examples=["~/.local/state/llm-lab/access"],
    )

    router_url: str = Field(
        default="http://127.0.0.1:8000",
        description="Address of `llm-lab-router`.",
        examples=["http://127.0.0.1:8000"],
    )

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            SecretSettingsSource(settings_cls, lambda entry: os.environ.get(entry.username)),
            SecretSettingsSource(settings_cls, lambda entry: read_keyring_password(entry.service, entry.username)),
        )


@cache
def get_settings() -> Settings:
    return Settings()


type SettingsDep = Annotated[Settings, Depends(get_settings)]
