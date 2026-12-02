import os
from typing import assert_never

from pydantic import SecretStr

from llm_lab.jobs.protocol import EnvironmentSecretSource, KeyringSecretSource, SecretSource
from llm_lab.keyring_settings import read_keyring_password


class LocalSecretReader:
    """Reads the value of a job secret from the keyring or the environment of this process."""

    def read(self, source: SecretSource) -> SecretStr | None:
        match source:
            case KeyringSecretSource(keyring=item):
                value = read_keyring_password(item.service, item.username)
            case EnvironmentSecretSource(env=variable):
                value = os.environ.get(variable)
            case _:
                assert_never(source)
        match value:
            case None | "":
                return None
            case str():
                return SecretStr(value)
            case _:
                assert_never(value)
