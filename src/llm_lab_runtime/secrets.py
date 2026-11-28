from pydantic import SecretStr

from llm_lab_runtime.errors import CommandError
from llm_lab_runtime.keyring_settings import KeyringEntry, SecretName, read_keyring_entry
from llm_lab_runtime.settings import Settings


def find_secret_entry(name: SecretName) -> KeyringEntry:
    entry = read_keyring_entry(Settings.model_fields[name.name], name.name)
    if entry is None:
        raise TypeError(f"the Settings field {name.name!r} has no KeyringEntry annotation")
    return entry


class SettingsSecretSource:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def read(self, name: SecretName) -> SecretStr:
        match getattr(self.settings, name.name):
            case SecretStr() as secret:
                return secret
            case None:
                raise CommandError(f"The secret {name} is not set. Run `llm-lab secrets set {name}`.")
            case value:
                raise TypeError(f"the Settings field {name.name!r} has the type {type(value).__name__}")

    def resolve(self, secret: str) -> str:
        return self.read(SecretName(secret)).get_secret_value()
