import shutil
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from pydantic import SecretStr

from llm_lab.errors import CommandError
from llm_lab.settings import Settings


@dataclass(frozen=True)
class KeyPair:
    private_key: SecretStr
    public_key: str


@dataclass(frozen=True)
class InstanceAccess:
    authorized_key: str
    host_private_key: SecretStr


@dataclass(frozen=True)
class SshEndpoint:
    host: str
    port: int


def generate_key_pair() -> KeyPair:
    key = Ed25519PrivateKey.generate()
    return KeyPair(
        private_key=SecretStr(key.private_bytes(Encoding.PEM, PrivateFormat.OpenSSH, NoEncryption()).decode()),
        public_key=key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode(),
    )


class JobAccessStore:
    def __init__(self, settings: Settings) -> None:
        self.directory = settings.job_access_dir

    def create(self, job_name: str) -> InstanceAccess:
        client = generate_key_pair()
        host = generate_key_pair()
        self.remove(job_name)
        directory = self.directory / job_name
        directory.mkdir(mode=0o700, parents=True)
        identity = directory / "id_ed25519"
        identity.touch(mode=0o600)
        identity.write_text(client.private_key.get_secret_value())
        (directory / "known_hosts").write_text(f"llm-lab-{job_name} {host.public_key}\n")
        return InstanceAccess(authorized_key=client.public_key, host_private_key=host.private_key)

    def remove(self, job_name: str) -> None:
        if (self.directory / job_name).exists():
            shutil.rmtree(self.directory / job_name)

    def build_ssh_command(self, job_name: str, endpoint: SshEndpoint) -> list[str]:
        directory = self.directory / job_name
        if not directory.exists():
            raise CommandError(f"No SSH key exists for job {job_name}. Only a running job has one.")
        return [
            "ssh",
            "-p",
            str(endpoint.port),
            "-i",
            str(directory / "id_ed25519"),
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            f"UserKnownHostsFile={directory / 'known_hosts'}",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            f"HostKeyAlias=llm-lab-{job_name}",
            "-l",
            "root",
            endpoint.host,
        ]
