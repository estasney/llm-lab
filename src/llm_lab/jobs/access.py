import shutil
from dataclasses import dataclass
from pathlib import Path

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

    def find_key_directory(self, job_name: str) -> Path:
        directory = (self.directory / job_name).resolve()
        if not (directory / "id_ed25519").is_file() or not (directory / "known_hosts").is_file():
            raise CommandError(
                f"No SSH key exists for job {job_name} in {directory}. `llm-lab jobs submit` creates the key."
            )
        return directory


def build_ssh_config(job_name: str, endpoint: SshEndpoint, key_directory: Path) -> str:
    # ssh_config splits arguments at spaces unless they are in double quotes, and it expands % tokens in the two file
    # options, so each path is quoted and each % is doubled. The format has no escape for a double quote.
    if '"' in str(key_directory):
        raise CommandError(
            f"The SSH config format cannot hold the path {key_directory}, because it has a double quote."
        )
    identity_file, known_hosts_file = (
        str(key_directory / name).replace("%", "%%") for name in ("id_ed25519", "known_hosts")
    )
    return "\n".join(
        [
            f"Host {job_name}",
            f"  HostName {endpoint.host}",
            f"  Port {endpoint.port}",
            "  User root",
            f'  IdentityFile "{identity_file}"',
            "  IdentitiesOnly yes",
            f'  UserKnownHostsFile "{known_hosts_file}"',
            "  StrictHostKeyChecking yes",
            f"  HostKeyAlias llm-lab-{job_name}",
        ]
    )
