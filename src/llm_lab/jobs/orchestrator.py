import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, assert_never

from pydantic import SecretStr

from llm_lab.errors import CommandError
from llm_lab.jobs.access import InstanceAccess, SshEndpoint
from llm_lab.jobs.protocol import (
    Absent,
    Active,
    Completed,
    EnvironmentSecretSource,
    Halted,
    JobSpec,
    KeyringSecretSource,
    OfferQuery,
    SecretSource,
)
from llm_lab.settings import Settings


class InstanceProvider(Protocol):
    def rent_offer(
        self, offer_id: int, spec: JobSpec, secrets: Mapping[str, SecretStr], access: InstanceAccess
    ) -> int: ...

    def observe(self, instance_id: int) -> Active | Completed | Halted: ...

    def find_ssh_endpoint(self, instance_id: int) -> SshEndpoint | None: ...

    def find_cheapest_offer(self, query: OfferQuery) -> int | None: ...

    def read_log(self, instance_id: int) -> str | None: ...

    def find_instances(self, job_name: str) -> Sequence[int]: ...

    def destroy(self, instance_id: int) -> None: ...


class SecretReader(Protocol):
    def read(self, source: SecretSource) -> SecretStr | None: ...


def describe_missing_secret(name: str, source: SecretSource) -> str:
    match source:
        case KeyringSecretSource(keyring=item):
            return (
                f"The secret {name} has no value. llm-lab found no keyring entry with the service {item.service!r} and "
                f"the username {item.username!r}. Run `{shlex.join(['keyring', 'set', item.service, item.username])}`."
            )
        case EnvironmentSecretSource(env=variable):
            return f"The secret {name} has no value. The local environment variable {variable} is not set or is empty."
        case _:
            assert_never(source)


def find_new_log_lines(shown: Sequence[str], tail: Sequence[str]) -> list[str]:
    # Vast.ai returns the last lines of the log. The new lines follow the longest end of the shown lines that starts
    # the tail.
    overlap = next(
        (size for size in range(min(len(shown), len(tail)), 0, -1) if list(shown[-size:]) == list(tail[:size])), 0
    )
    return list(tail[overlap:])


class AccessKeyStore(Protocol):
    def create(self, job_name: str) -> InstanceAccess: ...

    def remove(self, job_name: str) -> None: ...


class JobOrchestrator:
    def __init__(
        self,
        settings: Settings,
        provider: InstanceProvider,
        secret_reader: SecretReader,
        access_keys: AccessKeyStore,
        sleep: Callable[[float], None],
    ) -> None:
        self.settings = settings
        self.sleep = sleep
        self.provider = provider
        self.secret_reader = secret_reader
        self.access_keys = access_keys

    def submit(self, spec: JobSpec, offer_id: int) -> int:
        secrets = self.read_secrets(spec)
        match self.provider.find_instances(spec.name):
            case []:
                pass
            case instance_ids:
                raise CommandError(
                    f"Job {spec.name} exists on Vast.ai. Instance IDs: {', '.join(map(str, instance_ids))}. "
                    f"Run `llm-lab jobs destroy {spec.name}` before you submit it again."
                )
        access = self.access_keys.create(spec.name)
        # A rent request can create the instance and still fail, so a failed submit destroys each instance of the job.
        rented = False
        try:
            instance_id = self.provider.rent_offer(offer_id, spec, secrets, access)
            rented = True
        finally:
            if not rented:
                self.destroy(spec.name)
        return instance_id

    def read_secrets(self, spec: JobSpec) -> dict[str, SecretStr]:
        secrets: dict[str, SecretStr] = {}
        missing: list[str] = []
        for name, source in spec.secret_environment.items():
            match self.secret_reader.read(source):
                case SecretStr() as secret:
                    secrets[name] = secret
                case None:
                    missing.append(describe_missing_secret(name, source))
                case _ as secret:
                    assert_never(secret)
        if missing:
            raise CommandError("\n".join(missing))
        return secrets

    def find_offer(self, query: OfferQuery) -> int:
        match self.provider.find_cheapest_offer(query):
            case None:
                raise CommandError(
                    f"No Vast.ai offer has {query.num_gpus} x {' or '.join(query.gpu_names)}, {query.disk_gb:g} GB of disk, "
                    f"reliability {query.min_reliability:g} or more and CUDA {query.min_cuda:g} or newer."
                )
            case int() as offer_id:
                return offer_id
            case _ as offer_id:
                assert_never(offer_id)

    def follow(self, name: str, show: Callable[[str], None]) -> Completed | Halted:
        """Show the new log lines of the job until its command reports an exit code or its instance stops."""
        shown: list[str] = []
        while True:
            observation = self.observe(name)
            match observation:
                case Absent():
                    raise CommandError(f"Job {name} has no instance.")
                case Active(instance_id=instance_id) | Completed(instance_id=instance_id):
                    match self.provider.read_log(instance_id):
                        case None:
                            pass
                        case str() as log_text:
                            tail = log_text.splitlines()
                            for line in find_new_log_lines(shown, tail):
                                show(line)
                            shown = tail
                        case _ as log_text:
                            assert_never(log_text)
                case Halted():
                    pass
                case _:
                    assert_never(observation)
            match observation:
                case Completed() | Halted():
                    return observation
                case Active():
                    self.sleep(self.settings.job_poll_seconds)
                case _:
                    assert_never(observation)

    def observe(self, name: str) -> Absent | Active | Completed | Halted:
        match self.find_instance(name):
            case None:
                return Absent()
            case int() as instance_id:
                return self.provider.observe(instance_id)
            case _ as instance_id:
                assert_never(instance_id)

    def destroy(self, name: str) -> Sequence[int]:
        instance_ids = self.provider.find_instances(name)
        for instance_id in instance_ids:
            self.provider.destroy(instance_id)
        self.access_keys.remove(name)
        return instance_ids

    def find_ssh_endpoint(self, name: str) -> SshEndpoint:
        match self.find_instance(name):
            case None:
                raise CommandError(f"Job {name} has no instance to connect to.")
            case int() as instance_id:
                pass
            case _ as instance_id:
                assert_never(instance_id)
        match self.provider.find_ssh_endpoint(instance_id):
            case SshEndpoint() as endpoint:
                return endpoint
            case None:
                raise CommandError(
                    f"Instance {instance_id} does not map the SSH port {self.settings.vast_ssh_port} to a public port."
                )
            case _ as endpoint:
                assert_never(endpoint)

    def find_instance(self, name: str) -> int | None:
        match self.provider.find_instances(name):
            case []:
                return None
            case [instance_id]:
                return instance_id
            case instance_ids:
                raise CommandError(
                    f"Job {name} has more than one instance. Instance IDs: {', '.join(map(str, instance_ids))}. "
                    f"Run `llm-lab jobs destroy {name}` to destroy them."
                )
