from collections.abc import Mapping, Sequence
from typing import Protocol, assert_never

from pydantic import SecretStr

from llm_lab.errors import CommandError
from llm_lab.jobs.access import InstanceAccess, SshEndpoint
from llm_lab.jobs.protocol import Absent, Active, Completed, Halted, JobSpec
from llm_lab.keyring_settings import SecretName
from llm_lab.settings import Settings


class InstanceProvider(Protocol):
    def rent_offer(
        self, offer_id: int, spec: JobSpec, secrets: Mapping[SecretName, SecretStr], access: InstanceAccess
    ) -> int: ...

    def observe(self, instance_id: int) -> Active | Completed | Halted: ...

    def find_ssh_endpoint(self, instance_id: int) -> SshEndpoint | None: ...

    def find_instances(self, job_name: str) -> Sequence[int]: ...

    def destroy(self, instance_id: int) -> None: ...


class SecretSource(Protocol):
    def read(self, name: SecretName) -> SecretStr: ...


class AccessKeyStore(Protocol):
    def create(self, job_name: str) -> InstanceAccess: ...

    def remove(self, job_name: str) -> None: ...


class JobOrchestrator:
    def __init__(
        self,
        settings: Settings,
        provider: InstanceProvider,
        secret_source: SecretSource,
        access_keys: AccessKeyStore,
    ) -> None:
        self.settings = settings
        self.provider = provider
        self.secret_source = secret_source
        self.access_keys = access_keys

    def submit(self, spec: JobSpec, offer_id: int) -> int:
        secrets = {name: self.secret_source.read(name) for name in spec.secret_environment}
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
