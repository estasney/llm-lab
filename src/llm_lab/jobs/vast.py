import base64
import json
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import assert_never

import httpx
from pydantic import BaseModel, Field, SecretStr

from llm_lab.errors import CommandError
from llm_lab.jobs.access import InstanceAccess, SshEndpoint
from llm_lab.jobs.protocol import Active, Completed, Halted, JobSpec, Offer, OfferQuery, OfferSort
from llm_lab.settings import Settings


class CreatedInstance(BaseModel):
    new_contract: int


class InstanceView(BaseModel):
    actual_status: str | None


class InstanceEnvelope(BaseModel):
    instances: InstanceView | None


class PortBinding(BaseModel):
    host_port: int = Field(alias="HostPort")


class InstanceAddress(BaseModel):
    public_ipaddr: str | None = None
    ports: dict[str, list[PortBinding]] | None = None


class AddressEnvelope(BaseModel):
    instances: InstanceAddress


class InstanceIdentity(BaseModel):
    id: int


class InstancePage(BaseModel):
    instances: list[InstanceIdentity] | None
    next_token: str | None = None


class RequestedLog(BaseModel):
    result_url: str


class VastOffer(BaseModel):
    id: int
    gpu_name: str
    num_gpus: int
    gpu_ram: float
    dph_total: float
    dlperf_per_dphtotal: float
    reliability: float
    geolocation: str | None = None
    inet_down: float

    def to_offer(self) -> Offer:
        return Offer(
            offer_id=self.id,
            gpu_name=self.gpu_name,
            num_gpus=self.num_gpus,
            gpu_ram_gb=self.gpu_ram / 1024,
            dph_total=self.dph_total,
            perf_per_dollar=self.dlperf_per_dphtotal,
            reliability=self.reliability,
            geolocation=self.geolocation,
            inet_down_mbps=self.inet_down,
        )


class OfferPage(BaseModel):
    offers: list[VastOffer]


def find_vast_order(sort: OfferSort) -> list[str]:
    match sort:
        case OfferSort.price:
            return ["dph_total", "asc"]
        case OfferSort.perf_per_dollar:
            return ["dlperf_per_dphtotal", "desc"]
        case OfferSort.reliability:
            return ["reliability", "desc"]
        case OfferSort.download:
            return ["inet_down", "desc"]
        case _:
            assert_never(sort)


def build_offer_search(query: OfferQuery) -> dict[str, object]:
    # Same filters as README `vastai search offers`. CLI GPU names use _ for space.
    return {
        "type": "ondemand",
        "limit": query.limit,
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "gpu_name": {"in": [name.replace("_", " ") for name in query.gpu_names]},
        "num_gpus": {"eq": query.num_gpus},
        "reliability": {"gte": query.min_reliability},
        "direct_port_count": {"gte": 1},
        "cuda_max_good": {"gte": query.min_cuda},
        "allocated_storage": query.disk_gb,
        "order": [find_vast_order(query.sort)],
    }


def label_job(job_name: str) -> str:
    return f"llm-lab-job-{job_name}"


def build_job_script(spec: JobSpec) -> list[str]:
    # The marker files keep the state across a restart of the container: the command and the after_command each
    # start at most one time, and the exit code line repeats the stored exit code on each start. The line is written
    # again after the after_command, because the output of the after_command can move the first line out of the log
    # tail that llm-lab reads. A job without a command has no script, and its instance only runs sshd.
    match spec.command:
        case None:
            return []
        case tuple() as command:
            exit_code_line = 'echo "llm-lab-job-exit-code=$exit_code"'
            job = [
                "if [ ! -e /llm-lab-job-exit-code ]; then",
                shlex.join(command),
                'echo "$?" > /llm-lab-job-exit-code',
                "fi",
                "exit_code=$(cat /llm-lab-job-exit-code)",
                exit_code_line,
            ]
        case _:
            assert_never(spec.command)
    match spec.after_command:
        case None:
            after: list[str] = []
        case tuple() as after_command:
            after = [
                "if [ ! -e /llm-lab-after-command-started ]; then",
                "touch /llm-lab-after-command-started",
                f'LLM_LAB_JOB_EXIT_CODE="$exit_code" {shlex.join(after_command)}',
                "fi",
                exit_code_line,
            ]
        case _:
            assert_never(spec.after_command)
    return [*job, *after]


def build_instance_request(
    spec: JobSpec, secrets: Mapping[str, SecretStr], access: InstanceAccess, settings: Settings
) -> dict[str, object]:
    match spec.stop_seconds_after_finished:
        case None:
            self_stop = ["echo 'llm-lab: the instance stays up until llm-lab jobs destroy runs.'"]
        case int() as seconds:
            self_stop = [
                f'echo "llm-lab: the job ended with exit code $exit_code. '
                f'The instance stops itself in {seconds} seconds."',
                f"sleep {seconds}",
                'echo "llm-lab: the instance $CONTAINER_ID sends a stop request to the Vast.ai API."',
                'if curl -fsS -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" '
                "-H 'Content-Type: application/json' -d '{\"state\": \"stopped\"}' "
                f'"{settings.vast_api_url}/v0/instances/$CONTAINER_ID/"; then',
                "echo 'llm-lab: Vast.ai accepted the stop request. The instance stops soon. "
                "Its disk costs money until llm-lab jobs destroy runs.'",
                "else",
                'echo "llm-lab: the stop request failed with curl exit code $?. '
                'The instance stays up until llm-lab jobs destroy runs."',
                "fi",
            ]
        case _:
            assert_never(spec.stop_seconds_after_finished)
    # Vast.ai overwrites /root/.ssh/authorized_keys after the container starts.
    script = "\n".join(
        [
            "if command -v sshd >/dev/null 2>&1; then",
            "mkdir -p -m 700 /run/sshd /root/.ssh",
            "mkdir -p /etc/profile.d",
            "printf '%s\\n' \"$LLM_LAB_SSH_AUTHORIZED_KEY\" > /run/sshd/llm-lab-authorized-keys",
            "(umask 077 && printf '%s' \"$LLM_LAB_SSH_HOST_KEY\" | base64 -d > /run/sshd/llm-lab-host-key)",
            'printf \'export PATH="%s"\\n\' "$PATH" > /etc/profile.d/llm-lab-path.sh',
            f'"$(command -v sshd)" -p {settings.vast_ssh_port} -h /run/sshd/llm-lab-host-key '
            "-o 'AuthorizedKeysFile=/run/sshd/llm-lab-authorized-keys .ssh/authorized_keys' "
            "-o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password",
            "fi",
            *build_job_script(spec),
            *self_stop,
            # The container stays up after the job, so that it does not exit and restart.
            "sleep infinity",
        ]
    )
    return {
        "client_id": "me",
        "image": spec.image,
        "disk": spec.disk_gb,
        "label": label_job(spec.name),
        "runtype": "args",
        "args": ["sh", "-c", script],
        "env": {
            **spec.environment,
            **{name: secret.get_secret_value() for name, secret in secrets.items()},
            "LLM_LAB_SSH_AUTHORIZED_KEY": access.authorized_key,
            "LLM_LAB_SSH_HOST_KEY": base64.b64encode(access.host_private_key.get_secret_value().encode()).decode(),
            f"-p {settings.vast_ssh_port}:{settings.vast_ssh_port}": "1",
        },
    }


def read_exit_code(log_text: str) -> int | None:
    reported = re.findall(r"llm-lab-job-exit-code=(\d+)", log_text)
    return int(reported[-1]) if reported else None


def classify(instance_id: int, actual_status: str | None, exit_code: int | None) -> Active | Completed | Halted:
    if exit_code is not None:
        return Completed(instance_id, exit_code)
    match actual_status:
        case "exited" | "offline" | "unknown":
            return Halted(instance_id, actual_status)
        case _:
            return Active(instance_id)


class VastInstanceProvider:
    def __init__(self, settings: Settings, http: httpx.Client, sleep: Callable[[float], None]) -> None:
        if settings.vast_api_key is None:
            raise CommandError("The Vast.ai API key is not set. Run `llm-lab secrets set VAST_API_KEY`.")
        self.settings = settings
        self.api_key = settings.vast_api_key
        self.http = http
        self.sleep = sleep

    def rent_offer(self, offer_id: int, spec: JobSpec, secrets: Mapping[str, SecretStr], access: InstanceAccess) -> int:
        response = self.call_api(
            "PUT",
            f"/v0/asks/{offer_id}/",
            build_instance_request(spec, secrets, access, self.settings),
        )
        if response.status_code in {404, 410}:
            raise CommandError(f"Offer {offer_id} is not available to rent. Find a new offer and submit again.")
        self.require_success(response)
        return CreatedInstance.model_validate_json(response.content).new_contract

    def observe(self, instance_id: int) -> Active | Completed | Halted:
        response = self.call_api("GET", f"/v0/instances/{instance_id}/", None)
        if response.status_code == 404:
            return Halted(instance_id, "missing")
        self.require_success(response)
        view = InstanceEnvelope.model_validate_json(response.content).instances
        if view is None:
            return Halted(instance_id, "missing")
        match view.actual_status:
            case "running" | "exited" as actual_status:
                requested = self.call_api(
                    "PUT",
                    f"/v0/instances/request_logs/{instance_id}/",
                    {"tail": str(self.settings.vast_log_tail_lines)},
                )
                if actual_status == "exited" and requested.is_client_error:
                    return Halted(instance_id, actual_status)
                self.require_success(requested)
                return classify(instance_id, actual_status, self.download_reported_exit_code(requested))
            case _:
                return classify(instance_id, view.actual_status, None)

    def find_offers(self, query: OfferQuery) -> list[Offer]:
        response = self.call_api("POST", "/v0/bundles/", build_offer_search(query))
        self.require_success(response)
        return [offer.to_offer() for offer in OfferPage.model_validate_json(response.content).offers]

    def read_log(self, instance_id: int) -> str | None:
        requested = self.call_api(
            "PUT", f"/v0/instances/request_logs/{instance_id}/", {"tail": str(self.settings.vast_log_tail_lines)}
        )
        if requested.is_client_error:
            return None
        self.require_success(requested)
        return self.download_log(requested)

    def find_ssh_endpoint(self, instance_id: int) -> SshEndpoint | None:
        response = self.call_api("GET", f"/v0/instances/{instance_id}/", None)
        self.require_success(response)
        address = AddressEnvelope.model_validate_json(response.content).instances
        if address.public_ipaddr is None or address.ports is None:
            return None
        match address.ports.get(f"{self.settings.vast_ssh_port}/tcp", []):
            case [binding, *_]:
                return SshEndpoint(host=address.public_ipaddr, port=binding.host_port)
            case _:
                return None

    def find_instances(self, job_name: str) -> Sequence[int]:
        params = {
            "select_filters": json.dumps({"label": {"eq": label_job(job_name)}}),
            "order_by": json.dumps([{"col": "id", "dir": "asc"}]),
            "limit": "25",
        }
        found: list[int] = []
        while True:
            response = self.send_with_retries(
                "GET",
                f"{self.settings.vast_api_url}/v1/instances/",
                {500, 502, 503, 504},
                headers=self.authorize(),
                params=params,
            )
            self.require_success(response)
            page = InstancePage.model_validate_json(response.content)
            found.extend(instance.id for instance in page.instances or [])
            if page.next_token is None:
                return found
            params = params | {"after_token": page.next_token}

    def destroy(self, instance_id: int) -> None:
        response = self.call_api("DELETE", f"/v0/instances/{instance_id}/", {})
        if response.is_success or response.status_code == 404:
            return
        match self.observe(instance_id):
            case Halted(instance_state="missing"):
                return
            case _:
                self.require_success(response)

    def download_reported_exit_code(self, requested: httpx.Response) -> int | None:
        match self.download_log(requested):
            case None:
                return None
            case str() as log_text:
                return read_exit_code(log_text)
            case _ as log_text:
                assert_never(log_text)

    def download_log(self, requested: httpx.Response) -> str | None:
        log = self.send_with_retries(
            "GET", RequestedLog.model_validate_json(requested.content).result_url, {403, 404, 500, 502, 503, 504}
        )
        if log.status_code in {403, 404}:
            return None
        self.require_success(log)
        return log.text

    def authorize(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key.get_secret_value()}"}

    def call_api(self, method: str, path: str, body: object) -> httpx.Response:
        return self.send_with_retries(
            method, f"{self.settings.vast_api_url}{path}", {500, 502, 503, 504}, headers=self.authorize(), json=body
        )

    def send_with_retries(
        self,
        method: str,
        url: str,
        retried_statuses: set[int],
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        json: object = None,
    ) -> httpx.Response:
        response = self.send(method, url, headers, params, json)
        for attempt in range(1, self.settings.vast_request_attempts):
            if response.status_code != 429 and response.status_code not in retried_statuses:
                break
            self.sleep(self.settings.vast_retry_delay_seconds * attempt)
            response = self.send(method, url, headers, params, json)
        return response

    def send(
        self, method: str, url: str, headers: dict[str, str] | None, params: dict[str, str] | None, json: object
    ) -> httpx.Response:
        try:
            return self.http.request(method, url, headers=headers, params=params, json=json)
        except httpx.TransportError as error:
            raise CommandError(f"The request to {httpx.URL(url).host} did not complete: {error}") from error

    def require_success(self, response: httpx.Response) -> None:
        if not response.is_success:
            request = response.request
            raise CommandError(
                f"{request.url.host} returned status {response.status_code} for {request.method} {request.url.path}."
            )
