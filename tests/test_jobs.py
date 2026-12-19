import base64
import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import keyring
import pytest
import typer
import yaml
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_ssh_private_key
from keyring.backend import KeyringBackend
from keyring.backends.fail import Keyring as FailKeyring
from pydantic import SecretStr, ValidationError
from typer.testing import CliRunner

from llm_lab.cli import app
from llm_lab.cli.jobs.deps import get_http_client, get_offer_picker
from llm_lab.cli.jobs.picker import OfferPicker, TerminalOfferPicker, format_offer_table
from llm_lab.errors import CommandError
from llm_lab.jobs.access import JobAccessStore, SshEndpoint, build_ssh_config
from llm_lab.jobs.orchestrator import JobOrchestrator, find_new_log_lines
from llm_lab.jobs.protocol import (
    Absent,
    Active,
    Completed,
    EnvironmentSecretSource,
    Halted,
    JobSpec,
    KeyringItem,
    KeyringSecretSource,
    Offer,
    OfferSort,
    SecretSource,
)
from llm_lab.jobs.vast import VastInstanceProvider
from llm_lab.secrets import LocalSecretReader
from llm_lab.settings import Settings, get_settings
from tests.conftest import run_cli


@dataclass
class FakeVast:
    unavailable_offers: set[int] = field(default_factory=set)
    actual_statuses: Iterator[str] = field(default_factory=lambda: iter(["loading", "running"]))
    log_text: str = "step 1\nllm-lab-job-exit-code=0\n"
    missing_instance_response: httpx.Response = field(
        default_factory=lambda: httpx.Response(404, json={"success": False, "error": "not_found"})
    )
    fail_before: dict[tuple[str, str], Callable[[], httpx.Response]] = field(default_factory=dict)
    live_instances: dict[int, str] = field(default_factory=dict)
    rented_offers: list[int] = field(default_factory=list)
    offers: list[dict[str, object]] = field(
        default_factory=lambda: [
            {
                "id": 31,
                "gpu_name": "RTX 4090",
                "num_gpus": 1,
                "gpu_ram": 24564,
                "dph_total": 0.31,
                "dlperf_per_dphtotal": 280.4,
                "reliability": 0.991,
                "geolocation": "Norway, NO",
                "inet_down": 812.4,
            },
            {
                "id": 32,
                "gpu_name": "L40S",
                "num_gpus": 1,
                "gpu_ram": 46068,
                "dph_total": 0.52,
                "dlperf_per_dphtotal": 190.0,
                "reliability": 0.985,
                "geolocation": None,
                "inet_down": 95.0,
            },
        ]
    )
    requests: list[httpx.Request] = field(default_factory=list)
    ports: dict[str, list[dict[str, str]]] = field(
        default_factory=lambda: {"2222/tcp": [{"HostIp": "0.0.0.0", "HostPort": "41022"}]}
    )

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        parts = request.url.path.strip("/").split("/")
        if request.url.host == "logs.test":
            if "Authorization" in request.headers:
                return httpx.Response(400)
            return httpx.Response(200, text=self.log_text)
        if request.headers["Authorization"] != "Bearer secret-key":
            return httpx.Response(401)
        match request.method, parts:
            case "PUT", ["api", "v0", "asks", offer_id]:
                if int(offer_id) in self.unavailable_offers:
                    return httpx.Response(404, json={"success": False, "error": "invalid_args"})
                instance_id = 9000 + len(self.rented_offers)
                self.rented_offers.append(int(offer_id))
                self.live_instances[instance_id] = json.loads(request.content)["label"]
                if failure := self.fail_before.get(("PUT", "asks")):
                    return failure()
                return httpx.Response(200, json={"success": True, "new_contract": instance_id})
            case "POST", ["api", "v0", "bundles"]:
                return httpx.Response(200, json={"offers": self.offers})
            case "PUT", ["api", "v0", "instances", "request_logs", instance_id]:
                if failure := self.fail_before.get(("PUT", "request_logs")):
                    return failure()
                return httpx.Response(200, json={"success": True, "result_url": f"https://logs.test/{instance_id}.log"})
            case "GET", ["api", "v0", "instances", instance_id]:
                if failure := self.fail_before.get(("GET", "instances")):
                    return failure()
                if int(instance_id) not in self.live_instances:
                    return httpx.Response(404)
                return httpx.Response(
                    200,
                    json={
                        "instances": {
                            "actual_status": next(self.actual_statuses, "running"),
                            "public_ipaddr": "203.0.113.5",
                            "ports": self.ports,
                        }
                    },
                )
            case "GET", ["api", "v1", "instances"]:
                label = json.loads(request.url.params["select_filters"])["label"]["eq"]
                matching = [{"id": instance_id} for instance_id, live in self.live_instances.items() if live == label]
                return httpx.Response(200, json={"success": True, "instances": matching})
            case "DELETE", ["api", "v0", "instances", instance_id]:
                if int(instance_id) not in self.live_instances:
                    return self.missing_instance_response
                del self.live_instances[int(instance_id)]
                return httpx.Response(200, json={"success": True})
            case _:
                return httpx.Response(400)


class MemoryKeyring(KeyringBackend):
    def __init__(self) -> None:
        super().__init__()
        self.passwords: dict[tuple[str, str], str] = {}

    def get_password(self, service: str, username: str) -> str | None:
        return self.passwords.get((service, username))

    def set_password(self, service: str, username: str, password: str) -> None:
        self.passwords[service, username] = password

    def delete_password(self, service: str, username: str) -> None:
        del self.passwords[service, username]


@dataclass
class FakeSecretReader:
    values: list[tuple[SecretSource, SecretStr]]

    def read(self, source: SecretSource) -> SecretStr | None:
        return next((value for known, value in self.values if known == source), None)


@dataclass
class Workbench:
    vast: FakeVast
    orchestrator: JobOrchestrator
    sleeps: list[float]
    access: JobAccessStore


@pytest.fixture
def workbench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Workbench]:
    vast = FakeVast()
    sleeps: list[float] = []
    previous_keyring = keyring.get_keyring()
    keyring.set_keyring(MemoryKeyring())
    keyring.set_password("llm-lab", "VAST_API_KEY", "secret-key")
    monkeypatch.setenv("LLM_LAB_JOB_ACCESS_DIR", str(tmp_path / "access"))
    settings = Settings()
    access = JobAccessStore(settings)
    provider = VastInstanceProvider(
        settings,
        httpx.Client(transport=httpx.MockTransport(vast.handle)),
        sleeps.append,
    )
    secrets = FakeSecretReader([(build_spec().secret_environment["HF_TOKEN"], SecretStr("hf-secret-value"))])
    yield Workbench(vast, JobOrchestrator(settings, provider, secrets, access, sleeps.append), sleeps, access)
    get_settings.cache_clear()
    keyring.set_keyring(previous_keyring)


@dataclass
class FakePicker:
    choice: int | None
    shown: list[list[int]] = field(default_factory=list)

    sort: OfferSort | None = None

    def pick(self, offers: Sequence[Offer], load: Callable[[OfferSort], Sequence[Offer]]) -> Offer | None:
        if self.sort is not None:
            offers = load(self.sort)
        self.shown.append([offer.offer_id for offer in offers])
        return None if self.choice is None else offers[self.choice]


def build_cli(vast: FakeVast, picker: OfferPicker | None = None) -> typer.Typer:
    overrides: dict[Callable[..., object], Callable[..., object]] = {
        get_http_client: lambda: httpx.Client(transport=httpx.MockTransport(vast.handle))
    }
    if picker is not None:
        overrides[get_offer_picker] = lambda: picker
    return app.with_dependency_overrides(overrides)


def build_spec() -> JobSpec:
    return JobSpec(
        name="train",
        image="ghcr.io/example/train:1",
        command=("python", "train.py", "--note", "two words"),
        environment={"SEED": "1"},
        secret_environment={
            "HF_TOKEN": KeyringSecretSource(keyring=KeyringItem(service="huggingface", username="token"))
        },
        disk_gb=40,
    )


def test_submit_rents_the_given_offer_and_returns_while_the_instance_runs(workbench: Workbench) -> None:
    """
    Arrange: a job spec that sets an environment variable, a secret and a command with an argument that contains a
        space.
    Act: submit the job with an offer ID.
    Assert: the submission returns the instance of that offer, the requests to Vast.ai are the search for instances
        with the label of the job and the rent request of that offer, no request waited for a retry, and the rent
        request has the image, the disk, the label, the environment with the secret value and the SSH keys, and a
        script that starts sshd, runs the quoted command one time, stores and prints the exit code and then keeps
        the container up.
    """
    instance_id = workbench.orchestrator.submit(build_spec(), 11)

    assert instance_id == 9000
    assert workbench.vast.rented_offers == [11]
    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}
    assert workbench.sleeps == []
    assert [(request.method, request.url.path) for request in workbench.vast.requests] == [
        ("GET", "/api/v1/instances/"),
        ("PUT", "/api/v0/asks/11/"),
    ]
    rent = json.loads(workbench.vast.requests[-1].content)
    environment = rent.pop("env")
    assert environment.keys() == {
        "SEED",
        "HF_TOKEN",
        "LLM_LAB_SSH_AUTHORIZED_KEY",
        "LLM_LAB_SSH_HOST_KEY",
        "-p 2222:2222",
    }
    assert (environment["SEED"], environment["HF_TOKEN"], environment["-p 2222:2222"]) == ("1", "hf-secret-value", "1")
    assert rent == {
        "client_id": "me",
        "image": "ghcr.io/example/train:1",
        "disk": 40.0,
        "label": "llm-lab-job-train",
        "runtype": "args",
        "args": [
            "sh",
            "-c",
            "if command -v sshd >/dev/null 2>&1; then\n"
            "mkdir -p -m 700 /run/sshd /root/.ssh\n"
            "mkdir -p /etc/profile.d\n"
            "printf '%s\\n' \"$LLM_LAB_SSH_AUTHORIZED_KEY\" > /run/sshd/llm-lab-authorized-keys\n"
            "(umask 077 && printf '%s' \"$LLM_LAB_SSH_HOST_KEY\" | base64 -d > /run/sshd/llm-lab-host-key)\n"
            'printf \'export PATH="%s"\\n\' "$PATH" > /etc/profile.d/llm-lab-path.sh\n'
            '"$(command -v sshd)" -p 2222 -h /run/sshd/llm-lab-host-key '
            "-o 'AuthorizedKeysFile=/run/sshd/llm-lab-authorized-keys .ssh/authorized_keys' "
            "-o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password\n"
            "fi\n"
            "if [ ! -e /llm-lab-job-exit-code ]; then\n"
            "python train.py --note 'two words'\n"
            'echo "$?" > /llm-lab-job-exit-code\n'
            "fi\n"
            "exit_code=$(cat /llm-lab-job-exit-code)\n"
            'echo "llm-lab-job-exit-code=$exit_code"\n'
            "echo 'llm-lab: the instance stays up until llm-lab jobs destroy runs.'\n"
            "sleep infinity",
        ],
    }


def test_cli_reports_an_invalid_manifest_as_one_message(tmp_path: Path, workbench: Workbench) -> None:
    """
    Arrange: a manifest file with a job name that is not valid and no disk size.
    Act: submit the manifest with the CLI.
    Assert: the command exits with code 1 and prints one error that names the manifest file and each field that is not
        valid.
    """
    manifest = tmp_path / "job.yaml"
    manifest.write_text("name: Not/A/Name\nimage: busybox\n")

    invalid_manifest = CliRunner().invoke(
        app, ["jobs", "submit", str(manifest), "--offer", "11"], catch_exceptions=False
    )

    assert invalid_manifest.exit_code == 1
    assert invalid_manifest.output.startswith(f"Error: {manifest} is not a valid job manifest:\n  name: ")
    assert "  disk_gb: Field required\n" in invalid_manifest.output


def test_observe_reports_a_running_job_while_its_command_has_not_reported_an_exit_code(workbench: Workbench) -> None:
    """
    Arrange: a submitted job whose instance first has the status loading and then the status running, and whose log
        has no exit code.
    Act: observe the job two times.
    Assert: each observation reports the job as active on its instance, and the instance is live.
    """
    workbench.vast.log_text = "step 1\n"
    workbench.orchestrator.submit(build_spec(), 11)

    assert workbench.orchestrator.observe("train") == Active(9000)
    assert workbench.orchestrator.observe("train") == Active(9000)
    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}


@pytest.mark.parametrize(
    ("log_text", "exit_code"), [("llm-lab-job-exit-code=0\n", 0), ("llm-lab-job-exit-code=3\n", 3)]
)
def test_observe_reports_the_exit_code_and_keeps_the_instance_and_the_keys(
    workbench: Workbench, log_text: str, exit_code: int
) -> None:
    """
    Arrange: a submitted job whose instance is running and whose log has an exit code.
    Act: observe the job.
    Assert: the observation has the exit code of the log, the instance is live, and the SSH keys of the job exist.
    """
    workbench.vast.log_text = log_text
    workbench.vast.actual_statuses = iter(["running"])
    workbench.orchestrator.submit(build_spec(), 11)

    observation = workbench.orchestrator.observe("train")

    assert observation == Completed(9000, exit_code)
    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}
    assert (workbench.access.directory / "train").exists(), "Expected the SSH keys to stay until destroy."


def test_observe_reports_a_job_without_an_instance(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai with no instance for the job name absent.
    Act: observe the job with the name absent.
    Assert: the observation reports that the job has no instance.
    """
    assert workbench.orchestrator.observe("absent") == Absent()


@pytest.mark.parametrize("request_logs_response", [None, httpx.Response(404)])
def test_observe_reports_a_halted_instance_when_the_container_exited_without_an_exit_code(
    workbench: Workbench, request_logs_response: httpx.Response | None
) -> None:
    """
    Arrange: a submitted job whose instance has the status exited, and whose log has no exit code or whose log request
        returns status 404.
    Act: observe the job.
    Assert: the observation reports the instance as exited, and the instance is live.
    """
    workbench.vast.actual_statuses = iter(["exited"])
    workbench.vast.log_text = "killed\n"
    if request_logs_response is not None:
        workbench.vast.fail_before[("PUT", "request_logs")] = lambda: request_logs_response
    workbench.orchestrator.submit(build_spec(), 11)

    assert workbench.orchestrator.observe("train") == Halted(9000, "exited")
    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}


def test_submit_raises_an_error_and_removes_the_keys_when_the_offer_is_not_available(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai whose offer is not available to rent.
    Act: submit a job with that offer ID.
    Assert: the submission raises an error that names the offer, no offer is rented, and the SSH keys of the job are
        removed.
    """
    workbench.vast.unavailable_offers = {11}

    with pytest.raises(CommandError, match="Offer 11 is not available to rent"):
        workbench.orchestrator.submit(build_spec(), 11)

    assert workbench.vast.rented_offers == []
    assert not (workbench.access.directory / "train").exists(), "Expected the SSH keys to be removed."


def test_submit_rejects_a_job_name_that_has_an_instance_and_accepts_it_after_destroy(workbench: Workbench) -> None:
    """
    Arrange: a submitted job.
    Act: submit a job with the same name, then destroy the job and submit the job with the same name again.
    Assert: the submission before the destroy raises an error that names the destroy command and keeps the SSH keys
        of the first submission, and the submission after the destroy rents a second instance.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    identity = (workbench.access.directory / "train" / "id_ed25519").read_text()

    with pytest.raises(CommandError, match="`llm-lab jobs destroy train`"):
        workbench.orchestrator.submit(build_spec(), 11)

    assert (workbench.access.directory / "train" / "id_ed25519").read_text() == identity
    workbench.orchestrator.destroy("train")
    assert workbench.orchestrator.submit(build_spec(), 11) == 9001
    assert workbench.vast.rented_offers == [11, 11]


def raise_read_timeout() -> httpx.Response:
    raise httpx.ReadTimeout("the response of the rent request was lost")


def test_instance_is_destroyed_when_the_response_of_the_rent_request_is_lost(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai that creates the instance for a rent request and then raises a read timeout.
    Act: submit a job.
    Assert: the submission raises an error that says the request did not complete, the rented instance is destroyed,
        and the SSH keys of the job are removed.
    """
    workbench.vast.fail_before[("PUT", "asks")] = raise_read_timeout

    with pytest.raises(CommandError, match="did not complete"):
        workbench.orchestrator.submit(build_spec(), 11)

    assert workbench.vast.rented_offers == [11]
    assert workbench.vast.live_instances == {}
    assert not (workbench.access.directory / "train").exists(), "Expected the SSH keys to be removed."


def test_observe_raises_an_error_and_keeps_the_instance_when_vast_returns_a_server_error(workbench: Workbench) -> None:
    """
    Arrange: a submitted job, and a fake Vast.ai that returns status 500 for each request for the instance.
    Act: observe the job.
    Assert: the observation raises an error that names the status 500, and the instance is live.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    workbench.vast.fail_before[("GET", "instances")] = lambda: httpx.Response(500)

    with pytest.raises(CommandError, match="status 500"):
        workbench.orchestrator.observe("train")

    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}


def test_rate_limited_request_is_sent_again_after_a_delay(workbench: Workbench) -> None:
    """
    Arrange: a submitted job, and a fake Vast.ai that returns status 429 two times for the request for the instance and
        then returns the status running.
    Act: observe the job.
    Assert: the observation has the exit code 0, and the provider waited 2 seconds and then 4 seconds before it sent
        the request again.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    responses = iter([httpx.Response(429), httpx.Response(429)])
    workbench.vast.fail_before[("GET", "instances")] = lambda: (
        next(responses, None) or httpx.Response(200, json={"instances": {"actual_status": "running"}})
    )

    assert workbench.orchestrator.observe("train") == Completed(9000, 0)
    assert workbench.sleeps == [2, 4]


@pytest.mark.parametrize(
    "missing_instance_response",
    [
        httpx.Response(404, json={"success": False, "error": "not_found"}),
        httpx.Response(400, json={"success": False, "error": "invalid_args"}),
    ],
)
def test_destroy_destroys_each_instance_of_the_job_and_removes_the_keys(
    workbench: Workbench, missing_instance_response: httpx.Response
) -> None:
    """
    Arrange: a fake Vast.ai that returns an error for a delete request of an instance that is not live, a submitted
        job, a second instance with the label of the job, and an instance of a different job.
    Act: destroy the job, then destroy the job a second time.
    Assert: the first destroy returns the two instances of the job, only the instance of the different job is live,
        the SSH keys of the job are removed, and the second destroy returns no instance.
    """
    workbench.vast.missing_instance_response = missing_instance_response
    workbench.orchestrator.submit(build_spec(), 11)
    workbench.vast.live_instances |= {502: "llm-lab-job-train", 503: "llm-lab-job-other"}

    assert workbench.orchestrator.destroy("train") == [9000, 502]
    assert workbench.vast.live_instances == {503: "llm-lab-job-other"}
    assert not (workbench.access.directory / "train").exists(), "Expected the SSH keys to be removed."
    assert workbench.orchestrator.destroy("train") == []


def test_settings_read_a_keyring_entry_only_for_a_field_with_the_annotation(workbench: Workbench) -> None:
    """
    Arrange: keyring entries for the API key, which has the keyring annotation, and for the API URL, which does not.
    Act: create the settings.
    Assert: the API key has the value from the keyring, and the API URL has its default value.
    """
    keyring.set_password("llm-lab", "vast_api_url", "https://wrong.test")
    keyring.set_password("llm-lab", "VAST_API_URL", "https://wrong.test")

    settings = Settings()

    assert settings.vast_api_key == SecretStr("secret-key")
    assert settings.vast_api_url == "https://console.vast.ai/api"


def test_settings_prefer_an_environment_variable_to_a_keyring_entry(
    workbench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: a keyring entry and an environment variable with different values for the API key.
    Act: create the settings.
    Assert: the API key has the value from the environment variable.
    """
    monkeypatch.setenv("LLM_LAB_VAST_API_KEY", "key-from-environment")

    assert Settings().vast_api_key == SecretStr("key-from-environment")


def test_cli_rejects_a_vast_command_when_the_api_key_has_no_keyring_entry(workbench: Workbench) -> None:
    """
    Arrange: a keyring without the entry for the API key.
    Act: print the manifest schema with the CLI, then show the status of a job with the CLI.
    Assert: the schema command exits with code 0, and the status command exits with code 1 and prints an error that
        tells the user to set the API key.
    """
    keyring.delete_password("llm-lab", "VAST_API_KEY")

    assert CliRunner().invoke(app, ["jobs", "schema"], catch_exceptions=False).exit_code == 0
    status = CliRunner().invoke(app, ["jobs", "status", "train"], catch_exceptions=False)
    assert status.exit_code == 1
    assert status.output == "Error: The Vast.ai API key is not set. Run `llm-lab secrets set VAST_API_KEY`.\n"


def test_cli_prompts_for_the_job_name_and_the_manifest_when_they_are_omitted(
    tmp_path: Path, workbench: Workbench
) -> None:
    """
    Arrange: a submitted job.
    Act: run the status command of the CLI without a job name and give the name at the prompt, then run the submit
        command without a manifest and give the path of a file that does not exist at the prompt.
    Assert: the status command prompts for the job name on stderr and reports the instance of the job on stdout, and
        the submit command prompts for the manifest file and exits with code 2 and an error that says the file does
        not exist.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    cli = build_cli(workbench.vast)

    status = CliRunner().invoke(cli, ["jobs", "status"], input="train\n", catch_exceptions=False)
    submit = CliRunner().invoke(cli, ["jobs", "submit", "--offer", "11"], input=f"{tmp_path / 'absent.yaml'}\n")

    assert status.stderr == "Job name:"
    assert status.stdout.endswith("running instance=9000\n")
    assert "Manifest file: " in submit.output
    assert submit.exit_code == 2
    assert "does not exist" in submit.output


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Not/A/Name"},
        {"command": []},
        {"retries": 2},
        {"stop_seconds_after_finished": 0},
        {"max_lifetime_seconds": 7200},
        {"environment": {"HF_TOKEN": "plain"}},
        {"secret_environment": ["WANDB_API_KEY"]},
        {"secret_environment": {"WANDB_API_KEY": "WANDB_API_KEY"}},
        {"secret_environment": {"WANDB_API_KEY": {"env": ""}}},
        {"secret_environment": {"WANDB_API_KEY": {"env": "WANDB_API_KEY", "default": "x"}}},
        {"secret_environment": {"HF_TOKEN": {"keyring": {"service": "huggingface"}}}},
        {"secret_environment": {"HF_TOKEN": {"keyring": {"service": "", "username": "token"}}}},
        {"placement": {"kind": "offer", "offer_id": 11}},
        {"project": "/work/train-job"},
        {"artifacts_directory": "/workspace/artifacts"},
        {"after_command": []},
        {"after_command": ["upload"], "after_command_timeout_seconds": 600},
    ],
)
def test_invalid_manifest_is_rejected(change: dict[str, object]) -> None:
    """
    Arrange: the fields of a valid job spec with one change that makes the spec not valid.
    Act: validate the changed fields as a job spec.
    Assert: the validation raises a validation error.
    """
    with pytest.raises(ValidationError):
        JobSpec.model_validate(build_spec().model_dump() | change)


def test_manifest_with_an_after_command_and_no_command_is_rejected() -> None:
    """
    Arrange: the fields of a valid job spec without a command and with an after_command.
    Act: validate the fields as a job spec.
    Assert: the validation raises a validation error that says the after_command needs a command.
    """
    fields = build_spec().model_dump() | {"command": None, "after_command": ["upload"]}

    with pytest.raises(ValidationError, match="after_command needs a command"):
        JobSpec.model_validate(fields)


def test_manifest_with_a_ttl_and_no_command_is_rejected() -> None:
    """
    Arrange: the fields of a valid job spec without a command and with stop_seconds_after_finished.
    Act: validate the fields as a job spec.
    Assert: the validation raises a validation error that says stop_seconds_after_finished needs a command.
    """
    fields = build_spec().model_dump() | {"command": None, "stop_seconds_after_finished": 600}

    with pytest.raises(ValidationError, match="stop_seconds_after_finished needs a command"):
        JobSpec.model_validate(fields)


def test_manifest_reads_a_keyring_source_and_an_environment_source() -> None:
    """
    Arrange: the YAML text of a secret_environment with a keyring source and an environment source.
    Act: validate it as part of a job spec.
    Assert: each name maps to the source of its kind with the given service, username or variable.
    """
    text = (
        "secret_environment:\n"
        "  HF_TOKEN:\n"
        "    keyring: {service: huggingface, username: token}\n"
        "  WANDB_API_KEY:\n"
        "    env: WANDB_API_KEY\n"
    )

    spec = JobSpec.model_validate(build_spec().model_dump() | yaml.safe_load(text))

    assert spec.secret_environment == {
        "HF_TOKEN": KeyringSecretSource(keyring=KeyringItem(service="huggingface", username="token")),
        "WANDB_API_KEY": EnvironmentSecretSource(env="WANDB_API_KEY"),
    }


@pytest.mark.parametrize("source", ["{}", "{keyring: {service: huggingface, username: token}, env: HF_TOKEN}"])
def test_cli_rejects_a_secret_source_without_exactly_one_kind(
    tmp_path: Path, workbench: Workbench, source: str
) -> None:
    """
    Arrange: a manifest file whose secret source has neither of the keys keyring and env, or has both.
    Act: submit the manifest with the CLI.
    Assert: the command exits with code 1, prints one error that names the secret and says that the source needs
        exactly one of the two keys, and sends no request.
    """
    manifest = tmp_path / "job.yaml"
    manifest.write_text(
        f"name: train\nimage: busybox\ncommand: [python, train.py]\ndisk_gb: 40\nsecret_environment:\n  HF_TOKEN: {source}\n"
    )

    result = CliRunner().invoke(
        build_cli(workbench.vast), ["jobs", "submit", str(manifest), "--offer", "11"], catch_exceptions=False
    )

    assert (result.exit_code, result.stderr) == (
        1,
        f"Error: {manifest} is not a valid job manifest:\n"
        "  secret_environment.HF_TOKEN: Expected an object with exactly one of the keys keyring or env\n",
    )
    assert workbench.vast.requests == []


def test_local_secret_reader_finds_no_value_without_a_keyring_backend(workbench: Workbench) -> None:
    """
    Arrange: a keyring module without a backend.
    Act: read a keyring source with the local secret reader.
    Assert: the reader returns no value.
    """
    keyring.set_keyring(FailKeyring())

    assert LocalSecretReader().read(build_spec().secret_environment["HF_TOKEN"]) is None


def test_cli_secrets_set_saves_only_the_vast_api_key(workbench: Workbench) -> None:
    """
    Arrange: a keyring without the entry for the API key.
    Act: run the secrets set command with the name HF_TOKEN, then with the name VAST_API_KEY and a value at the prompt.
    Assert: the command rejects HF_TOKEN with exit code 2, saves the value as the llm-lab keyring entry of the API key,
        and does not print the value.
    """
    keyring.delete_password("llm-lab", "VAST_API_KEY")

    rejected = CliRunner().invoke(app, ["secrets", "set", "HF_TOKEN"], input="value\nvalue\n")
    saved = CliRunner().invoke(app, ["secrets", "set", "VAST_API_KEY"], input="new-key\nnew-key\n")

    assert rejected.exit_code == 2
    assert (saved.exit_code, keyring.get_password("llm-lab", "VAST_API_KEY")) == (0, "new-key")
    assert "new-key" not in saved.output


@pytest.mark.parametrize(
    ("log_text", "exit_code"), [("llm-lab-job-exit-code=0\n", 0), ("llm-lab-job-exit-code=7\n", 7)]
)
def test_cli_submits_a_manifest_file_and_reports_what_vast_shows(
    tmp_path: Path, workbench: Workbench, monkeypatch: pytest.MonkeyPatch, log_text: str, exit_code: int
) -> None:
    """
    Arrange: a manifest file of a job that reads HF_TOKEN from a keyring entry of another service and WANDB_API_KEY
        from a local environment variable, a keyring without that entry, an empty local variable, and a fake Vast.ai
        whose instance is running and whose log has an exit code.
    Act: submit the manifest with the CLI, set the keyring entry and the local variable, submit the manifest two
        times, and then run the status, destroy and status commands of the CLI.
    Assert: the first submission fails with one error that names each secret and its source and sends no request, the
        secret values go to the rent request and are not in the output, the second submission prints only the
        instance ID to stdout, the third submission exits with code 1, prints nothing to stdout and names the destroy
        command on stderr, the status command exits with code 0 and prints the exit code of the command, the destroy
        command exits with code 0 and destroys the instance, and the last status command exits with code 0 and
        prints that the job has no instance.
    """
    workbench.vast.log_text = log_text
    workbench.vast.actual_statuses = iter(["running"])
    manifest = tmp_path / "job.yaml"
    manifest.write_text(
        "name: train\nimage: ghcr.io/example/train:1\ncommand: [python, train.py]\ndisk_gb: 40\n"
        "secret_environment:\n"
        "  HF_TOKEN:\n"
        "    keyring: {service: huggingface, username: token}\n"
        "  WANDB_API_KEY:\n"
        "    env: LOCAL_WANDB_KEY\n"
    )
    monkeypatch.setenv("LOCAL_WANDB_KEY", "")
    cli = build_cli(workbench.vast)

    def invoke(*arguments: str) -> tuple[int, str, str]:
        result = CliRunner().invoke(cli, ["jobs", *arguments], catch_exceptions=False)
        return result.exit_code, result.stdout, result.stderr

    assert invoke("submit", str(manifest), "--offer", "11") == (
        1,
        "",
        "Error: The secret HF_TOKEN has no value. llm-lab found no keyring entry with the service 'huggingface' and "
        "the username 'token'. Run `keyring set huggingface token`.\n"
        "The secret WANDB_API_KEY has no value. The local environment variable LOCAL_WANDB_KEY is not set or is "
        "empty.\n",
    )
    assert workbench.vast.requests == []
    keyring.set_password("huggingface", "token", "hf-secret-value")
    monkeypatch.setenv("LOCAL_WANDB_KEY", "wandb-secret-value")
    assert invoke("submit", str(manifest), "--offer", "11") == (0, "9000\n", "")
    environment = json.loads(workbench.vast.requests[-1].content)["env"]
    assert (environment["HF_TOKEN"], environment["WANDB_API_KEY"]) == ("hf-secret-value", "wandb-secret-value")
    assert invoke("submit", str(manifest), "--offer", "11") == (
        1,
        "",
        "Error: Job train exists on Vast.ai. Instance IDs: 9000. "
        "Run `llm-lab jobs destroy train` before you submit it again.\n",
    )
    assert invoke("status", "train") == (0, f"finished instance=9000 exit_code={exit_code}\n", "")
    assert invoke("destroy", "train")[0] == 0
    assert invoke("status", "train") == (0, "absent\n", "")
    assert workbench.vast.live_instances == {}


def test_instance_receives_the_public_half_of_the_local_identity_and_the_private_half_of_the_pinned_host_key(
    workbench: Workbench,
) -> None:
    """
    Arrange: a job spec.
    Act: submit the job.
    Assert: the rent request has the public key of the local identity file as the authorized key, the known hosts file
        has the alias of the job and the public key of the host key that the rent request has, and the identity
        file has the mode 0o600.
    """
    workbench.orchestrator.submit(build_spec(), 11)

    environment = json.loads(workbench.vast.requests[-1].content)["env"]
    directory = workbench.access.directory / "train"
    identity = load_ssh_private_key((directory / "id_ed25519").read_bytes(), password=None)
    host_key = load_ssh_private_key(base64.b64decode(environment["LLM_LAB_SSH_HOST_KEY"]), password=None)
    actual = (
        environment["LLM_LAB_SSH_AUTHORIZED_KEY"],
        (directory / "known_hosts").read_text(),
        (directory / "id_ed25519").stat().st_mode & 0o777,
    )
    expected = (
        identity.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode(),
        f"llm-lab-train {host_key.public_key().public_bytes(Encoding.OpenSSH, PublicFormat.OpenSSH).decode()}\n",
        0o600,
    )
    assert actual == expected, f"Expected the identity, the pinned host key and the file mode {expected}, got {actual}."


def test_ssh_config_quotes_the_key_paths_and_doubles_each_percent_sign() -> None:
    """
    Arrange: an SSH endpoint and a key directory whose path has a space and a percent sign.
    Act: build the SSH config block of the job.
    Assert: the block has the host alias of the job, the endpoint, the root user, the two key files in double quotes
        with each percent sign doubled, and strict host key checking against the pinned alias of the job.
    """
    config = build_ssh_config("train", SshEndpoint(host="203.0.113.5", port=41022), Path("/home/a b/100%/train"))

    assert config == (
        "Host train\n"
        "  HostName 203.0.113.5\n"
        "  Port 41022\n"
        "  User root\n"
        '  IdentityFile "/home/a b/100%%/train/id_ed25519"\n'
        "  IdentitiesOnly yes\n"
        '  UserKnownHostsFile "/home/a b/100%%/train/known_hosts"\n'
        "  StrictHostKeyChecking yes\n"
        "  HostKeyAlias llm-lab-train"
    )


def test_ssh_config_rejects_a_key_directory_with_a_double_quote() -> None:
    """
    Arrange: a key directory whose path has a double quote.
    Act: build the SSH config block of the job.
    Assert: the call raises an error that names the double quote.
    """
    with pytest.raises(CommandError, match="double quote"):
        build_ssh_config("train", SshEndpoint(host="203.0.113.5", port=41022), Path('/home/a"b/train'))


def test_cli_prints_only_the_ssh_config_block_of_the_job_to_stdout(
    tmp_path: Path, workbench: Workbench, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: a submitted job, a CLI that uses the fake Vast.ai, and settings with a relative access directory that
        names the key directory of the job from the working directory.
    Act: run the ssh-config command of the CLI.
    Assert: the command exits with code 0, prints nothing to stderr, and prints to stdout only the config block with
        the mapped port, the public address and the absolute paths of the key files of the job.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_LAB_JOB_ACCESS_DIR", "access")
    get_settings.cache_clear()

    result = CliRunner().invoke(build_cli(workbench.vast), ["jobs", "ssh-config", "train"], catch_exceptions=False)

    directory = tmp_path.resolve() / "access" / "train"
    assert (result.exit_code, result.stderr) == (0, "")
    assert result.stdout == (build_ssh_config("train", SshEndpoint(host="203.0.113.5", port=41022), directory) + "\n")
    assert f'IdentityFile "{directory}/id_ed25519"' in result.stdout


def remove_the_instances(workbench: Workbench) -> None:
    workbench.vast.live_instances.clear()


def add_a_second_instance(workbench: Workbench) -> None:
    workbench.vast.live_instances[502] = "llm-lab-job-train"


def map_only_another_port(workbench: Workbench) -> None:
    workbench.vast.ports = {"8080/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40080"}]}


def remove_the_keys(workbench: Workbench) -> None:
    workbench.access.remove("train")


@pytest.mark.parametrize(
    ("change", "error"),
    [
        (remove_the_instances, "Error: Job train has no instance to connect to.\n"),
        (
            add_a_second_instance,
            "Error: Job train has more than one instance. Instance IDs: 9000, 502. "
            "Run `llm-lab jobs destroy train` to destroy them.\n",
        ),
        (map_only_another_port, "Error: Instance 9000 does not map the SSH port 2222 to a public port.\n"),
        (remove_the_keys, "Error: No SSH key exists for job train in "),
    ],
)
def test_cli_ssh_config_prints_nothing_to_stdout_after_a_failure(
    workbench: Workbench, change: Callable[[Workbench], None], error: str
) -> None:
    """
    Arrange: a submitted job, and a change that removes its instance, adds a second instance with its label, maps only a
        port that is not the SSH port, or removes its SSH keys.
    Act: run the ssh-config command of the CLI.
    Assert: the command exits with code 1, prints nothing to stdout, and prints the error to stderr.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    change(workbench)

    result = CliRunner().invoke(build_cli(workbench.vast), ["jobs", "ssh-config", "train"], catch_exceptions=False)

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.startswith(error)


def test_cli_destroy_destroys_the_instance_and_removes_the_keys(workbench: Workbench) -> None:
    """
    Arrange: a submitted job and a CLI that uses the fake Vast.ai.
    Act: run the destroy command of the CLI two times.
    Assert: each run exits with code 0 and prints nothing to stdout, the first run names the destroyed instance on
        stderr, the second run says on stderr that the job has no instance, no instance is live, and the SSH keys of
        the job are removed.
    """
    workbench.orchestrator.submit(build_spec(), 11)
    cli = build_cli(workbench.vast)

    first = CliRunner().invoke(cli, ["jobs", "destroy", "train"], catch_exceptions=False)
    second = CliRunner().invoke(cli, ["jobs", "destroy", "train"], catch_exceptions=False)

    assert (first.exit_code, first.stdout, first.stderr) == (0, "", "Destroyed the instances of job train: 9000.\n")
    assert (second.exit_code, second.stdout, second.stderr) == (0, "", "Job train has no instance.\n")
    assert workbench.vast.live_instances == {}
    assert not (workbench.access.directory / "train").exists(), "Expected the SSH keys to be removed."


def test_instance_reports_the_exit_code_before_it_runs_the_after_command_one_time(workbench: Workbench) -> None:
    """
    Arrange: a job spec with an after_command.
    Act: submit the job.
    Assert: after the command, the script stores and prints the exit code, runs the quoted after_command with the exit
        code in LLM_LAB_JOB_EXIT_CODE, marks the after_command as started before it runs so that a restart does not
        run it again, prints the exit code again, and then keeps the container up.
    """
    spec = build_spec().model_copy(update={"after_command": ("sh", "-c", 'upload "$OUT"')})

    workbench.orchestrator.submit(spec, 11)

    script = json.loads(workbench.vast.requests[-1].content)["args"][2]
    expected = (
        "if [ ! -e /llm-lab-job-exit-code ]; then\n"
        "python train.py --note 'two words'\n"
        'echo "$?" > /llm-lab-job-exit-code\n'
        "fi\n"
        "exit_code=$(cat /llm-lab-job-exit-code)\n"
        'echo "llm-lab-job-exit-code=$exit_code"\n'
        "if [ ! -e /llm-lab-after-command-started ]; then\n"
        "touch /llm-lab-after-command-started\n"
        'LLM_LAB_JOB_EXIT_CODE="$exit_code" sh -c \'upload "$OUT"\'\n'
        "fi\n"
        'echo "llm-lab-job-exit-code=$exit_code"\n'
        "echo 'llm-lab: the instance stays up until llm-lab jobs destroy runs.'\n"
        "sleep infinity"
    )
    assert script.endswith(expected)


def test_instance_stops_itself_after_the_wait_that_follows_the_job(workbench: Workbench) -> None:
    """
    Arrange: a job spec with stop_seconds_after_finished.
    Act: submit the job.
    Assert: after the exit code line, the script waits for the given time, stops its own instance through the Vast.ai API
        with the credentials of the container, and then keeps the container up.
    """
    spec = build_spec().model_copy(update={"stop_seconds_after_finished": 600})

    workbench.orchestrator.submit(spec, 11)

    script = json.loads(workbench.vast.requests[-1].content)["args"][2]
    expected = (
        'echo "llm-lab-job-exit-code=$exit_code"\n'
        'echo "llm-lab: the job ended with exit code $exit_code. The instance stops itself in 600 seconds."\n'
        "sleep 600\n"
        'echo "llm-lab: the instance $CONTAINER_ID sends a stop request to the Vast.ai API."\n'
        'if curl -fsS -X PUT -H "Authorization: Bearer $CONTAINER_API_KEY" '
        "-H 'Content-Type: application/json' -d '{\"state\": \"stopped\"}' "
        '"https://console.vast.ai/api/v0/instances/$CONTAINER_ID/"; then\n'
        "echo 'llm-lab: Vast.ai accepted the stop request. The instance stops soon. "
        "Its disk costs money until llm-lab jobs destroy runs.'\n"
        "else\n"
        'echo "llm-lab: the stop request failed with curl exit code $?. '
        'The instance stays up until llm-lab jobs destroy runs."\n'
        "fi\n"
        "sleep infinity"
    )
    assert script.endswith(expected)


def test_instance_of_a_job_without_a_command_only_starts_sshd_and_waits(workbench: Workbench) -> None:
    """
    Arrange: a job spec without a command.
    Act: submit the job.
    Assert: the script ends with the sshd block and then keeps the container up, and it has no exit code file and no
        exit code line.
    """
    spec = build_spec().model_copy(update={"command": None})

    workbench.orchestrator.submit(spec, 11)

    script = json.loads(workbench.vast.requests[-1].content)["args"][2]
    assert script.endswith(
        "-o PermitRootLogin=prohibit-password\nfi\n"
        "echo 'llm-lab: the instance stays up until llm-lab jobs destroy runs.'\n"
        "sleep infinity"
    )
    assert "llm-lab-job-exit-code" not in script


def test_cli_reports_a_running_instance_for_a_manifest_without_a_command(tmp_path: Path, workbench: Workbench) -> None:
    """
    Arrange: a manifest file without a command, and a fake Vast.ai whose instance is running and whose log has no
        exit code.
    Act: submit the manifest with the CLI, then run the status command of the CLI.
    Assert: the submission prints the instance ID, and the status command exits with code 0 and reports the instance
        as running.
    """
    workbench.vast.log_text = "sshd started\n"
    workbench.vast.actual_statuses = iter(["running"])
    manifest = tmp_path / "job.yaml"
    manifest.write_text("name: train\nimage: ghcr.io/example/train:1\ndisk_gb: 40\n")
    cli = build_cli(workbench.vast)

    submit = CliRunner().invoke(cli, ["jobs", "submit", str(manifest), "--offer", "11"], catch_exceptions=False)
    status = CliRunner().invoke(cli, ["jobs", "status", "train"], catch_exceptions=False)

    assert (submit.exit_code, submit.stdout) == (0, "9000\n")
    assert (status.exit_code, status.stdout) == (0, "running instance=9000\n")


def test_committed_manifest_schema_matches_the_schema_command() -> None:
    """
    Arrange: read the committed file schemas/job.schema.json.
    Act: run the schema command.
    Assert: the output of the command is the same as the committed file.
    """
    committed = (Path(__file__).parent.parent / "schemas" / "job.schema.json").read_text()

    assert run_cli(app, ["jobs", "schema"]) == committed, (
        "Expected schemas/job.schema.json to match the output of llm-lab jobs schema."
    )


@pytest.mark.parametrize(
    ("shown", "tail", "new"),
    [
        ([], ["a", "b"], ["a", "b"]),
        (["a", "b"], ["a", "b"], []),
        (["a", "b"], ["a", "b", "c"], ["c"]),
        (["a", "b", "c"], ["b", "c", "d", "e"], ["d", "e"]),
        (["a", "b"], ["x", "y"], ["x", "y"]),
    ],
)
def test_new_log_lines_are_the_lines_after_the_shown_end_of_the_tail(
    shown: list[str], tail: list[str], new: list[str]
) -> None:
    """
    Arrange: the lines shown so far and a new tail of the log.
    Act: find the new lines.
    Assert: the new lines are the lines of the tail after the longest end of the shown lines that starts the tail.
    """
    assert find_new_log_lines(shown, tail) == new


@pytest.fixture
def fast_poll(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("LLM_LAB_JOB_POLL_SECONDS", "0.001")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.usefixtures("fast_poll")
@pytest.mark.parametrize("exit_code", [0, 7])
def test_cli_run_rents_the_selected_offer_shows_the_log_destroys_the_instance_and_exits_with_the_code(
    workbench: Workbench, monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    """
    Arrange: a fake Vast.ai with two offers, an instance that is loading and then running, and a log with an exit code.
    Act: run a command with two GPU models, a timeout, an environment variable and a secret from a local variable.
    Assert: the offer search asks for 20 offers of any of the GPU models with spaces, the GPU count, the disk, a
        direct port, CUDA 13.2 and the lowest price first; the picker shows both offers; the selected second offer is
        rented with the command under `timeout`, the environment and the
        secret; stdout holds each log line one time; the instance is destroyed; and the CLI exits with the exit code
        of the command.
    """
    workbench.vast.log_text = f"step 1\nllm-lab-job-exit-code={exit_code}\n"
    monkeypatch.setenv("LOCAL_WANDB", "wandb-secret-value")
    arguments = ["jobs", "run", "--name", "train", "--image", "ghcr.io/example/train:1", "--gpu", "RTX_4090, L40S"]
    arguments += ["--timeout", "2h", "--env", "SEED=1", "--secret", "LOCAL_WANDB", "--", "python", "train.py", "-x"]

    picker = FakePicker(choice=1)

    result = CliRunner().invoke(build_cli(workbench.vast, picker), arguments, catch_exceptions=False)

    search = json.loads(next(r for r in workbench.vast.requests if r.url.path == "/api/v0/bundles/").content)
    assert search["gpu_name"] == {"in": ["RTX 4090", "L40S"]}
    assert (search["num_gpus"], search["allocated_storage"], search["order"]) == ({"eq": 1}, 40, [["dph_total", "asc"]])
    assert (search["direct_port_count"], search["cuda_max_good"], search["limit"]) == ({"gte": 1}, {"gte": 13.2}, 20)
    assert picker.shown == [[31, 32]]
    assert workbench.vast.rented_offers == [32]
    rent = json.loads(next(r for r in workbench.vast.requests if r.url.path == "/api/v0/asks/32/").content)
    assert "timeout 2h python train.py -x\n" in rent["args"][2]
    assert (rent["env"]["SEED"], rent["env"]["LOCAL_WANDB"]) == ("1", "wandb-secret-value")
    assert (result.exit_code, result.stdout) == (exit_code, f"step 1\nllm-lab-job-exit-code={exit_code}\n")
    assert "Destroyed instance 9000." in result.stderr
    assert workbench.vast.live_instances == {}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (["--gpu", "H200,B200"], "Error: No Vast.ai offer has 1 x H200 or B200, 40 GB of disk"),
        (["--gpu", " , "], "Error: --gpu names no GPU model.\n"),
        (["--gpu", "H200", "--offer", "11"], "Error: Give exactly one of --gpu and --offer.\n"),
        (["--offer", "11", "--timeout", "soon"], "Error: --timeout 'soon' is not a duration"),
        (["--offer", "11", "--env", "SEED"], "Error: --env 'SEED' is not NAME=VALUE.\n"),
        (["--offer", "11", "--name", "Bad/Name"], "Error: The options do not make a valid job:\n  name: "),
    ],
)
def test_cli_run_rejects_bad_options_and_rents_nothing(workbench: Workbench, change: list[str], message: str) -> None:
    """
    Arrange: a fake Vast.ai without offers.
    Act: run a command with options that find no offer or are not valid.
    Assert: the CLI exits with code 1, prints one error that starts with the expected text, and rents nothing.
    """
    workbench.vast.offers = []

    result = CliRunner().invoke(
        build_cli(workbench.vast),
        ["jobs", "run", "--image", "busybox", *change, "--", "true"],
        catch_exceptions=False,
    )

    assert result.exit_code == 1
    assert result.stderr.startswith(message)
    assert workbench.vast.rented_offers == []


def test_cli_run_with_detach_prints_the_instance_and_keeps_it(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai.
    Act: run a command with --offer and --detach.
    Assert: stdout holds only the instance ID, and the instance is live.
    """
    result = CliRunner().invoke(
        build_cli(workbench.vast),
        ["jobs", "run", "--name", "train", "--image", "busybox", "--offer", "11", "--detach", "--", "true"],
        catch_exceptions=False,
    )

    assert (result.exit_code, result.stdout) == (0, "9000\n")
    assert workbench.vast.live_instances == {9000: "llm-lab-job-train"}


@pytest.mark.parametrize(
    ("picker", "message"),
    [
        (FakePicker(choice=None), "Error: No offer selected. Nothing was rented.\n"),
        (None, "Error: No terminal to select an offer in. Pass --offer <ID> or --best.\n"),
    ],
)
def test_cli_run_without_a_selection_rents_nothing(
    workbench: Workbench, picker: FakePicker | None, message: str
) -> None:
    """
    Arrange: a fake Vast.ai with two offers, and a picker that cancels or the terminal picker without a terminal.
    Act: run a command with --detach.
    Assert: nothing is rented, and the CLI prints one error.
    """
    result = CliRunner().invoke(
        build_cli(workbench.vast, picker),
        ["jobs", "run", "--name", "train", "--image", "busybox", "--gpu", "RTX_4090", "--detach", "--", "true"],
        catch_exceptions=False,
    )

    assert workbench.vast.rented_offers == []
    assert result.stderr == message


def test_cli_run_with_best_rents_the_first_offer_of_the_list_without_the_picker(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai with two offers, and a picker that would select the second offer.
    Act: run a command with --best and --detach.
    Assert: the first offer is rented, and the picker shows nothing.
    """
    picker = FakePicker(choice=1)

    result = CliRunner().invoke(
        build_cli(workbench.vast, picker),
        [
            "jobs",
            "run",
            "--name",
            "train",
            "--image",
            "busybox",
            "--gpu",
            "RTX_4090",
            "--best",
            "--detach",
            "--",
            "true",
        ],
        catch_exceptions=False,
    )

    assert (result.exit_code, workbench.vast.rented_offers, picker.shown) == (0, [31], [])


def test_offer_table_aligns_the_columns_and_names_an_unknown_location() -> None:
    """
    Arrange: two offers, one without a location.
    Act: format the table.
    Assert: the header and the rows have the same column starts, the offer without a location shows unknown, the
        low price is green and the high price yellow, and the reliability under 0.99 is red.
    """
    offers = [
        Offer(31, "RTX 4090", 1, 24, 0.31, 280.4, 0.991, "Norway, NO", 812.4),
        Offer(1234, "H100 SXM", 8, 80, 17.5, 90, 0.98, None, 95),
    ]

    header, rows = format_offer_table(offers, OfferSort.price)

    assert [header, *("".join(text for _, text in row).rstrip() for row in rows)] == [
        "ID    GPU           VRAM   $/hr ↑  Perf/$  Reliab.  Location    Down",
        "31    1 x RTX 4090  24 GB  0.310   280     0.991    Norway, NO  812 Mb/s",
        "1234  8 x H100 SXM  80 GB  17.500  90      0.980    unknown     95 Mb/s",
    ]
    assert format_offer_table(offers, OfferSort.perf_per_dollar)[0].startswith(
        "ID    GPU           VRAM   $/hr    Perf/$ ↓"
    )
    assert [[style for style, _ in row][3:6:2] for row in rows] == [
        ["class:price-low", ""],
        ["class:price-high", "class:reliability-low"],
    ]


def test_terminal_picker_style_is_valid() -> None:
    """
    Arrange: nothing.
    Act: create the terminal picker.
    Assert: prompt_toolkit accepts each color of its style.
    """
    assert TerminalOfferPicker().style.style_rules


def test_cli_run_picker_loads_the_offers_again_in_another_order(workbench: Workbench) -> None:
    """
    Arrange: a fake Vast.ai with two offers, and a picker that changes the sort to performance per dollar and selects
        the first offer of the new order.
    Act: run a command with --detach.
    Assert: the second search asks for the highest performance per dollar first with the same filters, and the
        first offer of that search is rented.
    """
    picker = FakePicker(choice=0, sort=OfferSort.perf_per_dollar)
    workbench.vast.offers.reverse()

    CliRunner().invoke(
        build_cli(workbench.vast, picker),
        ["jobs", "run", "--name", "train", "--image", "busybox", "--gpu", "RTX_4090", "--detach", "--", "true"],
        catch_exceptions=False,
    )

    first, second = [json.loads(r.content) for r in workbench.vast.requests if r.url.path == "/api/v0/bundles/"]
    assert (first["order"], second["order"]) == ([["dph_total", "asc"]], [["dlperf_per_dphtotal", "desc"]])
    assert {key: value for key, value in first.items() if key != "order"} == {
        key: value for key, value in second.items() if key != "order"
    }
    assert workbench.vast.rented_offers == [32]
