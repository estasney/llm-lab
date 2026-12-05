import shlex
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol, assert_never

from huggingface_hub import JobInfo
from huggingface_hub.errors import HfHubHTTPError
from pydantic import SecretStr

from llm_lab.errors import CommandError
from llm_lab.jobs.orchestrator import SecretReader, read_job_secrets
from llm_lab.jobs.protocol import JobSpec
from llm_lab.settings import Settings


class HfJobsApi(Protocol):
    """The part of `huggingface_hub.HfApi` that runs and finds jobs."""

    def run_job(
        self,
        *,
        image: str,
        command: list[str],
        env: dict[str, str] | None,
        secrets: dict[str, str] | None,
        flavor: str | None,
        timeout: str | None,
        labels: dict[str, str] | None,
        namespace: str | None,
    ) -> JobInfo: ...

    def list_jobs(self, *, labels: dict[str, str] | None, namespace: str | None) -> Iterable[JobInfo]: ...

    def fetch_job_logs(self, *, job_id: str, namespace: str | None, follow: bool) -> Iterable[str]: ...

    def cancel_job(self, *, job_id: str, namespace: str | None) -> None: ...


@dataclass(frozen=True)
class HfJobRequest:
    image: str
    command: list[str]
    env: dict[str, str]
    secrets: dict[str, str]
    labels: dict[str, str]


@dataclass(frozen=True)
class HfJob:
    job_id: str
    stage: str
    message: str | None
    created_at: datetime

    @property
    def active(self) -> bool:
        return self.stage in {"SCHEDULING", "RUNNING"}


def label_hf_job(job_name: str) -> dict[str, str]:
    return {"llm-lab-job": job_name}


def build_hf_command(spec: JobSpec) -> list[str]:
    # HF Jobs runs one command and ends the job when it exits. An after_command runs in the same shell, and the shell
    # exits with the code of the command, so that the stage of the job reports the command and not the after_command.
    match spec.command:
        case None:
            raise CommandError(
                f"Job {spec.name} has no command. HF Jobs ends a job when its command exits, so the manifest needs one."
            )
        case tuple() as command:
            pass
        case _:
            assert_never(spec.command)
    match spec.after_command:
        case None:
            return list(command)
        case tuple() as after_command:
            script = "; ".join(
                [
                    shlex.join(command),
                    "exit_code=$?",
                    f'LLM_LAB_JOB_EXIT_CODE="$exit_code" {shlex.join(after_command)}',
                    'exit "$exit_code"',
                ]
            )
            return ["sh", "-c", script]
        case _:
            assert_never(spec.after_command)


def build_hf_job_request(spec: JobSpec, secrets: Mapping[str, SecretStr]) -> HfJobRequest:
    return HfJobRequest(
        image=spec.image,
        command=build_hf_command(spec),
        env=dict(spec.environment),
        secrets={name: secret.get_secret_value() for name, secret in secrets.items()},
        labels=label_hf_job(spec.name),
    )


def parse_hf_job(info: JobInfo) -> HfJob:
    if info.created_at is None:
        raise CommandError(f"Hugging Face returned job {info.id} without a creation time.")
    return HfJob(job_id=info.id, stage=str(info.status.stage), message=info.status.message, created_at=info.created_at)


def select_reported_job(name: str, jobs: Sequence[HfJob]) -> HfJob | None:
    # Hugging Face keeps finished jobs. A job name has at most one active job, so status reports it, or else the
    # newest finished job.
    match [job for job in jobs if job.active]:
        case []:
            return max(jobs, key=lambda job: job.created_at, default=None)
        case [job]:
            return job
        case active:
            raise CommandError(
                f"Job {name} has more than one active HF job. Job IDs: {', '.join(job.job_id for job in active)}. "
                f"Run `llm-lab hf cancel {name}` to cancel them."
            )


@contextmanager
def reporting_hub_errors() -> Generator[None]:
    try:
        yield
    except HfHubHTTPError as error:
        raise CommandError(f"Hugging Face returned an error: {error}") from error


class HfJobRunner:
    def __init__(self, settings: Settings, api: HfJobsApi, secret_reader: SecretReader) -> None:
        self.namespace = settings.hf_namespace
        self.api = api
        self.secret_reader = secret_reader

    def submit(self, spec: JobSpec, flavor: str, timeout: str | None) -> str:
        request = build_hf_job_request(spec, read_job_secrets(spec, self.secret_reader))
        match [job for job in self.find_jobs(spec.name) if job.active]:
            case []:
                pass
            case active:
                raise CommandError(
                    f"Job {spec.name} is active on HF Jobs. Job IDs: {', '.join(job.job_id for job in active)}. "
                    f"Run `llm-lab hf cancel {spec.name}` before you submit it again."
                )
        with reporting_hub_errors():
            info = self.api.run_job(
                image=request.image,
                command=request.command,
                env=request.env,
                secrets=request.secrets,
                flavor=flavor,
                timeout=timeout,
                labels=request.labels,
                namespace=self.namespace,
            )
        return info.id

    def observe(self, name: str) -> HfJob | None:
        return select_reported_job(name, self.find_jobs(name))

    def stream_logs(self, name: str, *, follow: bool) -> Iterator[str]:
        match self.observe(name):
            case None:
                raise CommandError(f"Job {name} has no HF job.")
            case HfJob(job_id=job_id):
                pass
            case _ as job:
                assert_never(job)
        with reporting_hub_errors():
            yield from self.api.fetch_job_logs(job_id=job_id, namespace=self.namespace, follow=follow)

    def cancel(self, name: str) -> list[str]:
        active = [job.job_id for job in self.find_jobs(name) if job.active]
        with reporting_hub_errors():
            for job_id in active:
                self.api.cancel_job(job_id=job_id, namespace=self.namespace)
        return active

    def find_jobs(self, name: str) -> list[HfJob]:
        with reporting_hub_errors():
            return [
                parse_hf_job(info) for info in self.api.list_jobs(labels=label_hf_job(name), namespace=self.namespace)
            ]
