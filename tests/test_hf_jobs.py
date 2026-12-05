import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import keyring
import pytest
import typer
from huggingface_hub import JobInfo, JobStatus
from typer.testing import CliRunner

from llm_lab.cli import app
from llm_lab.cli.hf.deps import get_hf_jobs_api
from llm_lab.jobs.hf import build_hf_command
from llm_lab.jobs.protocol import JobSpec
from llm_lab.settings import get_settings
from tests.test_jobs import MemoryKeyring


@dataclass
class FakeHub:
    jobs: list[JobInfo] = field(default_factory=list)
    runs: list[dict[str, object]] = field(default_factory=list)
    canceled: list[str] = field(default_factory=list)
    namespaces: list[str | None] = field(default_factory=list)
    log_lines: list[str] = field(default_factory=lambda: ["step 1", "step 2"])

    def add_job(self, job_id: str, stage: str, labels: dict[str, str], age_minutes: int) -> JobInfo:
        info = JobInfo(
            id=job_id,
            created_at=(datetime(2026, 12, 5, 12, tzinfo=UTC) - timedelta(minutes=age_minutes)).strftime(
                "%Y-%m-%dT%H:%M:%S.000Z"
            ),
            labels=labels,
            status={"stage": stage, "message": None},
            owner={"id": "1", "name": "my-org", "type": "org"},
            endpoint="https://huggingface.test",
        )
        self.jobs.append(info)
        return info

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
    ) -> JobInfo:
        self.namespaces.append(namespace)
        self.runs.append(
            {
                "image": image,
                "command": command,
                "env": env,
                "secrets": secrets,
                "flavor": flavor,
                "timeout": timeout,
                "labels": labels,
            }
        )
        return self.add_job(f"job-{len(self.runs)}", "RUNNING", labels or {}, 0)

    def list_jobs(self, *, labels: dict[str, str] | None, namespace: str | None) -> Iterable[JobInfo]:
        self.namespaces.append(namespace)
        return [job for job in self.jobs if (labels or {}).items() <= (job.labels or {}).items()]

    def fetch_job_logs(self, *, job_id: str, namespace: str | None, follow: bool) -> Iterable[str]:
        self.namespaces.append(namespace)
        return [f"{job_id} {line}" for line in self.log_lines]

    def cancel_job(self, *, job_id: str, namespace: str | None) -> None:
        self.namespaces.append(namespace)
        self.canceled.append(job_id)
        for job in self.jobs:
            if job.id == job_id:
                job.status = JobStatus(stage="CANCELED", message=None, expose_urls=None, ssh_url=None)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeHub]:
    previous_keyring = keyring.get_keyring()
    keyring.set_keyring(MemoryKeyring())
    monkeypatch.setenv("LLM_LAB_HF_NAMESPACE", "my-org")
    get_settings.cache_clear()
    yield FakeHub()
    get_settings.cache_clear()
    keyring.set_keyring(previous_keyring)


def build_cli(hub: FakeHub) -> typer.Typer:
    return app.with_dependency_overrides({get_hf_jobs_api: lambda: hub})


def invoke(cli: typer.Typer, *arguments: str) -> tuple[int, str, str]:
    result = CliRunner().invoke(cli, ["hf", *arguments], catch_exceptions=False)
    return result.exit_code, result.stdout, result.stderr


def test_cli_runs_a_manifest_on_hf_jobs_and_reports_status_logs_and_cancel(tmp_path: Path, hub: FakeHub) -> None:
    """
    Arrange: a manifest with a command, an environment variable and a keyring secret, and a keyring with that entry.
    Act: submit it two times, then run status, logs, cancel and status.
    Assert: the first submit prints the job ID and sends the image, the command, the environment, the secret, the
        flavor, the timeout and the label of the job name to the namespace of the settings; the second submit fails
        and names the cancel command; status, logs and cancel report the job; and the last status shows the cancel.
    """
    manifest = tmp_path / "job.yaml"
    manifest.write_text(
        "name: train\nimage: ghcr.io/example/train:1\ncommand: [python, train.py, --note, two words]\ndisk_gb: 40\n"
        "environment: {SEED: '1'}\n"
        "secret_environment:\n"
        "  HF_TOKEN:\n"
        "    keyring: {service: huggingface, username: token}\n"
    )
    keyring.set_password("huggingface", "token", "hf-secret-value")
    cli = build_cli(hub)

    assert invoke(cli, "submit", str(manifest), "--flavor", "a10g-small", "--timeout", "2h") == (0, "job-1\n", "")
    assert hub.runs == [
        {
            "image": "ghcr.io/example/train:1",
            "command": ["python", "train.py", "--note", "two words"],
            "env": {"SEED": "1"},
            "secrets": {"HF_TOKEN": "hf-secret-value"},
            "flavor": "a10g-small",
            "timeout": "2h",
            "labels": {"llm-lab-job": "train"},
        }
    ]
    assert invoke(cli, "submit", str(manifest), "--flavor", "a10g-small") == (
        1,
        "",
        "Error: Job train is active on HF Jobs. Job IDs: job-1. Run `llm-lab hf cancel train` before you submit it "
        "again.\n",
    )
    assert invoke(cli, "status", "train") == (0, "running job=job-1\n", "")
    assert invoke(cli, "logs", "train") == (0, "job-1 step 1\njob-1 step 2\n", "")
    assert invoke(cli, "cancel", "train") == (0, "", "Canceled the HF jobs of job train: job-1.\n")
    assert invoke(cli, "status", "train") == (0, "canceled job=job-1\n", "")
    assert len(hub.runs) == 1
    assert set(hub.namespaces) == {"my-org"}


def test_status_reports_the_active_job_or_else_the_newest_finished_job(hub: FakeHub) -> None:
    """
    Arrange: a job name with an old error job and a newer completed job, and an unrelated job.
    Act: run status, then add an older running job and run status again; run status for an unknown name.
    Assert: status first reports the newest finished job, then the running job, and absent for the unknown name.
    """
    hub.add_job("old", "ERROR", {"llm-lab-job": "train"}, 60)
    hub.add_job("new", "COMPLETED", {"llm-lab-job": "train"}, 10)
    hub.add_job("other", "RUNNING", {"llm-lab-job": "eval"}, 1)
    cli = build_cli(hub)

    assert invoke(cli, "status", "train") == (0, "completed job=new\n", "")
    hub.add_job("live", "RUNNING", {"llm-lab-job": "train"}, 90)
    assert invoke(cli, "status", "train") == (0, "running job=live\n", "")
    assert invoke(cli, "status", "absent-job") == (0, "absent\n", "")


def test_submit_rejects_a_manifest_without_a_command_and_sends_no_job(tmp_path: Path, hub: FakeHub) -> None:
    """
    Arrange: a manifest without a command.
    Act: submit it.
    Assert: the CLI exits with code 1, names the missing command, and runs no job.
    """
    manifest = tmp_path / "job.yaml"
    manifest.write_text("name: shell\nimage: ghcr.io/example/train:1\ndisk_gb: 40\n")

    assert invoke(build_cli(hub), "submit", str(manifest), "--flavor", "t4-small") == (
        1,
        "",
        "Error: Job shell has no command. HF Jobs ends a job when its command exits, so the manifest needs one.\n",
    )
    assert hub.runs == []


@pytest.mark.parametrize("exit_code", [0, 7])
def test_after_command_gets_the_exit_code_and_the_job_exits_with_the_code_of_the_command(
    tmp_path: Path, exit_code: int
) -> None:
    """
    Arrange: a job spec whose command exits with a code and whose after_command records LLM_LAB_JOB_EXIT_CODE and
        then fails.
    Act: run the HF command of the spec with sh.
    Assert: the after_command saw the exit code of the command, and the shell exits with that code.
    """
    record = tmp_path / "record"
    spec = JobSpec(
        name="train",
        image="ghcr.io/example/train:1",
        command=("sh", "-c", f"exit {exit_code}"),
        after_command=("sh", "-c", f'echo "$LLM_LAB_JOB_EXIT_CODE" > {record}; exit 3'),
        disk_gb=40,
    )

    completed = subprocess.run(build_hf_command(spec), check=False)

    assert completed.returncode == exit_code
    assert record.read_text() == f"{exit_code}\n"
