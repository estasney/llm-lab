import json
import os
from datetime import UTC
from pathlib import Path
from typing import Annotated, assert_never

import typer
import yaml
from pydantic.json_schema import GenerateJsonSchema
from sqlalchemy import select

from llm_lab.cli.db.deps import DatabaseSessionDep
from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.cli.jobs.deps import JobAccessStoreDep, JobOrchestratorDep
from llm_lab.cli.yaml_files import reading_yaml_file
from llm_lab.jobs.protocol import Aborted, Failed, JobRecord, JobSpec, Pending, Running, Succeeded
from llm_lab.jobs.tables import JobTransitionRow, select_latest_transitions
from llm_lab.settings import get_settings

app = DependentTyper(name="jobs", no_args_is_help=True, help="Run jobs on Vast.ai.")


def prompt_for_manifest() -> Path:
    return typer.prompt("Manifest file", type=Path)


def prompt_for_job_name() -> str:
    return typer.prompt("Job name", type=str)


type ManifestArgument = Annotated[
    Path,
    typer.Argument(
        exists=True,
        dir_okay=False,
        help="Job manifest file.",
        default_factory=prompt_for_manifest,
    ),
]
type JobNameArgument = Annotated[
    str,
    typer.Argument(
        help="Job name.",
        default_factory=prompt_for_job_name,
    ),
]


def load_job_spec(manifest: Path) -> JobSpec:
    with reading_yaml_file(manifest, "job manifest"):
        spec = JobSpec.model_validate(yaml.safe_load(manifest.read_text()))
    match spec.project:
        case None:
            return spec
        case Path() as project:
            return spec.model_copy(update={"project": manifest.parent / project})
        case _:
            assert_never(spec.project)


def report(record: JobRecord) -> None:
    typer.echo(record.model_dump_json(indent=2))
    match record.status:
        case Pending() | Running() | Succeeded():
            pass
        case Failed() | Aborted():
            raise typer.Exit(1)
        case _:
            assert_never(record.status)


type OfferOption = Annotated[
    int,
    typer.Option(
        "--offer",
        help="ID of the Vast.ai offer to rent. Find one with `vastai search offers`.",
    ),
]


@app.command("submit", help="Start a job on a Vast.ai offer.")
def submit_job(manifest: ManifestArgument, orchestrator: JobOrchestratorDep, *, offer: OfferOption) -> None:
    report(orchestrator.submit(load_job_spec(manifest), offer))


@app.command("schema", help="Print the JSON schema of job manifest files.")
def print_manifest_schema() -> None:
    schema = {"$schema": GenerateJsonSchema.schema_dialect, **JobSpec.model_json_schema()}
    typer.echo(json.dumps(schema, indent=2))


@app.command("status", help="Refresh and show a job.")
def show_job_status(name: JobNameArgument, orchestrator: JobOrchestratorDep) -> None:
    report(orchestrator.sync(name))


@app.command("sync", help="Refresh all unfinished jobs.")
def sync_jobs(orchestrator: JobOrchestratorDep) -> None:
    for record in orchestrator.sync_all():
        typer.echo(f"{record.spec.name}\t{record.status.condition}")


@app.command("list", help="List jobs.")
def list_jobs(session: DatabaseSessionDep) -> None:
    for row in session.scalars(select_latest_transitions()):
        typer.echo(f"{row.name}\t{row.condition}")


@app.command("history", help="Show the state history of a job.")
def show_job_history(name: JobNameArgument, session: DatabaseSessionDep) -> None:
    rows = session.scalars(
        select(JobTransitionRow).where(JobTransitionRow.name == name).order_by(JobTransitionRow.sequence)
    )
    for row in rows:
        status = JobRecord.model_validate_json(row.record).status
        typer.echo(f"{row.recorded_at.replace(tzinfo=UTC).isoformat()}\t{status.model_dump_json()}")


type DownloadOption = Annotated[
    bool,
    typer.Option(
        "--download/--no-download",
        help="Download the artifacts directory of a running job before its instance is destroyed.",
    ),
]


@app.command("destroy", help="Destroy the instances of a job.")
def destroy_job(name: JobNameArgument, orchestrator: JobOrchestratorDep, *, download: DownloadOption = True) -> None:
    abandonment = orchestrator.abandon(name, download=download)
    match abandonment.downloaded_to:
        case Path() as directory:
            typer.echo(f"Downloaded the artifacts of job {name} to {directory}.", err=True)
        case None:
            pass
        case _:
            assert_never(abandonment.downloaded_to)
    report(abandonment.record)


@app.command("ssh", help="Open a shell on the instance of a running job.")
def open_job_shell(name: JobNameArgument, orchestrator: JobOrchestratorDep, access: JobAccessStoreDep) -> None:
    command = access.build_ssh_command(name, orchestrator.find_ssh_endpoint(name))
    os.execvp(command[0], command)


type RemotePortOption = Annotated[
    int,
    typer.Option(
        "--remote-port",
        min=1,
        max=65535,
        help="Port on the loopback interface of the instance. The default is the setting job_forward_remote_port.",
        default_factory=lambda: get_settings().job_forward_remote_port,
    ),
]
type LocalPortOption = Annotated[
    int,
    typer.Option(
        "--local-port",
        min=1,
        max=65535,
        help="Port on the loopback interface of this machine. The default is the setting job_forward_local_port.",
        default_factory=lambda: get_settings().job_forward_local_port,
    ),
]


@app.command("forward", help="Forward a local port through SSH to a port on the instance of a running job.")
def forward_job_port(
    name: JobNameArgument,
    orchestrator: JobOrchestratorDep,
    access: JobAccessStoreDep,
    *,
    remote_port: RemotePortOption,
    local_port: LocalPortOption,
) -> None:
    *ssh, host = access.build_ssh_command(name, orchestrator.find_ssh_endpoint(name))
    command = [
        *ssh,
        "-N",
        "-L",
        f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
        "-o",
        "ExitOnForwardFailure=yes",
        "-o",
        "ServerAliveInterval=30",
        host,
    ]
    typer.echo(
        f"Forwarding http://127.0.0.1:{local_port} to port {remote_port} of job {name}. Press Ctrl+C to stop.",
        err=True,
    )
    os.execvp(command[0], command)
