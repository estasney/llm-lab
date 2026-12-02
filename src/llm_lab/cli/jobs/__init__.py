import json
from pathlib import Path
from typing import Annotated, assert_never

import typer
import yaml
from pydantic.json_schema import GenerateJsonSchema

from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.cli.jobs.deps import JobAccessStoreDep, JobOrchestratorDep
from llm_lab.cli.yaml_files import reading_yaml_file
from llm_lab.jobs.access import build_ssh_config
from llm_lab.jobs.protocol import Absent, Active, Completed, Halted, JobSpec

app = DependentTyper(name="jobs", no_args_is_help=True, help="Run jobs on Vast.ai.")


def prompt_for_manifest() -> Path:
    return typer.prompt("Manifest file", type=Path, err=True)


def prompt_for_job_name() -> str:
    return typer.prompt("Job name", type=str, err=True)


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
        return JobSpec.model_validate(yaml.safe_load(manifest.read_text()))


type OfferOption = Annotated[
    int,
    typer.Option(
        "--offer",
        help="ID of the Vast.ai offer to rent. Find one with `vastai search offers`.",
    ),
]


@app.command("submit", help="Start a job on a Vast.ai offer.")
def submit_job(manifest: ManifestArgument, orchestrator: JobOrchestratorDep, *, offer: OfferOption) -> None:
    spec = load_job_spec(manifest)
    instance_id = orchestrator.submit(spec, offer)
    typer.echo(instance_id)


@app.command("schema", help="Print the JSON schema of job manifest files.")
def print_manifest_schema() -> None:
    schema = {"$schema": GenerateJsonSchema.schema_dialect, **JobSpec.model_json_schema()}
    typer.echo(json.dumps(schema, indent=2))


@app.command("status", help="Show what Vast.ai reports for the instance of a job.")
def show_job_status(name: JobNameArgument, orchestrator: JobOrchestratorDep) -> None:
    match orchestrator.observe(name):
        case Absent():
            typer.echo("absent")
        case Active(instance_id=instance_id):
            typer.echo(f"running instance={instance_id}")
        case Completed(instance_id=instance_id, exit_code=exit_code):
            typer.echo(f"finished instance={instance_id} exit_code={exit_code}")
        case Halted(instance_id=instance_id, instance_state=instance_state):
            typer.echo(f"halted instance={instance_id} state={instance_state}")
        case _ as observation:
            assert_never(observation)


@app.command("destroy", help="Destroy the instances of a job and remove its SSH keys.")
def destroy_job(name: JobNameArgument, orchestrator: JobOrchestratorDep) -> None:
    match orchestrator.destroy(name):
        case []:
            typer.echo(f"Job {name} has no instance.", err=True)
        case instance_ids:
            typer.echo(f"Destroyed the instances of job {name}: {', '.join(map(str, instance_ids))}.", err=True)


@app.command("ssh-config", help="Print an SSH config block for the instance of a job.")
def print_ssh_config(name: JobNameArgument, orchestrator: JobOrchestratorDep, access: JobAccessStoreDep) -> None:
    key_directory = access.find_key_directory(name)
    typer.echo(build_ssh_config(name, orchestrator.find_ssh_endpoint(name), key_directory))
