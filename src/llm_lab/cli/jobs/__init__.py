import json
import re
from dataclasses import replace
from pathlib import Path
from secrets import token_hex
from typing import Annotated, assert_never

import typer
import yaml
from pydantic import ValidationError
from pydantic.json_schema import GenerateJsonSchema

from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.cli.jobs.deps import JobAccessStoreDep, JobOrchestratorDep, OfferPickerDep
from llm_lab.cli.yaml_files import reading_yaml_file
from llm_lab.errors import CommandError
from llm_lab.jobs.access import build_ssh_config
from llm_lab.jobs.protocol import Absent, Active, Completed, Halted, JobSpec, Offer, OfferQuery, OfferSort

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


def parse_environment_pair(pair: str) -> tuple[str, str]:
    match pair.partition("="):
        case (name, "=", value) if name:
            return name, value
        case _:
            raise CommandError(f"--env {pair!r} is not NAME=VALUE.")


def build_run_spec(
    name: str, image: str, command: list[str], timeout: str | None, env: list[str], secret: list[str], disk_gb: float
) -> JobSpec:
    match timeout:
        case None:
            limited = command
        case str() if re.fullmatch(r"\d+(\.\d+)?[smhd]?", timeout):
            limited = ["timeout", timeout, *command]
        case str():
            raise CommandError(f"--timeout {timeout!r} is not a duration such as 90, 90m, 2h or 1d.")
        case _:
            assert_never(timeout)
    try:
        return JobSpec.model_validate(
            {
                "name": name,
                "image": image,
                "command": limited,
                "environment": dict(parse_environment_pair(pair) for pair in env),
                "secret_environment": {variable: {"env": variable} for variable in secret},
                "disk_gb": disk_gb,
            }
        )
    except ValidationError as error:
        problems = [f"  {'.'.join(str(part) for part in item['loc'])}: {item['msg']}" for item in error.errors()]
        raise CommandError("\n".join(["The options do not make a valid job:", *problems])) from error


type EnvironmentOption = Annotated[
    list[str],
    typer.Option(
        "--env",
        help="Environment variable NAME=VALUE of the instance. Repeat for more.",
        default_factory=list,
        show_default=False,
    ),
]
type SecretOption = Annotated[
    list[str],
    typer.Option(
        "--secret",
        help="Name of a local environment variable whose value the instance gets under the same name. Repeat for more.",
        default_factory=list,
        show_default=False,
    ),
]
type RunNameOption = Annotated[
    str,
    typer.Option(
        "--name",
        help="Job name for status, ssh-config and destroy. The default is run- and 8 random hex digits.",
        default_factory=lambda: f"run-{token_hex(4)}",
    ),
]


@app.command(
    "run",
    help="Select a Vast.ai offer with a GPU from a list, run a command on it, show its log, destroy the instance and "
    "exit with the exit code of the command. Put the command after `--`.",
    no_args_is_help=True,
)
def run_job(
    command: Annotated[list[str], typer.Argument(help="Command and its arguments.")],
    orchestrator: JobOrchestratorDep,
    picker: OfferPickerDep,
    *,
    image: Annotated[str, typer.Option("--image", help="Docker image that runs the command.")],
    name: RunNameOption,
    env: EnvironmentOption,
    secret: SecretOption,
    gpu: Annotated[
        str | None,
        typer.Option(
            "--gpu",
            help="GPU model as Vast.ai names it, such as RTX_4090, L40S or H100_SXM. Separate models with commas to "
            "accept any of them. The matching offers show in a list to select from.",
        ),
    ] = None,
    gpus: Annotated[int, typer.Option("--gpus", min=1, help="Number of GPUs.")] = 1,
    offer: Annotated[
        int | None, typer.Option("--offer", help="Vast.ai offer ID. Use it instead of --gpu, without the list.")
    ] = None,
    best: Annotated[
        bool, typer.Option("--best", help="Rent the first offer of the list, the lowest price, without the list.")
    ] = False,
    limit: Annotated[int, typer.Option("--limit", min=1, help="Number of offers in the list.")] = 20,
    disk: Annotated[float, typer.Option("--disk", min=1, help="Disk size in GB.")] = 40,
    timeout: Annotated[
        str | None,
        typer.Option(
            "--timeout",
            help="Maximum run time of the command, as the `timeout` program reads it: 90 (seconds), 90m, 2h or 1d. "
            "The instance stops the command at the limit.",
        ),
    ] = None,
    min_reliability: Annotated[
        float, typer.Option("--min-reliability", min=0, max=1, help="Lowest reliability score of the host.")
    ] = 0.98,
    min_cuda: Annotated[
        float, typer.Option("--min-cuda", help="Oldest CUDA version that the driver must support.")
    ] = 13,
    detach: Annotated[
        bool, typer.Option("--detach", help="Print the instance ID and return. The instance stays up.")
    ] = False,
    keep: Annotated[
        bool, typer.Option("--keep", help="Keep the instance after the command ends. It costs money until destroy.")
    ] = False,
) -> None:
    spec = build_run_spec(name, image, command, timeout, env, secret, disk)
    match gpu, offer:
        case str(), None:
            gpu_names = tuple(name.strip() for name in gpu.split(",") if name.strip())
            if not gpu_names:
                raise CommandError("--gpu names no GPU model.")
            query = OfferQuery(gpu_names, gpus, disk, min_reliability, min_cuda, limit, OfferSort.price)
            offers = orchestrator.find_offers(query)
            match (
                offers[0]
                if best
                else picker.pick(offers, lambda sort: orchestrator.find_offers(replace(query, sort=sort)))
            ):
                case None:
                    raise CommandError("No offer selected. Nothing was rented.")
                case Offer(offer_id=offer_id):
                    pass
                case _ as selected:
                    assert_never(selected)
        case None, int():
            offer_id = offer
        case _:
            raise CommandError("Give exactly one of --gpu and --offer.")
    instance_id = orchestrator.submit(spec, offer_id)
    if detach:
        typer.echo(instance_id)
        return
    typer.echo(f"Job {name} runs on instance {instance_id} from offer {offer_id}.", err=True)
    try:
        observation = orchestrator.follow(name, typer.echo)
    except KeyboardInterrupt:
        orchestrator.destroy(name)
        typer.echo(f"Stopped. Destroyed instance {instance_id}.", err=True)
        raise
    except CommandError:
        # A failed read of Vast.ai does not end the command on the instance, so the instance stays.
        typer.echo(
            f"Instance {instance_id} still runs. Run `llm-lab jobs status {name}` and `llm-lab jobs destroy {name}`.",
            err=True,
        )
        raise
    if keep:
        typer.echo(f"Kept instance {instance_id}. Run `llm-lab jobs destroy {name}` when you are done.", err=True)
    else:
        orchestrator.destroy(name)
        typer.echo(f"Destroyed instance {instance_id}.", err=True)
    match observation:
        case Completed(exit_code=exit_code):
            raise typer.Exit(exit_code)
        case Halted(instance_state=instance_state):
            raise CommandError(f"Instance {instance_id} stopped with state {instance_state} before the command ended.")
        case _:
            assert_never(observation)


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
