from typing import Annotated, assert_never

import typer

from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.cli.hf.deps import HfJobRunnerDep
from llm_lab.cli.jobs import JobNameArgument, ManifestArgument, load_job_spec
from llm_lab.jobs.hf import HfJob

app = DependentTyper(name="hf", no_args_is_help=True, help="Run jobs on Hugging Face Jobs.")

type FlavorOption = Annotated[
    str,
    typer.Option(
        "--flavor",
        help="Hardware flavor, such as cpu-basic, t4-small, l4x1, a10g-small, l40sx1, a100-large or h200. "
        "Run `hf jobs hardware` for the list and the prices.",
    ),
]
type TimeoutOption = Annotated[
    str | None,
    typer.Option(
        "--timeout",
        help="Maximum run time, in seconds or with a unit: 90m, 2h, 1d. Without a value, HF Jobs stops the job "
        "after 30 minutes.",
    ),
]


@app.command("submit", help="Start a job on HF Jobs. The disk_gb of the manifest has no effect there.")
def submit_job(
    manifest: ManifestArgument, runner: HfJobRunnerDep, *, flavor: FlavorOption, timeout: TimeoutOption = None
) -> None:
    typer.echo(runner.submit(load_job_spec(manifest), flavor, timeout))


@app.command("status", help="Show the stage of the newest HF job of a job name.")
def show_job_status(name: JobNameArgument, runner: HfJobRunnerDep) -> None:
    match runner.observe(name):
        case None:
            typer.echo("absent")
        case HfJob(job_id=job_id, stage=stage, message=None):
            typer.echo(f"{stage.lower()} job={job_id}")
        case HfJob(job_id=job_id, stage=stage, message=message):
            typer.echo(f"{stage.lower()} job={job_id} message={message}")
        case _ as job:
            assert_never(job)


@app.command("logs", help="Print the log of the newest HF job of a job name.")
def print_job_logs(
    name: JobNameArgument,
    runner: HfJobRunnerDep,
    *,
    follow: Annotated[bool, typer.Option("--follow", help="Keep printing until the job ends.")] = False,
) -> None:
    for line in runner.stream_logs(name, follow=follow):
        typer.echo(line)


@app.command("cancel", help="Cancel each active HF job of a job name.")
def cancel_job(name: JobNameArgument, runner: HfJobRunnerDep) -> None:
    match runner.cancel(name):
        case []:
            typer.echo(f"Job {name} has no active HF job.", err=True)
        case job_ids:
            typer.echo(f"Canceled the HF jobs of job {name}: {', '.join(job_ids)}.", err=True)
