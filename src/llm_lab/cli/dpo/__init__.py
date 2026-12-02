import json

import typer
from pydantic.json_schema import GenerateJsonSchema

from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.runtime.training.dpo.experiment import DpoExperiment

app = DependentTyper(name="dpo", no_args_is_help=True, help="Work with DPO experiment files.")


@app.command("schema", help="Print the JSON schema of DPO experiment files.")
def print_experiment_schema() -> None:
    schema = {"$schema": GenerateJsonSchema.schema_dialect, **DpoExperiment.model_json_schema()}
    typer.echo(json.dumps(schema, indent=2))
