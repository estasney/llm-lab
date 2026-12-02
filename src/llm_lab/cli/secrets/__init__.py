from typing import Annotated, Literal, assert_never

import keyring
import typer
from keyring.errors import NoKeyringError

from llm_lab.cli.dependent_typer import DependentTyper
from llm_lab.errors import CommandError
from llm_lab.keyring_settings import KeyringEntry, read_keyring_entry
from llm_lab.settings import Settings

app = DependentTyper(name="secrets", no_args_is_help=True, help="Manage the keyring secret of llm-lab.")


@app.command("set", help="Save the Vast.ai API key in the keyring.")
def set_secret(
    name: Annotated[
        Literal["VAST_API_KEY"],
        typer.Argument(help="Secret name. VAST_API_KEY is the only secret that llm-lab keeps in the keyring."),
    ],
    value: Annotated[
        str,
        typer.Option(
            prompt="Secret value",
            hide_input=True,
            confirmation_prompt=True,
            help="Secret value.",
        ),
    ],
) -> None:
    match read_keyring_entry(Settings.model_fields["vast_api_key"], "vast_api_key"):
        case KeyringEntry() as entry:
            pass
        case None:
            raise TypeError("the Settings field 'vast_api_key' has no KeyringEntry annotation")
        case _ as entry:
            assert_never(entry)
    try:
        keyring.set_password(entry.service, entry.username, value)
    except NoKeyringError as error:
        raise CommandError(
            f"This computer has no keyring backend. Set the environment variable LLM_LAB_{name} instead."
        ) from error
    typer.echo(f"Saved {name}.", err=True)
