import sys
from collections.abc import Sequence
from typing import Protocol

import questionary

from llm_lab.errors import CommandError
from llm_lab.jobs.protocol import Offer


class OfferPicker(Protocol):
    def pick(self, offers: Sequence[Offer]) -> Offer | None:
        """The offer that the user selects, or None when the user cancels."""
        ...


def format_offer_table(offers: Sequence[Offer]) -> tuple[str, list[str]]:
    """A header and one aligned row for each offer."""
    columns = ["ID", "GPU", "VRAM", "$/hr", "Reliab.", "Location", "Down"]
    cells = [
        [
            str(offer.offer_id),
            f"{offer.num_gpus} x {offer.gpu_name}",
            f"{offer.gpu_ram_gb:.0f} GB",
            f"{offer.dph_total:.3f}",
            f"{offer.reliability:.3f}",
            offer.geolocation or "unknown",
            f"{offer.inet_down_mbps:.0f} Mb/s",
        ]
        for offer in offers
    ]
    widths = [max(len(row[index]) for row in [columns, *cells]) for index in range(len(columns))]
    header, *rows = [
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
        for row in [columns, *cells]
    ]
    return header, rows


class TerminalOfferPicker:
    """Shows the offers as a list in the terminal. Arrow keys move, Enter selects, Ctrl+C cancels."""

    def pick(self, offers: Sequence[Offer]) -> Offer | None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise CommandError("No terminal to select an offer in. Pass --offer <ID> or --cheapest.")
        header, rows = format_offer_table(offers)
        choices = [questionary.Choice(title=row, value=index) for index, row in enumerate(rows)]
        selected: int | None = questionary.select(
            f"Select an offer, the lowest price first.\n    {header}",
            choices=choices,
            instruction="(arrow keys, Enter)",
        ).ask()
        return None if selected is None else offers[selected]
