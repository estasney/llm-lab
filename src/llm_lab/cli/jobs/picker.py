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


type StyledText = list[tuple[str, str]]


def format_offer_table(offers: Sequence[Offer]) -> tuple[str, list[StyledText]]:
    """A header and one aligned row for each offer. Each cell of a row carries the style class of its color."""
    columns = ["ID", "GPU", "VRAM", "$/hr", "Reliab.", "Location", "Down"]
    lowest_price = min((offer.dph_total for offer in offers), default=0)
    cells = [
        [
            ("", str(offer.offer_id)),
            ("class:gpu", f"{offer.num_gpus} x {offer.gpu_name}"),
            ("", f"{offer.gpu_ram_gb:.0f} GB"),
            # A price within a quarter of the lowest price is green.
            (
                "class:price-low" if offer.dph_total <= lowest_price * 1.25 else "class:price-high",
                f"{offer.dph_total:.3f}",
            ),
            ("class:reliability-low" if offer.reliability < 0.99 else "", f"{offer.reliability:.3f}"),
            ("", offer.geolocation or "unknown"),
            ("", f"{offer.inet_down_mbps:.0f} Mb/s"),
        ]
        for offer in offers
    ]
    widths = [
        max(len(text) for _, text in [("", columns[index]), *(row[index] for row in cells)])
        for index in range(len(columns))
    ]
    header = "  ".join(name.ljust(width) for name, width in zip(columns, widths, strict=True)).rstrip()
    rows = [
        [(style, f"{text.ljust(width)}  ") for (style, text), width in zip(row, widths, strict=True)] for row in cells
    ]
    return header, rows


class TerminalOfferPicker:
    """Shows the offers as a list in the terminal. Arrow keys move, Enter selects, Ctrl+C cancels.

    questionary does not apply its highlighted style to a row with colored cells, so the pointer marks the row.
    """

    def __init__(self) -> None:
        self.style = questionary.Style(
            [
                ("qmark", "fg:ansicyan bold"),
                ("question", "bold"),
                ("instruction", "fg:ansibrightblack"),
                ("separator", "fg:ansibrightblack"),
                ("pointer", "fg:ansicyan bold"),
                ("selected", "fg:ansicyan bold"),
                ("answer", "fg:ansicyan bold"),
                ("gpu", "bold"),
                ("price-low", "fg:ansigreen"),
                ("price-high", "fg:ansiyellow"),
                ("reliability-low", "fg:ansired"),
            ]
        )

    def pick(self, offers: Sequence[Offer]) -> Offer | None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise CommandError("No terminal to select an offer in. Pass --offer <ID> or --best.")
        header, rows = format_offer_table(offers)
        choices: list[questionary.Choice | questionary.Separator] = [
            questionary.Separator(header),
            *(questionary.Choice(title=row, value=index) for index, row in enumerate(rows)),
        ]
        selected: int | None = questionary.select(
            "Select an offer, the lowest price first.",
            choices=choices,
            instruction="(arrow keys, Enter)",
            pointer="❯",
            style=self.style,
        ).ask()
        return None if selected is None else offers[selected]
