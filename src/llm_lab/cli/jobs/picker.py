import sys
from collections.abc import Callable, Sequence
from typing import Protocol, assert_never

from prompt_toolkit.application import Application
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout import FormattedTextControl, Layout, Window
from prompt_toolkit.styles import Style

from llm_lab.errors import CommandError
from llm_lab.jobs.protocol import Offer, OfferSort


class OfferPicker(Protocol):
    def pick(self, offers: Sequence[Offer], load: Callable[[OfferSort], Sequence[Offer]]) -> Offer | None:
        """The offer that the user selects, or None when the user cancels. The offers come in price order, and
        `load` finds the offers in another order."""
        ...


type StyledText = list[tuple[str, str]]


def format_offer_table(offers: Sequence[Offer], sort: OfferSort) -> tuple[str, list[StyledText]]:
    """A header and one aligned row for each offer. Each cell of a row carries the style class of its color, and an
    arrow in the header marks the column of the sort."""
    match sort:
        case OfferSort.price:
            sorted_name, arrow = "$/hr", "↑"
        case OfferSort.perf_per_dollar:
            sorted_name, arrow = "Perf/$", "↓"
        case OfferSort.reliability:
            sorted_name, arrow = "Reliab.", "↓"
        case OfferSort.download:
            sorted_name, arrow = "Down", "↓"
        case _:
            assert_never(sort)
    names = ["ID", "GPU", "VRAM", "$/hr", "Perf/$", "Reliab.", "Location", "Down"]
    columns = [f"{name} {arrow}" if name == sorted_name else name for name in names]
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
            ("", f"{offer.perf_per_dollar:.0f}"),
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
    """Shows the offers as a list in the terminal. Arrow keys move, Enter selects, Ctrl+C or Escape cancels."""

    def __init__(self) -> None:
        # The selected row takes its background from the first rule, and each cell keeps its own color.
        self.style = Style(
            [
                ("row-selected", "bg:#264f78 bold"),
                ("qmark", "fg:ansicyan bold"),
                ("title", "bold"),
                ("hint", "fg:ansibrightblack"),
                ("header", "fg:ansibrightblack"),
                ("pointer", "fg:ansicyan bold"),
                ("gpu", "bold"),
                ("price-low", "fg:ansigreen"),
                ("price-high", "fg:ansiyellow"),
                ("reliability-low", "fg:ansired"),
            ]
        )

    def pick(self, offers: Sequence[Offer], load: Callable[[OfferSort], Sequence[Offer]]) -> Offer | None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise CommandError("No terminal to select an offer in. Pass --offer <ID> or --best.")
        sorts = list(OfferSort)
        sort = OfferSort.price
        shown = offers
        header, rows = format_offer_table(shown, sort)
        pointed = 0

        def render() -> StyleAndTextTuples:
            fragments: StyleAndTextTuples = [
                ("class:qmark", "? "),
                ("class:title", "Pick offer  "),
                ("class:hint", "s: sort\n"),
                ("class:header", f"   {header}\n"),
            ]
            for position, row in enumerate(rows):
                row_style = "class:row-selected " if position == pointed else ""
                fragments.append((f"{row_style}class:pointer", " ❯ " if position == pointed else "   "))
                fragments.extend((f"{row_style}{style}", text) for style, text in row)
                fragments.append(("", "\n"))
            return fragments[:-1]

        bindings = KeyBindings()

        @bindings.add("up")
        def move_up(event: KeyPressEvent) -> None:
            nonlocal pointed
            pointed = (pointed - 1) % max(len(rows), 1)

        @bindings.add("down")
        def move_down(event: KeyPressEvent) -> None:
            nonlocal pointed
            pointed = (pointed + 1) % max(len(rows), 1)

        @bindings.add("s")
        def change_sort(event: KeyPressEvent) -> None:
            nonlocal sort, shown, header, rows, pointed
            sort = sorts[(sorts.index(sort) + 1) % len(sorts)]
            shown = load(sort)
            header, rows = format_offer_table(shown, sort)
            pointed = 0

        @bindings.add("enter")
        def select(event: KeyPressEvent) -> None:
            if rows:
                event.app.exit(result=pointed)

        @bindings.add("c-c")
        @bindings.add("escape")
        def cancel(event: KeyPressEvent) -> None:
            event.app.exit(result=None)

        application: Application[int | None] = Application(
            layout=Layout(Window(FormattedTextControl(render, show_cursor=False))),
            key_bindings=bindings,
            style=self.style,
            erase_when_done=True,
        )
        match application.run():
            case None:
                return None
            case int() as selected:
                return shown[selected]
            case _ as selected:
                assert_never(selected)
