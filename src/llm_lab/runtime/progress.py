import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta

from llm_lab.runtime.settings import RuntimeSettings


@dataclass(frozen=True)
class ProgressSnapshot:
    label: str
    total: int
    accepted: int
    rejected: int
    elapsed_seconds: float


def describe_progress(snapshot: ProgressSnapshot) -> str:
    finished = snapshot.accepted + snapshot.rejected
    percent = 100 * finished / snapshot.total if snapshot.total else 100.0
    parts = [
        f"{snapshot.label}: {finished}/{snapshot.total} rows ({percent:.0f}%)",
        f"{snapshot.accepted} accepted",
        f"{snapshot.rejected} rejected",
        f"elapsed {timedelta(seconds=round(snapshot.elapsed_seconds))}",
    ]
    if 0 < finished < snapshot.total and snapshot.elapsed_seconds > 0:
        rate = finished / snapshot.elapsed_seconds
        remaining_seconds = (snapshot.total - finished) / rate
        parts.extend([f"{rate:.2f} rows/s", f"about {timedelta(seconds=round(remaining_seconds))} left"])
    return ", ".join(parts)


class ProgressTracker:
    def __init__(self, label: str, total: int, read_clock: Callable[[], float]) -> None:
        if total < 0:
            raise ValueError(f"expected a total of zero or more rows, got {total}")
        self.label = label
        self.total = total
        self.read_clock = read_clock
        self.started_at = read_clock()
        self.accepted = 0
        self.rejected = 0

    def record_accepted(self, count: int = 1) -> None:
        self.accepted += count

    def record_rejected(self, count: int = 1) -> None:
        self.rejected += count

    def snapshot(self) -> ProgressSnapshot:
        return ProgressSnapshot(
            label=self.label,
            total=self.total,
            accepted=self.accepted,
            rejected=self.rejected,
            elapsed_seconds=self.read_clock() - self.started_at,
        )


class ProgressReporter:
    def __init__(self, settings: RuntimeSettings, read_clock: Callable[[], float]) -> None:
        self.settings = settings
        self.read_clock = read_clock

    @asynccontextmanager
    async def track(self, label: str, total: int) -> AsyncGenerator[ProgressTracker]:
        logger = logging.getLogger(__name__)
        tracker = ProgressTracker(label, total, self.read_clock)
        stopped = asyncio.Event()
        logger.info("%s: started %d rows", label, total)
        reporting = asyncio.create_task(self.report_until_stopped(tracker, stopped, logger))
        try:
            yield tracker
        finally:
            stopped.set()
            await reporting
            logger.info("%s", describe_progress(tracker.snapshot()))

    async def report_until_stopped(
        self, tracker: ProgressTracker, stopped: asyncio.Event, logger: logging.Logger
    ) -> None:
        while True:
            try:
                await asyncio.wait_for(stopped.wait(), timeout=self.settings.progress_interval_seconds)
            except TimeoutError:
                logger.info("%s", describe_progress(tracker.snapshot()))
            else:
                return
