import asyncio
import logging
from dataclasses import dataclass

import pytest

from llm_lab.runtime.progress import ProgressReporter, ProgressSnapshot, describe_progress
from llm_lab.runtime.settings import RuntimeSettings


@dataclass
class ManualClock:
    now: float = 0.0

    def read(self) -> float:
        return self.now


def build_reporter(clock: ManualClock, interval_seconds: float = 3600) -> ProgressReporter:
    return ProgressReporter(RuntimeSettings(progress_interval_seconds=interval_seconds), clock.read)


def read_progress_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.name == "llm_lab.runtime.progress"]


def test_description_of_unfinished_rows_gives_the_rate_and_the_remaining_time() -> None:
    """
    Arrange: a snapshot of part-00000 with 1000 rows, 380 accepted, 20 rejected and 200 seconds elapsed.
    Act: describe the snapshot.
    Assert: the description gives 400/1000 rows (40%), the counts, the elapsed time, 2.00 rows/s and 5 minutes
        left.
    """
    snapshot = ProgressSnapshot(label="part-00000", total=1000, accepted=380, rejected=20, elapsed_seconds=200)

    actual = describe_progress(snapshot)

    expected = (
        "part-00000: 400/1000 rows (40%), 380 accepted, 20 rejected, elapsed 0:03:20, 2.00 rows/s, about 0:05:00 left"
    )
    assert actual == expected, f"Expected {expected!r}, got {actual!r}."


@pytest.mark.parametrize(
    ("snapshot", "expected"),
    [
        pytest.param(
            ProgressSnapshot(label="part-00000", total=1000, accepted=0, rejected=1000, elapsed_seconds=65),
            "part-00000: 1000/1000 rows (100%), 0 accepted, 1000 rejected, elapsed 0:01:05",
            id="all-finished",
        ),
        pytest.param(
            ProgressSnapshot(label="part-00000", total=1000, accepted=0, rejected=0, elapsed_seconds=65),
            "part-00000: 0/1000 rows (0%), 0 accepted, 0 rejected, elapsed 0:01:05",
            id="none-finished",
        ),
        pytest.param(
            ProgressSnapshot(label="part-00000", total=0, accepted=0, rejected=0, elapsed_seconds=0),
            "part-00000: 0/0 rows (100%), 0 accepted, 0 rejected, elapsed 0:00:00",
            id="no-rows",
        ),
    ],
)
def test_description_without_a_rate_leaves_out_the_estimate(snapshot: ProgressSnapshot, expected: str) -> None:
    """
    Arrange: a snapshot where all rows are finished, where no row is finished, or that has no rows.
    Act: describe the snapshot.
    Assert: the description gives the rows and the counts, and no rate and no remaining time.
    """
    actual = describe_progress(snapshot)

    assert actual == expected, f"Expected {expected!r}, got {actual!r}."


def test_track_logs_the_start_and_the_final_counts(caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: a reporter with a manual clock and an interval longer than the test.
    Act: track 3 rows of part-00000, record 2 accepted rows and 1 rejected row, and move the clock 90 seconds.
    Assert: the progress log has a start line and then a final line with 3/3 rows and the counts.
    """
    caplog.set_level(logging.INFO)
    clock = ManualClock()

    async def run() -> None:
        async with build_reporter(clock).track("part-00000", 3) as tracker:
            tracker.record_accepted(2)
            tracker.record_rejected()
            clock.now = 90

    asyncio.run(run())

    actual = read_progress_lines(caplog)
    expected = [
        "part-00000: started 3 rows",
        "part-00000: 3/3 rows (100%), 2 accepted, 1 rejected, elapsed 0:01:30",
    ]
    assert actual == expected, f"Expected {expected}, got {actual}."


def test_track_logs_progress_at_the_interval_while_rows_are_unfinished(caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: a reporter with an interval of 0.01 seconds.
    Act: track 10 rows, record 4 accepted rows, and wait 0.2 seconds in the block.
    Assert: the progress log has at least one line between the start line and the final line, and that line
        gives 4/10 rows.
    """
    caplog.set_level(logging.INFO)

    async def run() -> None:
        async with build_reporter(ManualClock(), interval_seconds=0.01).track("part-00000", 10) as tracker:
            tracker.record_accepted(4)
            await asyncio.sleep(0.2)

    asyncio.run(run())

    periodic = read_progress_lines(caplog)[1:-1]
    assert periodic, "Expected at least one progress line between the start line and the final line."
    assert all("4/10 rows" in line for line in periodic), f"Expected each line to give 4/10 rows, got {periodic}."


def test_track_logs_the_final_counts_when_the_block_raises(caplog: pytest.LogCaptureFixture) -> None:
    """
    Arrange: a reporter with a manual clock.
    Act: track 5 rows, record 1 accepted row, and raise a RuntimeError in the block.
    Assert: the RuntimeError reaches the caller, and the last progress line gives 1/5 rows.
    """
    caplog.set_level(logging.INFO)

    async def run() -> None:
        async with build_reporter(ManualClock()).track("part-00000", 5) as tracker:
            tracker.record_accepted()
            raise RuntimeError("the upload failed")

    with pytest.raises(RuntimeError, match="the upload failed"):
        asyncio.run(run())

    actual = read_progress_lines(caplog)[-1]
    expected = "part-00000: 1/5 rows (20%), 1 accepted, 0 rejected, elapsed 0:00:00"
    assert actual == expected, f"Expected {expected!r}, got {actual!r}."
