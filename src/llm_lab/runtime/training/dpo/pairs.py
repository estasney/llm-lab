from dataclasses import dataclass

from datasets import Dataset

from llm_lab.runtime.training.dpo.experiment import PairColumns


@dataclass(frozen=True)
class PreferencePairs:
    training: Dataset
    evaluation: Dataset


def split_pairs(records: Dataset, columns: PairColumns, evaluation_fraction: float, seed: int) -> PreferencePairs:
    trainer_names = {columns.prompt: "prompt", columns.chosen: "chosen", columns.rejected: "rejected"}
    missing = [column for column in trainer_names if column not in records.column_names]
    if missing:
        raise ValueError(f"the dataset has no columns {missing!r}, its columns are {records.column_names!r}")
    pairs = records.select_columns(list(trainer_names)).rename_columns(
        {column: name for column, name in trainer_names.items() if column != name}
    )
    split = pairs.train_test_split(test_size=evaluation_fraction, seed=seed)
    return PreferencePairs(training=split["train"], evaluation=split["test"])
