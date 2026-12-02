import json
from pathlib import Path

import pytest
from datasets import Dataset
from pydantic import TypeAdapter

from llm_lab.runtime.training.dpo.experiment import DpoExperiment, PairColumns, read_experiment_file
from llm_lab.runtime.training.dpo.pairs import split_pairs
from llm_lab.runtime.training.records import load_records


def write_experiment_file(directory: Path, dataset: str, columns: str = "{}") -> Path:
    file = directory / "experiment.yaml"
    file.write_text(
        f"""
        model:
          name: Qwen/Qwen3-8B
        dataset: {dataset}
        columns: {columns}
        optimization:
          learning_rate: 5.0e-6
          epochs: 1
          batch_size: 4
        evaluation:
          fraction: 0.2
          every_steps: 50
        output:
          directory: /workspace/artifacts
        """
    )
    return file


def build_records(count: int) -> list[dict[str, str]]:
    return [
        {"question": f"question {index}", "good": f"good {index}", "bad": f"bad {index}", "note": f"note {index}"}
        for index in range(count)
    ]


def split_experiment_pairs(experiment: DpoExperiment) -> tuple[Dataset, Dataset]:
    pairs = split_pairs(
        load_records(experiment.dataset),
        experiment.columns,
        experiment.evaluation.fraction,
        experiment.optimization.seed,
    )
    return pairs.training, pairs.evaluation


def read_pairs(dataset: Dataset) -> list[dict[str, str]]:
    return TypeAdapter(list[dict[str, str]]).validate_python(dataset.to_list())


def test_pairs_of_a_local_jsonl_file_get_the_trainer_columns_and_the_evaluation_fraction(tmp_path: Path) -> None:
    """
    Arrange: a JSON Lines file with 10 records that have the columns question, good, bad and note, and an experiment
        file in the same directory that names the file with a relative path, maps the columns question, good and bad,
        and sets the evaluation fraction 0.2.
    Act: read the experiment file, load its records and split them into pairs.
    Assert: the training pairs and the evaluation pairs have only the columns prompt, chosen and rejected, 8 pairs
        are for training and 2 are for evaluation, and the two sets together hold each record one time.
    """
    records = build_records(10)
    (tmp_path / "pairs.jsonl").write_text("".join(f"{json.dumps(record)}\n" for record in records))
    file = write_experiment_file(
        tmp_path,
        "{kind: local, path: pairs.jsonl, format: jsonl}",
        "{prompt: question, chosen: good, rejected: bad}",
    )

    training, evaluation = split_experiment_pairs(read_experiment_file(file))

    expected = [
        {"prompt": record["question"], "chosen": record["good"], "rejected": record["bad"]} for record in records
    ]
    actual = sorted(
        [*read_pairs(training), *read_pairs(evaluation)], key=lambda pair: int(pair["prompt"].removeprefix("question "))
    )
    assert (len(training), len(evaluation)) == (8, 2), (
        f"Expected 8 and 2 pairs, got {len(training)}, {len(evaluation)}."
    )
    assert actual == expected, f"Expected {expected}, got {actual}."


def test_pairs_of_a_local_parquet_file_keep_columns_that_already_have_the_trainer_names(tmp_path: Path) -> None:
    """
    Arrange: a Parquet file with 5 records that have the columns prompt, chosen and rejected, and an experiment file
        that names the file and does not map columns.
    Act: read the experiment file, load its records and split them into pairs.
    Assert: the training pairs and the evaluation pairs together have 5 pairs with the columns prompt, chosen and
        rejected.
    """
    Dataset.from_list(
        [{"prompt": f"prompt {index}", "chosen": "yes", "rejected": "no"} for index in range(5)]
    ).to_parquet(tmp_path / "pairs.parquet")
    file = write_experiment_file(tmp_path, "{kind: local, path: pairs.parquet, format: parquet}")

    training, evaluation = split_experiment_pairs(read_experiment_file(file))

    assert len(training) + len(evaluation) == 5, f"Expected 5 pairs, got {len(training) + len(evaluation)}."
    assert training.column_names == ["prompt", "chosen", "rejected"], f"Got the columns {training.column_names}."
    assert evaluation.column_names == ["prompt", "chosen", "rejected"], f"Got the columns {evaluation.column_names}."


def test_split_names_the_mapped_columns_that_the_dataset_does_not_have() -> None:
    """
    Arrange: records with the columns question, good and bad, and the default column mapping.
    Act: split the records into pairs.
    Assert: the split raises a ValueError that names the missing columns prompt, chosen and rejected.
    """
    with pytest.raises(ValueError, match=r"no columns \['prompt', 'chosen', 'rejected'\]"):
        split_pairs(Dataset.from_list(build_records(3)), PairColumns(), 0.2, 0)
