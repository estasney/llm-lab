from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from llm_lab.cli import app
from llm_lab.runtime.training.dataset import (
    BucketDataset,
    DatasetFileFormat,
    DatasetSourceKind,
    HubDataset,
    LocalDataset,
)
from llm_lab.runtime.training.dpo.experiment import DpoExperiment
from llm_lab.runtime.training.output import BucketUpload, HubUpload, UploadKind
from tests.conftest import run_cli


def parse_experiment(dataset: str, upload: str = "") -> DpoExperiment:
    document = f"""
    model:
      name: Qwen/Qwen3-8B
    dataset: {dataset}
    optimization:
      learning_rate: 5.0e-6
      epochs: 1
      batch_size: 4
    evaluation:
      fraction: 0.05
      every_steps: 50
    output:
      directory: /workspace/artifacts
      {upload}
    """
    return DpoExperiment.model_validate(yaml.safe_load(document))


@pytest.mark.parametrize(
    ("dataset", "expected"),
    [
        pytest.param(
            "{kind: hub, name: my-name/pairs}",
            HubDataset(kind=DatasetSourceKind.hub, name="my-name/pairs"),
            id="hub",
        ),
        pytest.param(
            "{kind: bucket, bucket: my-name/experiments, path: dpo/pairs.parquet, format: parquet}",
            BucketDataset(
                kind=DatasetSourceKind.bucket,
                bucket="my-name/experiments",
                path="dpo/pairs.parquet",
                format=DatasetFileFormat.parquet,
            ),
            id="bucket",
        ),
        pytest.param(
            "{kind: local, path: pairs.jsonl, format: jsonl}",
            LocalDataset(kind=DatasetSourceKind.local, path=Path("pairs.jsonl"), format=DatasetFileFormat.jsonl),
            id="local",
        ),
    ],
)
def test_experiment_reads_each_kind_of_dataset_source(
    dataset: str, expected: HubDataset | BucketDataset | LocalDataset
) -> None:
    """
    Arrange: an experiment document whose dataset has the kind hub, bucket or local.
    Act: parse the document.
    Assert: the dataset of the experiment is the source model of that kind with the fields of the document.
    """
    actual = parse_experiment(dataset).dataset

    assert actual == expected, f"Expected {expected!r}, got {actual!r}."


@pytest.mark.parametrize(
    ("upload", "expected"),
    [
        pytest.param("", None, id="none"),
        pytest.param(
            "upload: {kind: hub, repository: my-name/qwen-dpo}",
            HubUpload(kind=UploadKind.hub, repository="my-name/qwen-dpo", private=True),
            id="hub",
        ),
        pytest.param(
            "upload: {kind: bucket, bucket: my-name/experiments, path: dpo/run-1}",
            BucketUpload(kind=UploadKind.bucket, bucket="my-name/experiments", path="dpo/run-1"),
            id="bucket",
        ),
    ],
)
def test_experiment_reads_each_kind_of_upload(upload: str, expected: HubUpload | BucketUpload | None) -> None:
    """
    Arrange: an experiment document whose output has no upload, an upload of kind hub or an upload of kind bucket.
    Act: parse the document.
    Assert: the upload of the output is None or the upload model of that kind, and a hub upload is private.
    """
    actual = parse_experiment("{kind: hub, name: my-name/pairs}", upload).output.upload

    assert actual == expected, f"Expected {expected!r}, got {actual!r}."


@pytest.mark.parametrize(
    ("dataset", "location"),
    [
        pytest.param("{kind: s3, name: my-name/pairs}", "dataset", id="unknown kind"),
        pytest.param("{kind: hub, name: my-name/pairs, format: jsonl}", "dataset.hub.format", id="field of other kind"),
        pytest.param(
            "{kind: bucket, bucket: experiments, path: pairs.jsonl, format: jsonl}",
            "dataset.bucket.bucket",
            id="bucket without namespace",
        ),
        pytest.param(
            "{kind: local, path: pairs.csv, format: csv}", "dataset.local.format", id="file format without support"
        ),
    ],
)
def test_experiment_rejects_a_dataset_source_that_is_not_valid(dataset: str, location: str) -> None:
    """
    Arrange: an experiment document whose dataset has an unknown kind, a field of a different kind, a bucket name
        without a namespace or a file format without support.
    Act: parse the document.
    Assert: the parse raises one validation error at the location of the field that is not valid.
    """
    with pytest.raises(ValidationError) as raised:
        parse_experiment(dataset)

    locations = [".".join(str(part) for part in error["loc"]) for error in raised.value.errors()]
    assert locations == [location], f"Expected one error at {location}, got {locations}."


def test_committed_experiment_schema_matches_the_schema_command() -> None:
    """
    Arrange: read the committed file schemas/dpo.schema.json.
    Act: run the schema command.
    Assert: the output of the command is the same as the committed file.
    """
    committed = (Path(__file__).parent.parent / "schemas" / "dpo.schema.json").read_text()

    assert run_cli(app, ["dpo", "schema"]) == committed, (
        "Expected schemas/dpo.schema.json to match the output of llm-lab dpo schema."
    )
