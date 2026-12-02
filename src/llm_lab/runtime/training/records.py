from typing import assert_never

import datasets

from llm_lab.runtime.training.dataset import (
    BucketDataset,
    DatasetFileFormat,
    DatasetSource,
    HubDataset,
    LocalDataset,
)


def load_file_records(file: str, format: DatasetFileFormat) -> datasets.Dataset:
    match format:
        case DatasetFileFormat.jsonl:
            builder = "json"
        case DatasetFileFormat.parquet:
            builder = "parquet"
        case _:
            assert_never(format)
    return datasets.load_dataset(builder, data_files=file, split="train")


def load_records(source: DatasetSource) -> datasets.Dataset:
    match source:
        case HubDataset(name=name, config_name=config_name, revision=revision, split=split):
            return datasets.load_dataset(name, config_name, revision=revision, split=split)
        case BucketDataset(bucket=bucket, path=path, format=format):
            return load_file_records(f"hf://buckets/{bucket}/{path}", format)
        case LocalDataset(path=path, format=format):
            return load_file_records(str(path), format)
        case _:
            assert_never(source)
