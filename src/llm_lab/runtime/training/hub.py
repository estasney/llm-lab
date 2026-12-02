from typing import Annotated

from pydantic import Field

type HubRepositoryName = Annotated[
    str,
    Field(
        pattern=r"^[\w.-]+(/[\w.-]+)?$",
        description="Name of a repository on the Hugging Face Hub, with or without a namespace.",
        examples=["Qwen/Qwen3-8B"],
    ),
]
type BucketName = Annotated[
    str,
    Field(
        pattern=r"^[\w.-]+/[\w.-]+$",
        description="Name of a bucket on the Hugging Face Hub, with its namespace.",
        examples=["my-name/experiments"],
    ),
]
type BucketPath = Annotated[
    str,
    Field(
        pattern=r"^[^/].*$",
        description="Path in the bucket, without a leading slash.",
        examples=["dpo/pairs.jsonl"],
    ),
]
