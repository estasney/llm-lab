from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, assert_never

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveFloat, PositiveInt

from llm_lab.runtime.training.dataset import BucketDataset, DatasetSource, HubDataset, LocalDataset
from llm_lab.runtime.training.hub import HubRepositoryName
from llm_lab.runtime.training.output import TrainingOutput

type ColumnName = Annotated[str, Field(min_length=1)]


class Quantization(StrEnum):
    none = "none"
    bits8 = "8bit"
    bits4 = "4bit"


class BaseModelSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: HubRepositoryName
    revision: Annotated[str, Field(min_length=1)] | None = Field(
        default=None, description="Branch, tag or commit of the model repository. Without it, the default branch."
    )
    quantization: Quantization = Field(
        default=Quantization.none,
        description="Number of bits of the base model weights in GPU memory. 4bit is QLoRA: NF4 weights with nested "
        "quantization. The adapter weights are not quantized.",
    )


class PairColumns(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt: ColumnName = Field(default="prompt", description="Column that holds the prompt.")
    chosen: ColumnName = Field(default="chosen", description="Column that holds the preferred answer.")
    rejected: ColumnName = Field(default="rejected", description="Column that holds the answer to move away from.")


class LoraAdapter(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rank: PositiveInt = Field(default=16, description="Rank of the LoRA matrices.")
    alpha: PositiveInt = Field(
        default=32, description="Scale of the LoRA update. The update has the weight alpha / rank."
    )
    dropout: Annotated[float, Field(ge=0, lt=1)] = Field(
        default=0.05, description="Dropout probability of the LoRA layers."
    )
    target_modules: Literal["all-linear"] | Annotated[tuple[str, ...], Field(min_length=1)] = Field(
        default="all-linear",
        description="Modules that get an adapter: all linear layers except the output layer, or a list of module names.",
    )


class DpoLoss(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    beta: PositiveFloat = Field(
        default=0.1,
        description="Strength of the pull toward the base model. A higher value keeps the trained model nearer to it.",
    )


class Precision(StrEnum):
    bf16 = "bf16"
    fp16 = "fp16"
    fp32 = "fp32"


class Optimization(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    learning_rate: PositiveFloat = Field(description="Initial learning rate of AdamW.", examples=[5e-6])
    epochs: PositiveFloat = Field(description="Number of passes over the training records.", examples=[1, 3])
    batch_size: PositiveInt = Field(description="Number of pairs in one forward pass on each GPU.", examples=[4])
    gradient_accumulation_steps: PositiveInt = Field(
        default=1, description="Number of forward passes for one optimizer step."
    )
    max_length: PositiveInt = Field(
        default=1024, description="Maximum number of tokens of a prompt with its answer. Longer records lose their end."
    )
    precision: Precision = Field(
        default=Precision.bf16,
        description="Number format of the loaded model weights and of the forward pass. bf16 needs a GPU with the "
        "CUDA compute capability 8.0 or higher. fp16 is for older GPUs. fp32 also runs without a GPU.",
    )
    seed: NonNegativeInt = Field(default=0, description="Seed for the record split, the record order and the adapter.")


class Evaluation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    fraction: Annotated[float, Field(gt=0, lt=1)] = Field(
        description="Fraction of the records that the training does not use and the evaluation does.", examples=[0.05]
    )
    every_steps: PositiveInt = Field(description="Number of optimizer steps between two evaluations.", examples=[50])


class DpoExperiment(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: BaseModelSource
    dataset: DatasetSource
    columns: PairColumns = Field(default_factory=PairColumns)
    adapter: LoraAdapter = Field(default_factory=LoraAdapter)
    loss: DpoLoss = Field(default_factory=DpoLoss)
    optimization: Optimization
    evaluation: Evaluation
    output: TrainingOutput


def read_experiment_file(file: Path) -> DpoExperiment:
    experiment = DpoExperiment.model_validate(yaml.safe_load(file.read_text()))
    match experiment.dataset:
        case LocalDataset(path=path) as dataset:
            return experiment.model_copy(update={"dataset": dataset.model_copy(update={"path": file.parent / path})})
        case HubDataset() | BucketDataset():
            return experiment
        case _:
            assert_never(experiment.dataset)
