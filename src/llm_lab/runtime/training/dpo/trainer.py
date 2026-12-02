import subprocess
from pathlib import Path
from typing import assert_never

from huggingface_hub import HfApi

from llm_lab.runtime.training.dpo.experiment import DpoExperiment, Precision, Quantization, read_experiment_file
from llm_lab.runtime.training.dpo.pairs import PreferencePairs, split_pairs
from llm_lab.runtime.training.records import load_records
from llm_lab.runtime.training.upload import upload_output


def build_trl_command(experiment: DpoExperiment, pairs_directory: Path) -> list[str]:
    match experiment.model.revision:
        case None:
            revision = []
        case str() as name:
            revision = ["--model_revision", name]
        case _:
            assert_never(experiment.model.revision)
    match experiment.adapter.target_modules:
        case "all-linear":
            target_modules = ["all-linear"]
        case tuple() as names:
            target_modules = list(names)
        case _:
            assert_never(experiment.adapter.target_modules)
    match experiment.optimization.precision:
        case Precision.bf16:
            precision = ["--dtype", "bfloat16", "--bf16", "true", "--fp16", "false"]
        case Precision.fp16:
            precision = ["--dtype", "float16", "--bf16", "false", "--fp16", "true"]
        case Precision.fp32:
            precision = ["--dtype", "float32", "--bf16", "false", "--fp16", "false"]
        case _:
            assert_never(experiment.optimization.precision)
    match experiment.model.quantization:
        case Quantization.none:
            quantization = []
        case Quantization.bits8:
            quantization = ["--load_in_8bit"]
        case Quantization.bits4:
            quantization = ["--load_in_4bit", "--bnb_4bit_quant_type", "nf4", "--use_bnb_nested_quant"]
        case _:
            assert_never(experiment.model.quantization)
    return [
        "trl",
        "dpo",
        "--model_name_or_path",
        experiment.model.name,
        *revision,
        *quantization,
        "--dataset_name",
        str(pairs_directory),
        "--dataset_train_split",
        "train",
        "--dataset_test_split",
        "test",
        "--output_dir",
        experiment.output.directory,
        "--use_peft",
        "--lora_r",
        str(experiment.adapter.rank),
        "--lora_alpha",
        str(experiment.adapter.alpha),
        "--lora_dropout",
        str(experiment.adapter.dropout),
        "--lora_target_modules",
        *target_modules,
        "--beta",
        str(experiment.loss.beta),
        "--max_length",
        str(experiment.optimization.max_length),
        "--learning_rate",
        str(experiment.optimization.learning_rate),
        "--num_train_epochs",
        str(experiment.optimization.epochs),
        "--per_device_train_batch_size",
        str(experiment.optimization.batch_size),
        "--per_device_eval_batch_size",
        str(experiment.optimization.batch_size),
        "--gradient_accumulation_steps",
        str(experiment.optimization.gradient_accumulation_steps),
        "--seed",
        str(experiment.optimization.seed),
        *precision,
        "--eval_strategy",
        "steps",
        "--eval_steps",
        str(experiment.evaluation.every_steps),
        "--save_strategy",
        "epoch",
        "--report_to",
        "none",
    ]


def write_pairs(pairs: PreferencePairs, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pairs.training.to_parquet(directory / "train.parquet")
    pairs.evaluation.to_parquet(directory / "test.parquet")


def run_experiment_file(file: Path) -> None:
    experiment = read_experiment_file(file)
    pairs = split_pairs(
        load_records(experiment.dataset),
        experiment.columns,
        experiment.evaluation.fraction,
        experiment.optimization.seed,
    )
    pairs_directory = Path(experiment.output.directory) / "pairs"
    write_pairs(pairs, pairs_directory)
    subprocess.run(build_trl_command(experiment, pairs_directory), check=True)
    upload_output(experiment.output, HfApi())
