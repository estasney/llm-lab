import json
from pathlib import Path
from typing import assert_never

import torch
from peft import LoraConfig
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer

from llm_lab.runtime.training.dpo.experiment import DpoExperiment, LoraAdapter, Precision, read_experiment_file
from llm_lab.runtime.training.dpo.pairs import PreferencePairs, split_pairs
from llm_lab.runtime.training.records import load_records


def build_trainer_arguments(experiment: DpoExperiment) -> DPOConfig:
    match experiment.model.revision:
        case None:
            model_arguments = None
        case str() as revision:
            model_arguments = {"revision": revision}
        case _:
            assert_never(experiment.model.revision)
    return DPOConfig(
        output_dir=experiment.output.directory,
        model_init_kwargs=model_arguments,
        beta=experiment.loss.beta,
        max_length=experiment.optimization.max_length,
        learning_rate=experiment.optimization.learning_rate,
        num_train_epochs=experiment.optimization.epochs,
        per_device_train_batch_size=experiment.optimization.batch_size,
        per_device_eval_batch_size=experiment.optimization.batch_size,
        gradient_accumulation_steps=experiment.optimization.gradient_accumulation_steps,
        seed=experiment.optimization.seed,
        bf16=experiment.optimization.precision is Precision.bf16,
        fp16=experiment.optimization.precision is Precision.fp16,
        dataloader_pin_memory=torch.accelerator.is_available(),
        eval_strategy="steps",
        eval_steps=experiment.evaluation.every_steps,
        save_strategy="no",
        report_to="none",
    )


def build_lora_config(adapter: LoraAdapter) -> LoraConfig:
    match adapter.target_modules:
        case "all-linear":
            target_modules = "all-linear"
        case tuple() as names:
            target_modules = list(names)
        case _:
            assert_never(adapter.target_modules)
    return LoraConfig(
        r=adapter.rank,
        lora_alpha=adapter.alpha,
        lora_dropout=adapter.dropout,
        target_modules=target_modules,
        task_type="CAUSAL_LM",
    )


def train_adapter(experiment: DpoExperiment, pairs: PreferencePairs) -> None:
    trainer = DPOTrainer(
        model=experiment.model.name,
        args=build_trainer_arguments(experiment),
        train_dataset=pairs.training,
        eval_dataset=pairs.evaluation,
        peft_config=build_lora_config(experiment.adapter),
    )
    trainer.train()
    trainer.evaluate()
    trainer.save_model(experiment.output.directory)
    (Path(experiment.output.directory) / "metrics.json").write_text(json.dumps(trainer.state.log_history, indent=2))


def run_experiment_file(file: Path) -> None:
    experiment = read_experiment_file(file)
    pairs = split_pairs(
        load_records(experiment.dataset),
        experiment.columns,
        experiment.evaluation.fraction,
        experiment.optimization.seed,
    )
    train_adapter(experiment, pairs)
