import json
from pathlib import Path

import pytest
from pydantic import TypeAdapter

from llm_lab.runtime.training.dpo.trainer import run_experiment_file


@pytest.mark.model_training
def test_experiment_file_trains_an_adapter_and_writes_the_evaluation_metrics(tmp_path: Path) -> None:
    """
    Arrange: a JSON Lines file with 10 preference pairs, and an experiment file that names the file, a tiny Qwen3
        model from the Hub, one epoch with the batch size 2, an evaluation each 2 optimizer steps and an output
        directory.
    Act: run the experiment file.
    Assert: the output directory holds the LoRA adapter weights and its config, and the metrics file holds a
        training loss and an evaluation loss.
    """
    pairs = [
        {"prompt": f"What is {index} plus one?", "chosen": f"It is {index + 1}.", "rejected": "I do not know."}
        for index in range(10)
    ]
    (tmp_path / "pairs.jsonl").write_text("".join(f"{json.dumps(pair)}\n" for pair in pairs))
    output = tmp_path / "output"
    file = tmp_path / "experiment.yaml"
    file.write_text(
        f"""
        model:
          name: trl-internal-testing/tiny-Qwen3ForCausalLM
        dataset: {{kind: local, path: pairs.jsonl, format: jsonl}}
        optimization:
          learning_rate: 1.0e-4
          epochs: 1
          batch_size: 2
          precision: fp32
        evaluation:
          fraction: 0.2
          every_steps: 2
        output:
          directory: {output}
        """
    )

    run_experiment_file(file)

    history = TypeAdapter(list[dict[str, float]]).validate_json((output / "metrics.json").read_text())
    logged = {name for entry in history for name in entry}
    assert (output / "adapter_model.safetensors").exists(), "Expected the adapter weights in the output directory."
    assert (output / "adapter_config.json").exists(), "Expected the adapter config in the output directory."
    assert {"train_loss", "eval_loss"} <= logged, f"Expected a training loss and an evaluation loss, got {logged}."
