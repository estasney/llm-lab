import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from datasets import Dataset

from llm_lab.runtime.training.dpo.experiment import read_experiment_file
from llm_lab.runtime.training.dpo.trainer import build_trl_command, run_experiment_file


def install_fake_trl(directory: Path, monkeypatch: pytest.MonkeyPatch, program: str) -> None:
    executable = directory / "trl"
    executable.write_text(f"#!{sys.executable}\n{textwrap.dedent(program)}")
    executable.chmod(0o755)
    monkeypatch.setenv("PATH", f"{directory}:{Path(sys.executable).parent}")


def write_experiment_file(
    directory: Path, output: Path, model: str = "{name: Qwen/Qwen3-8B}", precision: str = "bf16"
) -> Path:
    pairs = [
        {"prompt": f"What is {index} plus one?", "chosen": f"It is {index + 1}.", "rejected": "I do not know."}
        for index in range(10)
    ]
    (directory / "pairs.jsonl").write_text("".join(f"{json.dumps(pair)}\n" for pair in pairs))
    file = directory / "experiment.yaml"
    file.write_text(
        f"""
        model: {model}
        dataset: {{kind: local, path: pairs.jsonl, format: jsonl}}
        adapter:
          rank: 8
          alpha: 16
          dropout: 0.1
        loss:
          beta: 0.2
        optimization:
          learning_rate: 5.0e-6
          epochs: 3
          batch_size: 4
          gradient_accumulation_steps: 2
          max_length: 512
          precision: {precision}
          seed: 7
        evaluation:
          fraction: 0.2
          every_steps: 50
        output:
          directory: {output}
        """
    )
    return file


def test_command_trains_a_lora_adapter_with_trl_dpo_from_the_fields_of_the_experiment(tmp_path: Path) -> None:
    """
    Arrange: an experiment with a model, LoRA settings, a beta, optimization settings, an evaluation each 50 steps
        and an output directory, and a pairs directory.
    Act: build the trl command.
    Assert: the command is "trl dpo" with the model, the pairs directory as the dataset with the splits train and
        test, the output directory, the LoRA settings, the beta, the optimization settings, bf16 on and fp16 off,
        an evaluation each 50 steps, a checkpoint each epoch and no report target.
    """
    experiment = read_experiment_file(write_experiment_file(tmp_path, Path("/workspace/artifacts")))

    actual = build_trl_command(experiment, Path("/workspace/artifacts/pairs"))

    expected = [
        "trl",
        "dpo",
        "--model_name_or_path",
        "Qwen/Qwen3-8B",
        "--dataset_name",
        "/workspace/artifacts/pairs",
        "--dataset_train_split",
        "train",
        "--dataset_test_split",
        "test",
        "--output_dir",
        "/workspace/artifacts",
        "--use_peft",
        "--lora_r",
        "8",
        "--lora_alpha",
        "16",
        "--lora_dropout",
        "0.1",
        "--lora_target_modules",
        "all-linear",
        "--beta",
        "0.2",
        "--max_length",
        "512",
        "--learning_rate",
        "5e-06",
        "--num_train_epochs",
        "3.0",
        "--per_device_train_batch_size",
        "4",
        "--per_device_eval_batch_size",
        "4",
        "--gradient_accumulation_steps",
        "2",
        "--seed",
        "7",
        "--dtype",
        "bfloat16",
        "--bf16",
        "true",
        "--fp16",
        "false",
        "--eval_strategy",
        "steps",
        "--eval_steps",
        "50",
        "--save_strategy",
        "epoch",
        "--report_to",
        "none",
    ]
    assert actual == expected, f"Expected {expected}, got {actual}."


def test_command_names_the_model_revision_of_the_experiment(tmp_path: Path) -> None:
    """
    Arrange: an experiment whose model has the revision v2.
    Act: build the trl command.
    Assert: the command has the model revision v2 directly after the model name.
    """
    file = write_experiment_file(tmp_path, Path("/workspace/artifacts"), "{name: Qwen/Qwen3-8B, revision: v2}")

    actual = build_trl_command(read_experiment_file(file), Path("/workspace/artifacts/pairs"))

    assert actual[2:6] == ["--model_name_or_path", "Qwen/Qwen3-8B", "--model_revision", "v2"], f"Got {actual[2:6]}."


@pytest.mark.parametrize(
    ("quantization", "flags"),
    [
        ("8bit", ["--load_in_8bit"]),
        ("4bit", ["--load_in_4bit", "--bnb_4bit_quant_type", "nf4", "--use_bnb_nested_quant"]),
    ],
)
def test_command_loads_the_base_model_with_the_quantization_of_the_experiment(
    tmp_path: Path, quantization: str, flags: list[str]
) -> None:
    """
    Arrange: an experiment whose model has the quantization 8bit or 4bit.
    Act: build the trl command.
    Assert: directly after the model name, the command has the 8-bit flag, or the 4-bit flag with the NF4 format
        and nested quantization.
    """
    model = f"{{name: Qwen/Qwen3-8B, quantization: {quantization}}}"
    file = write_experiment_file(tmp_path, Path("/workspace/artifacts"), model)

    actual = build_trl_command(read_experiment_file(file), Path("/workspace/artifacts/pairs"))

    following = actual[4 : 4 + len(flags)]
    assert following == flags, f"Expected {flags} after the model name, got {following}."


@pytest.mark.parametrize(
    ("precision", "flags"),
    [
        ("fp16", ["--dtype", "float16", "--bf16", "false", "--fp16", "true"]),
        ("fp32", ["--dtype", "float32", "--bf16", "false", "--fp16", "false"]),
    ],
)
def test_command_sets_the_weight_format_and_the_mixed_precision_from_the_precision(
    tmp_path: Path, precision: str, flags: list[str]
) -> None:
    """
    Arrange: an experiment with the precision fp16 or fp32.
    Act: build the trl command.
    Assert: the command loads the weights in that number format and sets the bf16 and fp16 switches to match it.
    """
    file = write_experiment_file(tmp_path, Path("/workspace/artifacts"), precision=precision)

    actual = build_trl_command(read_experiment_file(file), Path("/workspace/artifacts/pairs"))

    start = actual.index("--dtype")
    following = actual[start : start + len(flags)]
    assert following == flags, f"Expected {flags}, got {following}."


def test_run_writes_the_two_pair_splits_and_gives_their_directory_to_trl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arrange: a fake trl program on the PATH that writes its arguments to a file, and an experiment file with 10
        pairs and the evaluation fraction 0.2.
    Act: run the experiment file.
    Assert: the pairs directory in the output directory holds 8 training pairs and 2 evaluation pairs as Parquet
        files, and the fake program received the trl command for the experiment and that directory.
    """
    arguments_file = tmp_path / "arguments.json"
    install_fake_trl(
        tmp_path, monkeypatch, f"import json, sys\nopen({str(arguments_file)!r}, 'w').write(json.dumps(sys.argv))"
    )
    output = tmp_path / "output"
    file = write_experiment_file(tmp_path, output)

    run_experiment_file(file)

    training = Dataset.from_parquet(str(output / "pairs" / "train.parquet"))
    evaluation = Dataset.from_parquet(str(output / "pairs" / "test.parquet"))
    received = json.loads(arguments_file.read_text())
    expected = build_trl_command(read_experiment_file(file), output / "pairs")
    assert (len(training), len(evaluation)) == (8, 2), f"Got {len(training)} and {len(evaluation)} pairs."
    assert received[1:] == expected[1:], f"Expected the arguments {expected[1:]}, got {received[1:]}."


def test_run_raises_when_trl_exits_with_an_error_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Arrange: a fake trl program on the PATH that exits with status 3, and an experiment file.
    Act: run the experiment file.
    Assert: the run raises a CalledProcessError with the return code 3.
    """
    install_fake_trl(tmp_path, monkeypatch, "raise SystemExit(3)")
    file = write_experiment_file(tmp_path, tmp_path / "output")

    with pytest.raises(subprocess.CalledProcessError) as raised:
        run_experiment_file(file)

    assert raised.value.returncode == 3, f"Expected the return code 3, got {raised.value.returncode}."
