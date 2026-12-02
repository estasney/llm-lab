import sys
from pathlib import Path

from llm_lab.runtime.training.dpo.trainer import run_experiment_file

if __name__ == "__main__":
    match sys.argv[1:]:
        case [file]:
            run_experiment_file(Path(file))
        case _:
            raise SystemExit("usage: python -m llm_lab.runtime.training.dpo <experiment file>")
