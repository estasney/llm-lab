# llm-lab

Run jobs on rented Vast.ai GPUs. Job = Docker image + optional command. Your code does serving, download, upload.

## Package

PyPI name `llm-lab-runtime`. Import `llm_lab`. CLI `llm-lab`, runs on your machine. Job code not in repo.

## Setup

1. `uv tool install llm-lab-runtime`, or `uv sync` in clone.
2. `llm-lab secrets set VAST_API_KEY`. Only secret llm-lab keeps.

## Job manifest

YAML fields:

- `name`: job name.
- `image`: Docker image.
- `command`: optional. None = `sshd` only, wait.
- `environment`: optional env vars.
- `secret_environment`: optional env vars read on your machine. See [Job secrets](#job-secrets).
- `disk_gb`: disk size.
- `after_command`: optional, needs `command`. See [After command](#after-command).

Offer ID not in manifest. Pass to `llm-lab jobs submit`. Offer ID expire fast.

Schema: `schemas/job.schema.json`. IDE: first line `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/job.schema.json`, or `llm-lab jobs schema` to local file. Change manifest model → run `llm-lab jobs schema > schemas/job.schema.json`. Test fail if stale.

### Job secrets

```yaml
secret_environment:
  HF_TOKEN:
    keyring: {service: huggingface, username: token}
  WANDB_API_KEY:
    env: WANDB_API_KEY
```

- `keyring`: read keyring entry. Set with `keyring set <service> <username>`.
- `env`: read env var of shell running `submit`.

llm-lab store no job secret. Missing or empty value → fail before Vast.ai call. Values go to machine you not control. Use narrow, short-life tokens.

### After command

Runs once on instance after `command` ends, any exit code. Runs when your machine off. Use: upload results.

- `LLM_LAB_JOB_EXIT_CODE` = exit code of command. Gets `environment` and `secret_environment`.
- No time limit. Want one → `timeout` in your command. After command still runs.
- Its exit code not change job result. Output → instance log.
- Container restart during after command → no rerun.
- Kill own instance: call Vast.ai API. Vast.ai sets `CONTAINER_ID`, `CONTAINER_API_KEY`.

## Job code

llm-lab copy no code. Options:

- Your `rsync`/`scp` + `llm-lab jobs ssh-config`, run in `ssh`. Manifest without command.
- Code in image.
- Command downloads it: `uv run --no-project --with <wheel or URL> -- <command>`.

First and last: code change need no new image.

## Finding an offer

Cheapest offer ID:

```shell
vastai search offers 'gpu_name=RTX_4090 num_gpus=1 reliability>=0.98 direct_port_count>=1 cuda_vers>=13' -o 'dph' --storage 40 --limit 1 --raw | jq '.[0].id'
```

Must have:

- `direct_port_count>=1`: SSH port.
- `cuda_vers>=13`: images use CUDA 13.0.

Other fields:

- `gpu_name`: underscores for spaces, `gpu_name=RTX_4090`. List: `gpu_name in ["RTX 4090", "RTX 3090"]`.
- `num_gpus`, `gpu_ram`: count, VRAM per GPU.
- `reliability`: 0 to 1.
- `dph`: dollars per hour.
- `geolocation`: country, `geolocation notin [CN]`.
- `duration`: days host stays rentable.
- `inet_down_cost`: dollars per GB download.

`--storage <GiB>` = manifest `disk_gb`. More: `vastai search offers --help`.

## Lifecycle

No job records. Instance label `llm-lab-job-<name>`. `vastai show instances` lists all.

- `llm-lab jobs submit <manifest> --offer <offer ID>`: rent, print instance ID. Refuse name with instance. Rent fail → no instance, find new offer.
- `llm-lab jobs status <name>`: one line. `absent`, `running instance=<ID>`, `finished instance=<ID> exit_code=<code>`, `halted instance=<ID> state=<Vast.ai state>`. Exit code logged before after command. No command → always `running`. Changes nothing.
- `llm-lab jobs destroy <name>`: destroy instances, delete SSH keys. Unstarted after command not run.

Instance cost money until `destroy`. Stays up after command ends.

`status` exit 0 when it can report, also when job failed. Exit 1 when it cannot (Vast.ai error, more than one instance).

Results → stdout. Other messages → stderr.

## SSH access

Each job: throwaway key pair + host key. Private key and pinned host key in `~/.local/state/llm-lab/access/<job name>`. `destroy` delete them. `sshd` on port 2222, mapped to public port.

`llm-lab jobs ssh-config <name>` prints SSH config block: host `<name>`, port, user `root`, key, host key.

```shell
llm-lab jobs ssh-config train > train.ssh
ssh -F train.ssh train
ssh -F train.ssh -N -L 8000:127.0.0.1:8000 train
rsync -e "ssh -F train.ssh" -a train:/workspace/output/ ./output/
```

Other dir: `LLM_LAB_JOB_ACCESS_DIR`. Block has absolute paths. llm-lab not run `ssh`.

## Remote vLLM server

vLLM on loopback only. Reach by SSH forward.

1. Manifest: image `llm-lab-vllm`, command `[vllm, serve, <model>, --host, 127.0.0.1, --port, "8000"]`. Runs and costs until `destroy`.
2. `llm-lab jobs submit <manifest> --offer <offer ID>`.
3. `llm-lab jobs ssh-config <name> > <name>.ssh`, then `ssh -F <name>.ssh -N -L 8000:127.0.0.1:8000 <name>`. Ctrl+C stops.
4. Requests to `http://127.0.0.1:8000/v1`. Fail until model loaded.
5. `llm-lab jobs destroy <name>` when done.

## Notebook session

JupyterLab on loopback only. Kernels: `vLLM` in `llm-lab-vllm`, `Unsloth` in `llm-lab-unsloth`.

1. Manifest: either image, command `[jupyter-lab, --ip, 127.0.0.1, --port, "8888", --no-browser, --allow-root, --ServerApp.root_dir=/workspace]`. Runs and costs until `destroy`.
2. `llm-lab jobs submit <manifest> --offer <offer ID>`.
3. `llm-lab jobs ssh-config <name> > <name>.ssh`.
4. `jupyter-server list` in `ssh -F <name>.ssh <name>`. Prints URL + token.
5. `ssh -F <name>.ssh -N -L 8888:127.0.0.1:8888 <name>`, open URL.
6. `llm-lab jobs destroy <name>` when done.

PyCharm, VS Code: connect to URL as remote Jupyter. Files stay local, cells run remote.

## Images

`docker/base/Dockerfile`. No llm-lab code, no job code. CUDA 13.0.

- `llm-lab-vllm`: vLLM in `/opt/vllm`.
- `llm-lab-unsloth`: Unsloth, TRL, PEFT, bitsandbytes, TensorBoard in `/opt/unsloth`.

Shared `base` stage: CUDA toolkit, uv, Python, `sshd`, `rsync`, JupyterLab. Image env first on `PATH`. JupyterLab = uv tool in `/opt/uv-tools`. Each env has only `ipykernel`, kernel spec in `/usr/local/share/jupyter/kernels`.

Image workflow builds `vllm`, `unsloth` → `ghcr.io/estasney/llm-lab-<target>:<commit SHA>` on `main` Dockerfile change, or from Actions tab.

Local build:

```sh
docker build -f docker/base/Dockerfile --target <target> -t <registry>/llm-lab-<target>:<tag> .
```

Build args:

- `CUDA_IMAGE`: CUDA devel image. vLLM needs `nvcc`.
- `UV_IMAGE`: uv source.
- `PYTHON_VERSION`: Python.
- `VLLM_VERSION`: vLLM.
- `TORCH_BACKEND`: PyTorch build. Must match CUDA of `CUDA_IMAGE`.
- `UNSLOTH_VERSION`: `unsloth` and `unsloth_zoo`.
- `TRL_VERSION`: must fit Unsloth upper bound.
- `PEFT_VERSION`, `BITSANDBYTES_VERSION`, `TENSORBOARD_VERSION`, `JUPYTERLAB_VERSION`, `IPYKERNEL_VERSION`.

### Unsloth training

`import unsloth` first, before `trl`, `transformers`, `peft`. Then TRL trainers (`SFTTrainer`, `DPOTrainer`, others) use Unsloth kernels.

- Model: `FastLanguageModel.from_pretrained`. LoRA: `FastLanguageModel.get_peft_model`.
- Pass model + tokenizer to TRL trainer with normal config (`SFTConfig`, `DPOConfig`).
- Compiled code → `unsloth_compiled_cache` in working dir.

### Training metrics

TensorBoard, local files, no external service.

1. Trainer config `report_to="tensorboard"`. Metrics → `<output dir>/runs`.
2. `llm-lab jobs ssh-config <name> > <name>.ssh`.
3. `tensorboard --logdir <output dir>/runs --port 6006` in `ssh -F <name>.ssh <name>`.
4. `ssh -F <name>.ssh -N -L 6006:127.0.0.1:6006 <name>`, open `http://127.0.0.1:6006`.

## Publishing

Publish workflow → PyPI. Version workflow starts it after each merged PR. Also on GitHub release, or Actions tab. Trusted publishing: PyPI needs publisher for this repo, `publish.yml`, environment `pypi`.
