# llm-lab

llm-lab runs jobs on rented Vast.ai GPU instances and manages their lifecycle. A job needs only a Docker image. You copy your code to the instance over SSH and run it there, or the manifest gives a command that the instance runs. All other steps, such as model serving, input download and output upload, are code of the job.

## Package

The repository holds one Python package. Its name on PyPI is `llm-lab-runtime`, and its import name is `llm_lab`. The package holds the command-line tool `llm-lab`, which runs on your machine.

The directory `router` holds a Rust program, `llm-lab-router`. It is part of the `llm-lab-vllm` image and not of the PyPI package. See [Model router](#model-router).

The code of a job is not part of this repository. See [Code of a job](#code-of-a-job).

## Job manifest

A job manifest is a YAML file with these fields:

- `name`: the job name.
- `image`: the Docker image.
- `command`: an optional command and its arguments. Without a command, the instance starts `sshd` and waits.
- `environment`: optional environment variables.
- `secret_environment`: optional environment variables whose values llm-lab reads on your machine. See [Job secrets](#job-secrets).
- `disk_gb`: the disk size.
- `after_command`: an optional command that runs on the instance after the command ends. It needs a `command`. See [Command after the job](#command-after-the-job).

The manifest does not select the machine. You give a Vast.ai offer ID to `llm-lab jobs submit`. An offer ID is valid only for a short time, so it is not a field of the manifest.

`schemas/job.schema.json` is the JSON schema of a manifest. To let your IDE validate a manifest, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/job.schema.json` on the first line of the manifest, or write the schema to a local file with `llm-lab jobs schema`. After you change the manifest model, run `llm-lab jobs schema > schemas/job.schema.json`. A test fails when the file is out of date.

### Job secrets

`secret_environment` maps each variable on the instance to a source on your machine:

```yaml
secret_environment:
  HF_TOKEN:
    keyring: {service: huggingface, username: token}
  WANDB_API_KEY:
    env: WANDB_API_KEY
```

- `keyring`: llm-lab reads the keyring entry with this service and username. The `keyring` program sets an entry: `keyring set <service> <username>`.
- `env`: llm-lab reads this environment variable of the shell that runs `llm-lab jobs submit`.

llm-lab stores no job secret. `llm-lab jobs submit` reads only the secrets that the manifest names. If a value is missing or empty, the command fails before it sends a request to Vast.ai.

The values reach the instance as environment variables, and the instance runs on a machine that you do not control. Use tokens with a narrow scope and a short lifetime.

### Command after the job

`after_command` is a command that the instance runs one time after the command ends. It runs when the command exits with code 0 and when it exits with another code. It runs on the instance, so it also runs when your machine is off. A typical use is an upload of the results to a bucket or another storage.

- The variable `LLM_LAB_JOB_EXIT_CODE` holds the exit code of the command. The after_command also gets the `environment` and `secret_environment` of the job.
- llm-lab sets no time limit. A job that needs one writes the `timeout` program in its own command. The after_command still runs after `timeout` stops the command.
- The exit code of the after_command does not change the result of the job. Its output goes to the instance log.
- If the container restarts while the after_command runs, the after_command does not start again.
- A job that must end its own instance can call the Vast.ai API from its after_command. Vast.ai sets `CONTAINER_ID` and `CONTAINER_API_KEY` in the container.

## Code of a job

llm-lab does not copy code to the instance. The job gets its code in one of these ways:

- You copy the code with your own `rsync` or `scp` and the SSH config block from `llm-lab jobs ssh-config`, and you run it in a shell from `ssh`. See [SSH access](#ssh-access). A manifest without a command fits this use.
- The image holds the code.
- The command downloads the code. The llm-lab images hold `uv`, so the command can be `uv run --no-project --with <wheel or URL> -- <command>`.

With the first and the last way, a change to the code needs no new image.

## Finding an offer

Use the Vast.ai CLI to find an offer. This command prints the offer with the lowest hourly price as JSON, and `jq` prints its ID:

```shell
vastai search offers 'gpu_name=RTX_4090 num_gpus=1 reliability>=0.98 direct_port_count>=1 cuda_vers>=13.2' -o 'dph' --storage 40 --limit 1 --raw | jq '.[0].id'
```

The query must hold `direct_port_count>=1` and `cuda_vers>=13.2`:

- `direct_port_count>=1`: the container runs `sshd` on a port that Vast.ai maps to a public port. llm-lab uses that port for SSH.
- `cuda_vers>=13.2`: the images use CUDA 13.2, so the driver of the host must support CUDA 13.2 or newer.

Other query fields:

- `gpu_name`: the GPU model. Write spaces as underscores, as in `gpu_name=RTX_4090`. For a list of models, use `gpu_name in ["RTX 4090", "RTX 3090"]`.
- `num_gpus` and `gpu_ram`: the GPU count and the VRAM of each GPU.
- `reliability`: the reliability score of the host, from 0 to 1.
- `dph`: the hourly price in dollars.
- `geolocation`: the country of the host, as in `geolocation notin [CN]`.
- `duration`: the time in days that the host stays available for rent.
- `inet_down_cost`: the price of internet download traffic in dollars per GB.

`--storage <GiB>` sets the disk size for the price. Give the `disk_gb` of the manifest. Run `vastai search offers --help` for all fields.

## Run one command

No manifest. No offer ID. Command after `--`.

```shell
llm-lab jobs run --image ghcr.io/estasney/llm-lab-unsloth:<tag> --gpu RTX_4090,L40S --timeout 2h --secret HF_TOKEN -- python train.py
```

1. Search: `--gpu` (comma = any), `--gpus`, `--disk`, `--min-reliability`, `--min-cuda`, direct port.
2. Pick in list. Arrows, Enter. `s`: sort by price, perf/$, reliability, download. Ctrl+C: rent nothing. `--limit`: rows, 20.
   - `--offer <ID>`: no search, no list.
   - `--best`: top row, no list.
   - No terminal: need `--offer` or `--best`.
3. Submit. `--env NAME=VALUE`. `--secret NAME`: local env var. `--name`: default `run-<random>`.
4. Print log. Poll every `LLM_LAB_JOB_POLL_SECONDS` (15).
5. Destroy. Exit with command code.

- `--timeout`: `timeout` on instance. Works with laptop off. Exit 124. Instance stays.
- Ctrl+C during log: destroy.
- Vast error during log: instance stays. Use `status`, `destroy`.
- `--keep`: keep instance after. For `ssh-config` copy.
- `--detach`: print instance ID, return.

## Lifecycle

llm-lab keeps no record of jobs. The Vast.ai label of an instance is `llm-lab-job-<name>`, and each command finds the instance of a job by that label. `vastai show instances` lists all your instances.

- `llm-lab jobs submit <manifest> --offer <offer ID>` rents the offer and prints the instance ID. It refuses a job name that has an instance. If Vast.ai does not rent the offer, the command fails and leaves no instance. Find a new offer and submit again.
- `llm-lab jobs status <name>` prints one line about what Vast.ai shows: `absent`, `running instance=<ID>`, `finished instance=<ID> exit_code=<code>`, or `halted instance=<ID> state=<Vast.ai state>` when the instance stopped before its log had an exit code. The instance writes the exit code to its log when the command ends, before the after_command starts. A job without a command has no exit code, so the line is `running instance=<ID>` while the instance runs. The command changes nothing.
- `llm-lab jobs destroy <name>` destroys each instance of the job and deletes its SSH keys. The after_command does not run if it has not started.

The instance costs money until you run `llm-lab jobs destroy <name>`. It stays up after the command and the after_command end, and a job without a command never ends by itself.

`llm-lab jobs status` exits with code 0 when it can report, also when the command of the job failed. It exits with code 1 when it cannot report, for example when Vast.ai returns an error or when the job has more than one instance.

Each command prints its result to stdout and each other message, such as an error, to stderr.

## SSH access

Each job gets a throwaway SSH key pair and a throwaway host key when you submit it. The instance receives the public half of your key and the private half of its host key. Your machine keeps the private key and pins the host key under `~/.local/state/llm-lab/access/<job name>`. `llm-lab jobs destroy` deletes them. The container runs `sshd` on port 2222, and Vast.ai maps that port to a public port, so the offer of a job must have direct ports.

`llm-lab jobs ssh-config <name>` prints an SSH config block for the instance of the job. The block has the host name `<name>`, the mapped port, the user `root`, the key and the pinned host key. Use it with your own `ssh` and `rsync`:

```shell
llm-lab jobs ssh-config train > train.ssh
ssh -F train.ssh train
ssh -F train.ssh -N -L 8000:127.0.0.1:8000 train
rsync -e "ssh -F train.ssh" -a train:/workspace/output/ ./output/
```

The default access directory is `~/.local/state/llm-lab/access`. Set `LLM_LAB_JOB_ACCESS_DIR` to use a different directory. The block holds absolute paths.

llm-lab does not run `ssh`. Your machine needs `ssh` only for the commands that you run with the block.

## Remote vLLM server

A remote vLLM server is a job whose command is `vllm serve`. vLLM listens only on the loopback interface of the instance, so the instance opens no public port for it. Your machine reaches it through an SSH port forward.

1. Write a manifest with the `llm-lab-vllm` image and a command such as `[vllm, serve, <model>, --host, 127.0.0.1, --port, "8000"]`. The server does not end by itself, so the instance runs and costs money until you run `llm-lab jobs destroy <name>`.
2. Run `llm-lab jobs submit <manifest> --offer <offer ID>`. See [Finding an offer](#finding-an-offer).
3. Run `llm-lab jobs ssh-config <name> > <name>.ssh`, then `ssh -F <name>.ssh -N -L 8000:127.0.0.1:8000 <name>`. The forward runs until you press Ctrl+C.
4. Send requests to `http://127.0.0.1:8000/v1`. The requests fail until vLLM has loaded the model.
5. Run `llm-lab jobs destroy <name>` when you do not need the server.

## Model router

One `vllm serve` process serves one model. `llm-lab-router` is an HTTP proxy in the `llm-lab-vllm` image that gives many models one address. It starts one `vllm serve` process for each loaded model and sends each request to the process of its model. Its commands follow the router mode of llama.cpp.

### Start

Set `LLM_LAB_ROUTER_CONFIG` in the `environment` of the manifest. The value is the configuration as JSON. The entrypoint of the `llm-lab-vllm` image then starts the router beside the command of the job, for example beside `jupyter-lab`.

```yaml
environment:
  LLM_LAB_ROUTER_CONFIG: >-
    {"models_max": 2,
     "models": {
       "small": {"model": "<repository>", "args": ["--gpu-memory-utilization", "0.3"]},
       "large": {"model": "<repository>", "args": ["--gpu-memory-utilization", "0.55"]}}}
```

Send requests to `http://127.0.0.1:8000/v1` with the model name `small` or `large`. The router does not restart after it stops. It writes its messages to the instance log.

To start the router yourself, run `llm-lab-router <config.json>`.

### Configuration

- `models`: an object from model name to model settings. It must hold one model or more. Requests use the model name.
  - `model`: the Hugging Face repository or the path. Default: the model name.
  - `args`: more arguments of `vllm serve` for this model.
  - `load_on_startup`: the router loads the model when it starts. Default: `false`.
- `models_max`: the largest number of models that are loaded at the same time. Default: 1.
- `autoload`: a request for a model that is not loaded loads it. Default: `true`.
- `args`: arguments of `vllm serve` for each model.
- `listen`: the address of the router. Default: `127.0.0.1:8000`.
- `backend_port_base`: the model at position N of the sorted model names listens on this port plus N. Default: 8100.
- `load_timeout_seconds`: the load fails when vLLM is not ready after this time. The time includes the model download. Default: 1800.
- `stop_timeout_seconds`: the router sends SIGKILL when the process has not ended this long after SIGTERM. Default: 10.
- `log_dir`: the output of each vLLM process goes to a file of its model in this directory. `GET /models` shows the path of the file. Default: `/var/log/llm-lab-router`.
- `max_request_bytes`: the largest request body. Default: 64 MiB.
- `command`: the program that the router starts for a model. Default: `["vllm", "serve"]`.

The router refuses a configuration with an unknown key.

`models_max` counts processes and not GPU memory. Each vLLM process reserves the share of the GPU memory that `--gpu-memory-utilization` gives, and the vLLM default is 0.9. With `models_max` above 1, set the share of each model so that the shares of the loaded models fit.

### Commands

- `GET /models` and `GET /v1/models`: the models and the `status` of each. `status.value` is `unloaded`, `loading`, `loaded` or `unloading`, `status.args` is the command of the process, and `status.log` is the path of its log file. After a load that failed, the status also holds `failed`, `exit_code` and `message`.
- `POST /models/load` with the body `{"model": "<name>"}`: loads the model.
- `POST /models/unload` with the same body: stops the process of the model after its requests in flight have ended.
- `GET /health`: answers 200 when the router runs.

The two `POST` commands answer `{"success": true}` at once. With `?wait=true`, they answer after the model is loaded or after its process has ended.

The router forwards each other request to the process of its model and streams the answer. The `model` field of a JSON body names the model. A request without that field, such as `GET /metrics` or a multipart upload, names the model in the query: `?model=<name>`. `?autoload=true` or `?autoload=false` replaces the `autoload` setting for one request.

A request for a model that is not ready waits until the model is loaded. Set a client timeout that is longer than the load time.

### Which model stops

A model is idle when no request uses it and no request waits for it. When `models_max` models are loaded and a request needs a different model, the router stops the idle model that was used least recently. It does not stop a model that is not idle, so the request waits until a model becomes idle. If the requests for the loaded models never stop, the request for the different model waits without an end. Set `models_max` to the number of models that get requests at the same time.

### Errors

An error is a JSON object with the fields `error.message`, `error.type` and `error.code`.

- 400: the request names no model.
- 404: the configuration has no model with that name.
- 409: the model is not loaded, and autoload is off.
- 500: the load of the model failed. `GET /models` and the log file of the model show the cause.
- 502: the vLLM process did not answer.
- 503: the router stops.

### Development

`make check-router` runs the formatter, the linter and the tests of the router. The tests start the router with the stub backend of `router/examples/stub_backend.rs`, so they need no GPU. `router/rust-toolchain.toml` holds the Rust version for the checks and for the image build.

## Notebook session

A notebook session is a job whose command is `jupyter-lab`. Each image holds JupyterLab in an environment of its own, and a kernel that runs in the environment of the image: `vLLM` in `llm-lab-vllm` and `Unsloth` in `llm-lab-unsloth`. JupyterLab listens only on the loopback interface of the instance, and your machine reaches it through an SSH port forward.

1. Write a manifest with one of the two images and the command `[jupyter-lab, --ip, 127.0.0.1, --port, "8888", --no-browser, --allow-root, --ServerApp.root_dir=/workspace]`. JupyterLab does not end by itself, so the instance runs and costs money until you run `llm-lab jobs destroy <name>`.
2. Run `llm-lab jobs submit <manifest> --offer <offer ID>`. See [Finding an offer](#finding-an-offer).
3. Run `llm-lab jobs ssh-config <name> > <name>.ssh`.
4. Run `jupyter-server list` in a shell from `ssh -F <name>.ssh <name>`. The command prints the URL of the server with its token.
5. Run `ssh -F <name>.ssh -N -L 8888:127.0.0.1:8888 <name>`, and open the URL from step 4.
6. Run `llm-lab jobs destroy <name>` when you do not need the session.

PyCharm and VS Code can also connect to the URL from step 4 as a remote Jupyter server. The notebook files then stay on your machine, and the cells run on the instance.

## Setup

1. Install the tool with `uv tool install llm-lab-runtime`, or run `uv sync` in a clone of this repository.
2. Run `llm-lab secrets set VAST_API_KEY`. The Vast.ai API key is the only secret that llm-lab keeps in the keyring. A job reads its secrets from the sources that its manifest names. See [Job secrets](#job-secrets).

The images use CUDA 13.2. Rent only offers whose driver supports CUDA 13.2 or newer, with `cuda_vers>=13.2` in the query. See [Finding an offer](#finding-an-offer).

## Images

The directory `docker` holds one Dockerfile for each image. The images hold the parts that change slowly. They hold no llm-lab code and no job code.

- `llm-lab-vllm` holds vLLM in `/opt/vllm` and `llm-lab-router`. See [Model router](#model-router).
- `llm-lab-unsloth` holds the training stack (Unsloth, TRL, PEFT and bitsandbytes) and TensorBoard in `/opt/unsloth`.

The two images start from the `base` image and share its layers: the CUDA toolkit, uv, one Python version, `sshd`, `rsync` and JupyterLab. The environment of each image is first on the `PATH`.

JupyterLab is a uv tool in `/opt/uv-tools`, apart from the two environments. Each environment holds only `ipykernel`, and its kernel specification is in `/usr/local/share/jupyter/kernels`.

`docker/router/Dockerfile` builds `llm-lab-router` on the base image, and the vLLM image copies the program from that build.

`docker-bake.hcl` connects the Dockerfiles and holds each version. A Dockerfile has no default versions, so build an image only with `docker buildx bake`.

The Image workflow builds the targets `vllm` and `unsloth` and pushes them to `ghcr.io/estasney/llm-lab-vllm` and `ghcr.io/estasney/llm-lab-unsloth` with the tags `<commit SHA>`, `<version tag>` and `latest` for each new version.

To build an image yourself, run this from the repository root with the target `vllm` or `unsloth`:

```sh
docker buildx bake <target> --set "<target>.tags=<registry>/llm-lab-<target>:<tag>"
```

An environment variable with the name of a bake variable replaces its value. The bake variables:

- `CUDA_IMAGE`: the parent image. It is a CUDA devel image, because vLLM compiles GPU kernels at runtime with `nvcc`.
- `UV_IMAGE`: the image that supplies uv.
- `RUSTUP_VERSION` and `RUSTUP_SHA256`: the rustup installer for the build of `llm-lab-router`, and its checksum.
- `PYTHON_VERSION`: the Python version, which uv installs.
- `VLLM_COMMIT`: the vLLM commit on `main`. The build installs the wheel that vLLM publishes for that commit and `TORCH_BACKEND`.
- `TORCH_BACKEND`: the PyTorch build. It must match the CUDA version of `CUDA_IMAGE`. The vLLM Dockerfile of each version names that CUDA version.
- `UNSLOTH_VERSION`: `unsloth` and `unsloth_zoo`. `TRL_VERSION` must fit its bound.
- `TRL_VERSION`, `PEFT_VERSION` and `BITSANDBYTES_VERSION`: the versions of the training stack.
- `TENSORBOARD_VERSION`: the TensorBoard version.
- `JUPYTERLAB_VERSION` and `IPYKERNEL_VERSION`: the versions of JupyterLab and of the kernel package in each environment.

### Training metrics

The `llm-lab-unsloth` image holds TensorBoard, which reads the metrics from files on the instance and uses no external service.

1. Set `report_to="tensorboard"` in the trainer config. The trainer writes the losses and the evaluation metrics to the directory `runs` in its output directory.
2. Run `llm-lab jobs ssh-config <name> > <name>.ssh`.
3. Run `tensorboard --logdir <output directory>/runs --port 6006` in a shell from `ssh -F <name>.ssh <name>`.
4. Run `ssh -F <name>.ssh -N -L 6006:127.0.0.1:6006 <name>`, and open `http://127.0.0.1:6006`.

### Unsloth training

- `import unsloth` before `trl`, `transformers`, `peft`. TRL trainers (`SFTTrainer`, `DPOTrainer`) then use Unsloth.
- Model: `FastLanguageModel.from_pretrained`. LoRA: `FastLanguageModel.get_peft_model`.
- Compiled code goes to `unsloth_compiled_cache` in working dir.

## Publishing

The Publish workflow builds the package and uploads it to PyPI. The Version workflow starts it for the new version tag after each merged pull request. It also starts when you publish a GitHub release, and you can run it from the Actions tab. It uses PyPI trusted publishing, so the PyPI project needs a trusted publisher for this repository, the workflow `publish.yml` and the environment `pypi`.
