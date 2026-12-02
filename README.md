# llm-lab

llm-lab runs jobs on rented Vast.ai GPU instances and manages their lifecycle. A job needs only a Docker image and a command. All other steps, such as model serving, input download and output upload, are code of the job.

## Package

The repository holds one Python package. Its name on PyPI is `llm-lab-runtime`, and its import name is `llm_lab`:

- The command-line tool `llm-lab` runs on your machine.
- The package `llm_lab.runtime` holds code that jobs can use on the instance. `llm_lab.runtime.inference` holds vLLM serving and the chat model for graph nodes, and its dependencies are in the extra `inference`.

The code of a job is not part of this repository. A job gets its code by itself. See [Code of a job](#code-of-a-job).

## Job manifest

A job manifest is a YAML file with these fields:

- `name`: the job name.
- `image`: the Docker image.
- `command`: the command and its arguments.
- `environment` and `secret_environment`: optional environment variables and names of secrets.
- `disk_gb` and `ttl_seconds_after_finished`: the disk size, and the time that the instance stays after the command and the after_command end.
- `max_lifetime_seconds`: optional time limit for the command. When the limit ends, the instance stops the command, and the job reports the exit code 124.
- `after_command` and `after_command_timeout_seconds`: an optional command that runs on the instance after the command ends, and its optional time limit. See [Command after the job](#command-after-the-job).

The manifest does not select the machine. You give a Vast.ai offer ID to `llm-lab jobs submit`. An offer ID is valid only for a short time, so it is not a field of the manifest.

`schemas/job.schema.json` is the JSON schema of a manifest. To let your IDE validate a manifest, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/job.schema.json` on the first line of the manifest, or write the schema to a local file with `llm-lab jobs schema`. After you change the manifest model, run `llm-lab jobs schema > schemas/job.schema.json`. A test fails when the file is out of date.

### Command after the job

`after_command` is a command that the instance runs one time after the command ends. It runs when the command exits with code 0, when it exits with another code, and when `max_lifetime_seconds` stops it. It runs on the instance, so it also runs when your machine is off. A typical use is an upload of the results to a bucket or another storage.

- The variable `LLM_LAB_JOB_EXIT_CODE` holds the exit code of the command. The after_command also gets the `environment` and `secret_environment` of the job.
- `after_command_timeout_seconds` is an optional time limit for the after_command. When the limit ends, the instance stops the after_command. Without it, the after_command has no time limit. The field needs an `after_command`.
- The exit code of the after_command does not change the result of the job. Its output goes to the instance log.
- The instance writes the exit code of the job to the log only after the after_command ends. Until then, `llm-lab jobs status` reports the job as running and does not destroy the instance.
- If the container restarts while the after_command runs, the after_command does not start again.

## Code of a job

llm-lab does not copy code to the instance. The instance runs the command of the manifest as written. The image must hold the code of the job, or the command must download it.

The llm-lab images hold `uv`, so the command can download and run code with uv, for example `uv run --no-project --with <wheel or URL> -- <command>`. uv installs the package and its dependencies before the command starts. If the job uses `llm_lab.runtime.inference`, the package must depend on `llm-lab-runtime[inference]`.

A change to the code of a job then needs no new image.

## Finding an offer

Use the Vast.ai CLI to find an offer. This command prints the offer with the lowest hourly price as JSON, and `jq` prints its ID:

```shell
vastai search offers 'gpu_name=RTX_4090 num_gpus=1 reliability>=0.98 direct_port_count>=1 cuda_vers>=13' -o 'dph' --storage 40 --limit 1 --raw | jq '.[0].id'
```

The query must hold `direct_port_count>=1` and `cuda_vers>=13`:

- `direct_port_count>=1`: the container runs `sshd` on a port that Vast.ai maps to a public port. llm-lab uses that port for SSH.
- `cuda_vers>=13`: the images use CUDA 13.0, so the driver of the host must support CUDA 13.0 or newer.

Other query fields:

- `gpu_name`: the GPU model. Write spaces as underscores, as in `gpu_name=RTX_4090`. For a list of models, use `gpu_name in ["RTX 4090", "RTX 3090"]`.
- `num_gpus` and `gpu_ram`: the GPU count and the VRAM of each GPU.
- `reliability`: the reliability score of the host, from 0 to 1.
- `dph`: the hourly price in dollars.
- `geolocation`: the country of the host, as in `geolocation notin [CN]`.
- `duration`: the time in days that the host stays available for rent.
- `inet_down_cost`: the price of internet download traffic in dollars per GB.

`--storage <GiB>` sets the disk size for the price. Give the `disk_gb` of the manifest. Run `vastai search offers --help` for all fields.

## Lifecycle

1. `llm-lab jobs submit <manifest> --offer <offer ID>` rents the offer and records the job. If Vast.ai does not rent the offer, the job is aborted. Find a new offer and submit again.
2. The job writes its exit code to the instance log. When the job has an `after_command`, the instance writes the exit code after the after_command ends. Run `llm-lab jobs status <name>` to record the result and destroy the instance. If you do not run the command, the instance destroys itself after `ttl_seconds_after_finished`.
3. `llm-lab jobs list`, `llm-lab jobs history <name>` and `llm-lab jobs sync` show and refresh the recorded jobs.

## Stopping a job and SSH access

Each job gets a throwaway SSH key pair and a throwaway host key when you submit it. The instance receives the public half of your key and the private half of its host key. Your machine keeps the private key and pins the host key under `.llm-lab/access/<job name>`, and llm-lab deletes them when the job finishes. The container runs `sshd` on port 2222, and Vast.ai maps that port to a public port, so the offer of a job must have direct ports.

- `llm-lab jobs ssh <name>` opens a shell on the instance of a running job.
- `llm-lab jobs destroy <name>` destroys the instance at once. The after_command of the job does not run.

Your machine needs `ssh` for `llm-lab jobs ssh` and `llm-lab jobs forward`.

## Remote vLLM server

A remote vLLM server is a job whose command is `vllm serve`. vLLM listens only on the loopback interface of the instance, so the instance opens no public port for it. Your machine reaches it through an SSH port forward that uses the throwaway key and the pinned host key of the job.

1. Write a manifest with the `llm-lab-vllm` image and a command such as `[vllm, serve, <model>, --host, 127.0.0.1, --port, "8000"]`, and set `max_lifetime_seconds`. The server does not end by itself, so the limit is the control that stops the cost when your machine is off.
2. Run `llm-lab jobs submit <manifest> --offer <offer ID>`. See [Finding an offer](#finding-an-offer).
3. Run `llm-lab jobs forward <name>`. The command forwards `127.0.0.1:8000` on your machine to port 8000 on the instance until you press Ctrl+C. Use `--remote-port` and `--local-port` for other ports, or set `LLM_LAB_JOB_FORWARD_REMOTE_PORT` and `LLM_LAB_JOB_FORWARD_LOCAL_PORT` to change the defaults.
4. Send requests to `http://127.0.0.1:8000/v1`. The requests fail until vLLM has loaded the model.
5. Run `llm-lab jobs destroy <name>` when you do not need the server.

When `max_lifetime_seconds` ends, the instance stops vLLM, the job reports the exit code 124, and the instance destroys itself after `ttl_seconds_after_finished`. The limit starts when the command starts, so it does not include the time that Vast.ai needs to pull the image.

## Notebook session

A notebook session is a job whose command is `jupyter-lab`. Each image holds JupyterLab in an environment of its own, and a kernel that runs in the environment of the image: `vLLM` in `llm-lab-vllm` and `TRL` in `llm-lab-trl`. JupyterLab listens only on the loopback interface of the instance, and your machine reaches it through an SSH port forward.

1. Write a manifest with one of the two images and the command `[jupyter-lab, --ip, 127.0.0.1, --port, "8888", --no-browser, --allow-root, --ServerApp.root_dir=/workspace]`, and set `max_lifetime_seconds`. JupyterLab does not end by itself, so the limit is the control that stops the cost when your machine is off.
2. Run `llm-lab jobs submit <manifest> --offer <offer ID>`. See [Finding an offer](#finding-an-offer).
3. Run `jupyter-server list` in a shell from `llm-lab jobs ssh <name>`. The command prints the URL of the server with its token.
4. Run `llm-lab jobs forward <name> --remote-port 8888 --local-port 8888`, and open the URL from step 3.
5. Run `llm-lab jobs destroy <name>` when you do not need the session.

PyCharm and VS Code can also connect to the URL from step 3 as a remote Jupyter server. The notebook files then stay on your machine, and the cells run on the instance.

## Setup

1. Install the tool with `uv tool install llm-lab-runtime`, or run `uv sync` in a clone of this repository.
2. Run `llm-lab db upgrade` to create the job database.
3. Run `llm-lab secrets set VAST_API_KEY`. Run `llm-lab secrets set HF_TOKEN` if a job lists `HF_TOKEN` in `secret_environment`. Use a fine-grained token, because the instance runs on a machine that you do not control.

The images use CUDA 13.0. Rent only offers whose driver supports CUDA 13.0 or newer, with `cuda_vers>=13` in the query. See [Finding an offer](#finding-an-offer).

## Images

`docker/base/Dockerfile` builds two images that hold the parts that change slowly. They hold no llm-lab code and no job code.

- `llm-lab-vllm` holds vLLM in `/opt/vllm`.
- `llm-lab-trl` holds the training stack (TRL, PEFT and bitsandbytes) and TensorBoard in `/opt/trl`.

The two images share the layers of the `base` stage: the CUDA toolkit, uv, one Python version, `sshd`, `rsync` and JupyterLab. The environment of each image is first on the `PATH`.

JupyterLab is a uv tool in `/opt/uv-tools`, apart from the two environments. Each environment holds only `ipykernel`, and its kernel specification is in `/usr/local/share/jupyter/kernels`.

The Image workflow builds the targets `vllm` and `trl` and pushes them to `ghcr.io/estasney/llm-lab-vllm:<commit SHA>` and `ghcr.io/estasney/llm-lab-trl:<commit SHA>` when a commit on `main` changes the Dockerfile. You can also run the workflow from the Actions tab.

To build an image yourself, run this from the repository root with the target `vllm` or `trl`:

```sh
docker build -f docker/base/Dockerfile --target <target> -t <registry>/llm-lab-<target>:<tag> .
```

The build args:

- `CUDA_IMAGE`: the parent image. It is a CUDA devel image, because vLLM compiles GPU kernels at runtime with `nvcc`.
- `UV_IMAGE`: the image that supplies uv.
- `PYTHON_VERSION`: the Python version, which uv installs.
- `VLLM_VERSION`: the vLLM version.
- `TORCH_BACKEND`: the PyTorch build. It must match the CUDA version of `CUDA_IMAGE`. The vLLM Dockerfile of each version names that CUDA version.
- `TRL_VERSION`, `PEFT_VERSION` and `BITSANDBYTES_VERSION`: the versions of the training stack.
- `TENSORBOARD_VERSION`: the TensorBoard version.
- `JUPYTERLAB_VERSION` and `IPYKERNEL_VERSION`: the versions of JupyterLab and of the kernel package in each environment.

### Training metrics

The `llm-lab-trl` image holds TensorBoard, which reads the metrics from files on the instance and uses no external service.

1. Run `trl` with `--report_to tensorboard`. The trainer writes the losses and the evaluation metrics to the directory `runs` in its output directory.
2. Run `tensorboard --logdir <output directory>/runs --port 6006` in a shell from `llm-lab jobs ssh <name>`.
3. Run `llm-lab jobs forward <name> --remote-port 6006 --local-port 6006`, and open `http://127.0.0.1:6006`.

## Publishing

The Publish workflow builds the package and uploads it to PyPI. The Version workflow starts it for the new version tag after each merged pull request. It also starts when you publish a GitHub release, and you can run it from the Actions tab. It uses PyPI trusted publishing, so the PyPI project needs a trusted publisher for this repository, the workflow `publish.yml` and the environment `pypi`.
