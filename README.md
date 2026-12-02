# llm-lab

llm-lab runs jobs on rented Vast.ai GPU instances and manages their lifecycle. A job needs only a Docker image and a command. All other steps, such as model serving, input download and output upload, are code of the job.

## Package

The repository holds one Python package. Its name on PyPI is `llm-lab-runtime`, and its import name is `llm_lab`:

- The command-line tool `llm-lab` runs on your machine.
- The package `llm_lab.runtime` holds code that jobs can use on the instance. `llm_lab.runtime.inference` holds vLLM serving and the chat model for graph nodes, and its dependencies are in the extra `inference`. `llm_lab.runtime.training` holds DPO training of a LoRA adapter from an experiment file. It needs no extra, because it runs the `trl` program of the `llm-lab-trl` image.

The code of a job is not part of this repository. A job is a Python project of your own, in a directory or a repository of your own.

## Job manifest

A job manifest is a YAML file with these fields:

- `name`: the job name.
- `image`: the Docker image.
- `command`: the command and its arguments.
- `project`: optional directory of the Python project that holds the code of the job. A relative path starts at the directory of the manifest file.
- `environment` and `secret_environment`: optional environment variables and names of secrets.
- `disk_gb`, `ttl_seconds_after_finished` and `placement`: the disk size, the time that the instance stays after the command ends, and the GPU request or the offer.
- `artifacts_directory`: optional directory on the instance that `llm-lab jobs status`, `llm-lab jobs sync` and `llm-lab jobs destroy` download before they destroy the instance.
- `max_lifetime_seconds`: optional time limit for the command. When the limit ends, the instance stops the command, and the job reports the exit code 124.

Without `project`, the command runs as written and the image must hold all code.

A `placement` of kind `resources` needs `gpu_name`, `gpu_count` and `max_dollars_per_hour`. `gpu_name` is one GPU model or a list of GPU models, and with a list the host must have one of them. These fields are optional:

- `min_gpu_ram_gb`: minimum VRAM of each GPU.
- `min_compute_capability`: minimum CUDA compute capability. For FP16 tensor cores, use 7.0 (V100 and newer). For INT8 tensor cores, use 7.5 (RTX 20 series, T4 and newer). For native BF16 and TF32, use 8.0 (A100, RTX 30 series and newer). For native FP8, use 8.9 (RTX 40 series, L4, L40, H100 and newer). For native NVFP4, use 10.0 (B200, RTX 50 series).
- `min_reliability`: minimum reliability score of the host, from 0 to 1.
- `min_download_mbps` and `min_upload_mbps`: minimum network speed.
- `min_cpu_ram_gb`, `min_cpu_cores` and `min_disk_mb_per_second`: minimum host RAM, virtual CPU count and disk read speed.
- `order`: `price` (default) tries the offer with the lowest total hourly price first, and `performance_per_dollar` tries the offer with the highest deep learning performance per dollar first.

`schemas/job.schema.json` is the JSON schema of a manifest. To let your IDE validate a manifest, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/job.schema.json` on the first line of the manifest, or write the schema to a local file with `llm-lab jobs schema`. After you change the manifest model, run `llm-lab jobs schema > schemas/job.schema.json`. A test fails when the file is out of date.

## Jobs with a project

Keep the manifest in the project of the job. If the job uses `llm_lab.runtime.inference`, add `llm-lab-runtime[inference]` to the dependencies of the project.

When the manifest has a `project`, `llm-lab jobs submit` does these steps:

1. It builds a wheel of the project with `uv build` into `.llm-lab/builds/<job name>`.
2. It rents the instance and waits until the instance accepts SSH connections.
3. It copies the wheel with rsync to `/workspace/code` on the instance.
4. The instance runs `uv run --no-project --with <wheel> -- <command>`. uv installs the wheel and its dependencies before the command starts, so the command can be a script of the project or a `python -m` call.

A change to the code of a job needs no new image. The job record stores the SHA-256 digest of the wheel as `code_digest`.

The wheel holds only the files that the build backend of the project includes. The instance resolves the dependencies from the metadata of the wheel, so it does not use the lock file of the project. Give exact versions in the dependencies of the project if a job must use them.

If the wheel does not reach the instance in `LLM_LAB_JOB_CODE_TIMEOUT_SECONDS` (default 900), `jobs submit` destroys the instance and records the job as aborted. If your machine stops during the wait, the instance reports the exit code 124 after the same time and destroys itself after `ttl_seconds_after_finished`.

Your machine needs `uv`, `ssh` and `rsync`.

## Lifecycle

1. `llm-lab jobs submit <manifest>` rents the first offer that fits the placement, in the order that the placement sets, and records the job.
2. The job writes its exit code to the instance log. Run `llm-lab jobs status <name>` to record the result, download the artifacts directory and destroy the instance. If the download fails, the instance keeps running. If you do not run the command, the instance destroys itself after `ttl_seconds_after_finished`.
3. `llm-lab jobs list`, `llm-lab jobs history <name>` and `llm-lab jobs sync` show and refresh the recorded jobs.

## Stopping a job and SSH access

Each job gets a throwaway SSH key pair and a throwaway host key when you submit it. The instance receives the public half of your key and the private half of its host key. Your machine keeps the private key and pins the host key under `.llm-lab/access/<job name>`, and llm-lab deletes them when the job finishes. The container runs `sshd` on port 2222, and Vast.ai maps that port to a public port, so a job rents only offers that have direct ports.

- `llm-lab jobs ssh <name>` opens a shell on the instance of a running job.
- `llm-lab jobs destroy <name>` first downloads the artifacts directory of the job with rsync to `.llm-lab/downloads/<name>`, then destroys the instance. If the download fails, the instance keeps running. Add `--no-download` to destroy the instance at once.

## Remote vLLM server

A remote vLLM server is a job whose command is `vllm serve`. vLLM listens only on the loopback interface of the instance, so the instance opens no public port for it. Your machine reaches it through an SSH port forward that uses the throwaway key and the pinned host key of the job.

1. Write a manifest with the `llm-lab-vllm` image and a command such as `[vllm, serve, <model>, --host, 127.0.0.1, --port, "8000"]`, and set `max_lifetime_seconds`. The server does not end by itself, so the limit is the control that stops the cost when your machine is off.
2. Run `llm-lab jobs submit <manifest>`.
3. Run `llm-lab jobs forward <name>`. The command forwards `127.0.0.1:8000` on your machine to port 8000 on the instance until you press Ctrl+C. Use `--remote-port` and `--local-port` for other ports, or set `LLM_LAB_JOB_FORWARD_REMOTE_PORT` and `LLM_LAB_JOB_FORWARD_LOCAL_PORT` to change the defaults.
4. Send requests to `http://127.0.0.1:8000/v1`. The requests fail until vLLM has loaded the model.
5. Run `llm-lab jobs destroy <name> --no-download` when you do not need the server.

When `max_lifetime_seconds` ends, the instance stops vLLM, the job reports the exit code 124, and the instance destroys itself after `ttl_seconds_after_finished`. The limit starts when the command starts, so it does not include the time that Vast.ai needs to pull the image.

## Notebook session

A notebook session is a job whose command is `jupyter-lab`. Each image holds JupyterLab in an environment of its own, and a kernel that runs in the environment of the image: `vLLM` in `llm-lab-vllm` and `TRL` in `llm-lab-trl`. JupyterLab listens only on the loopback interface of the instance, and your machine reaches it through an SSH port forward.

1. Write a manifest with one of the two images and the command `[jupyter-lab, --ip, 127.0.0.1, --port, "8888", --no-browser, --allow-root, --ServerApp.root_dir=/workspace]`, and set `max_lifetime_seconds`. JupyterLab does not end by itself, so the limit is the control that stops the cost when your machine is off.
2. Run `llm-lab jobs submit <manifest>`.
3. Run `jupyter-server list` in a shell from `llm-lab jobs ssh <name>`. The command prints the URL of the server with its token.
4. Run `llm-lab jobs forward <name> --remote-port 8888 --local-port 8888`, and open the URL from step 3.
5. Run `llm-lab jobs destroy <name>` when you do not need the session.

PyCharm and VS Code can also connect to the URL from step 3 as a remote Jupyter server. The notebook files then stay on your machine, and the cells run on the instance.

## DPO training

A DPO job trains a LoRA adapter on preference pairs with the `trl dpo` program of the `llm-lab-trl` image. The job is a project of your own that holds an experiment file.

An experiment file is a YAML file with these sections:

- `model`: the base model on the Hugging Face Hub, its optional `revision` and its `quantization` (`none`, `8bit` or `4bit`).
- `dataset`: the source of the records. Its `kind` is `hub` for a Hub dataset, `bucket` for a file in a Hub bucket, or `local` for a file in the project.
- `columns`: optional names of the columns that hold the prompt, the chosen answer and the rejected answer.
- `adapter`: optional LoRA settings.
- `loss`: optional DPO settings.
- `optimization`: the learning rate, the number of epochs, the batch size and the `precision` (`bf16`, `fp16` or `fp32`).
- `evaluation`: the fraction of the records that the training holds out, and the number of steps between two evaluations.
- `output`: the directory on the instance that receives the result.

`schemas/dpo.schema.json` is the JSON schema of an experiment file, and `llm-lab dpo schema` prints it. To let your IDE validate an experiment file, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/dpo.schema.json` on its first line. After you change the experiment model, run `llm-lab dpo schema > schemas/dpo.schema.json`.

To run an experiment:

1. Add `llm-lab-runtime` to the dependencies of the project. Training needs no extra.
2. Put the experiment file in the package of the project, so that the wheel includes it. A `local` dataset file must be in the package too.
3. Add a module to the project that calls `llm_lab.runtime.training.dpo.trainer.run_experiment_file` with the path of the experiment file.
4. Write a job manifest with the `llm-lab-trl` image, a command that runs the module, and an `artifacts_directory` that is the `output.directory` of the experiment. List `HF_TOKEN` in `secret_environment` if the model, the dataset or the bucket is not public.
5. Run `llm-lab jobs submit <manifest>`.
6. Run `llm-lab jobs status <name>`. When the command has ended, llm-lab downloads the result to `.llm-lab/downloads/<name>` and then destroys the instance.

The output directory holds the adapter, the two pair splits in `pairs`, and one checkpoint for each epoch. The file `trainer_state.json` of a checkpoint holds the training losses and the evaluation losses.

With `output.upload`, the job uploads the output directory after the training. The `kind` is `hub` for a model repository, which the job creates if it does not exist, or `bucket` for a path in a Hub bucket that exists. The upload needs `HF_TOKEN` with write access.

## Setup

1. Install the tool with `uv tool install llm-lab-runtime`, or run `uv sync` in a clone of this repository.
2. Run `llm-lab db upgrade` to create the job database.
3. Run `llm-lab secrets set VAST_API_KEY`. Run `llm-lab secrets set HF_TOKEN` if a job lists `HF_TOKEN` in `secret_environment`. Use a fine-grained token, because the instance runs on a machine that you do not control.

Jobs rent only hosts whose driver supports CUDA 13.0 or newer, unless the placement sets another `min_cuda`.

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

If the output directory is in the `artifacts_directory` of the job, llm-lab downloads the metric files with the result, and a local TensorBoard can read them after the instance is destroyed.

## Publishing

The Publish workflow builds the package and uploads it to PyPI. The Version workflow starts it for the new version tag after each merged pull request. It also starts when you publish a GitHub release, and you can run it from the Actions tab. It uses PyPI trusted publishing, so the PyPI project needs a trusted publisher for this repository, the workflow `publish.yml` and the environment `pypi`.
