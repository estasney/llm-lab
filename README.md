# llm-lab

llm-lab runs jobs on rented Vast.ai GPU instances and manages their lifecycle. A job needs only a Docker image and a command. All other steps, such as model serving, input download and output upload, are code of the job.

## Package

The repository holds one Python package. Its name on PyPI is `llm-lab-runtime`, and its import name is `llm_lab`:

- The command-line tool `llm-lab` runs on your machine.
- The module `llm_lab.runtime` holds code that jobs can use on the instance, such as vLLM serving and the chat model for graph nodes. Its dependencies are in the extra `runtime`.

The code of a job is not part of this repository. A job is a Python project of your own, in a directory or a repository of your own.

## Job manifest

A job manifest is a YAML file with these fields:

- `name`: the job name.
- `image`: the Docker image.
- `command`: the command and its arguments.
- `project`: optional directory of the Python project that holds the code of the job. A relative path starts at the directory of the manifest file.
- `environment` and `secret_environment`: optional environment variables and names of secrets.
- `disk_gb`, `ttl_seconds_after_finished` and `placement`: the disk size, the time that the instance stays after the command ends, and the GPU request or the offer.
- `artifacts_directory`: optional directory on the instance that `llm-lab jobs destroy` downloads.

Without `project`, the command runs as written and the image must hold all code.

`schemas/job.schema.json` is the JSON schema of a manifest. To let your IDE validate a manifest, put `# yaml-language-server: $schema=https://raw.githubusercontent.com/estasney/llm-lab/main/schemas/job.schema.json` on the first line of the manifest, or write the schema to a local file with `llm-lab jobs schema`. After you change the manifest model, run `llm-lab jobs schema > schemas/job.schema.json`. A test fails when the file is out of date.

## Jobs with a project

Keep the manifest in the project of the job. If the job uses `llm_lab.runtime`, add `llm-lab-runtime[runtime]` to the dependencies of the project.

When the manifest has a `project`, `llm-lab jobs submit` does these steps:

1. It builds a wheel of the project with `uv build` into `.llm-lab/builds/<job name>`.
2. It rents the instance and waits until the instance accepts SSH connections.
3. It copies the wheel with rsync to `/workspace/code` on the instance.
4. The instance runs `uv run --no-project --with <wheel> -- <command>`. uv installs the wheel and its dependencies before the command starts, so the command can be a script of the project or a `python -m` call.

A change to the code of a job needs no new image. The job record stores the SHA-256 digest of the wheel as `code_digest`.

The wheel holds only the files that the build backend of the project includes. The instance resolves the dependencies from the metadata of the wheel, so it does not use the lock file of the project. Give exact versions in the dependencies of the project if a job must use them.

To log the progress of a set of rows, request `ProgressReporterDep` from `llm_lab.runtime.deps` and process the rows in `async with reporter.track(label, total) as tracker`. Call `tracker.record_accepted()` or `tracker.record_rejected()` for each row. The reporter logs a start line, a line with the counts, the rate and the remaining time every `LLM_LAB_PROGRESS_INTERVAL_SECONDS` (default 30), and a final line when the block ends. The job must configure logging at the INFO level to show these lines.

If the wheel does not reach the instance in `LLM_LAB_JOB_CODE_TIMEOUT_SECONDS` (default 900), `jobs submit` destroys the instance and records the job as aborted. If your machine stops during the wait, the instance reports the exit code 124 after the same time and destroys itself after `ttl_seconds_after_finished`.

Your machine needs `uv`, `ssh` and `rsync`.

## Lifecycle

1. `llm-lab jobs submit <manifest>` rents the offer with the lowest price that fits the placement and records the job.
2. The job writes its exit code to the instance log. Run `llm-lab jobs status <name>` to record the result and destroy the instance. If you do not, the instance destroys itself after `ttl_seconds_after_finished`.
3. `llm-lab jobs list`, `llm-lab jobs history <name>` and `llm-lab jobs sync` show and refresh the recorded jobs.

## Stopping a job and SSH access

Each job gets a throwaway SSH key pair and a throwaway host key when you submit it. The instance receives the public half of your key and the private half of its host key. Your machine keeps the private key and pins the host key under `.llm-lab/access/<job name>`, and llm-lab deletes them when the job finishes. The container runs `sshd` on port 2222, and Vast.ai maps that port to a public port, so a job rents only offers that have direct ports.

- `llm-lab jobs ssh <name>` opens a shell on the instance of a running job.
- `llm-lab jobs destroy <name>` first downloads the artifacts directory of the job with rsync to `.llm-lab/downloads/<name>`, then destroys the instance. If the download fails, the instance keeps running. Add `--no-download` to destroy the instance at once.

## Setup

1. Install the tool with `uv tool install llm-lab-runtime`, or run `uv sync` in a clone of this repository.
2. Run `llm-lab db upgrade` to create the job database.
3. Run `llm-lab secrets set VAST_API_KEY`. Run `llm-lab secrets set HF_TOKEN` if a job lists `HF_TOKEN` in `secret_environment`. Use a fine-grained token, because the instance runs on a machine that you do not control.

Jobs rent only hosts whose driver supports CUDA 13.0 or newer, unless the placement sets another `min_cuda`.

## Base image

The base image holds the parts that change slowly: the CUDA toolkit, vLLM in `/opt/vllm`, uv, one Python version, `sshd` and `rsync`. It holds no llm-lab code and no job code.

The Image workflow builds `docker/base/Dockerfile` and pushes it to `ghcr.io/estasney/llm-lab-base:<commit SHA>` when a commit on `main` changes the Dockerfile. You can also run the workflow from the Actions tab.

To build the image yourself, run this from the repository root:

```sh
docker build -f docker/base/Dockerfile -t <registry>/llm-lab-base:<tag> .
```

The build args:

- `CUDA_IMAGE`: the parent image. It is a CUDA devel image, because vLLM compiles GPU kernels at runtime with `nvcc`.
- `UV_IMAGE`: the image that supplies uv.
- `PYTHON_VERSION`: the Python version, which uv installs.
- `VLLM_VERSION`: the vLLM version.
- `TORCH_BACKEND`: the PyTorch build. It must match the CUDA version of `CUDA_IMAGE`. The vLLM Dockerfile of each version names that CUDA version.

## Publishing

The Publish workflow builds the package and uploads it to PyPI. The Version workflow starts it for the new version tag after each merged pull request. It also starts when you publish a GitHub release, and you can run it from the Actions tab. It uses PyPI trusted publishing, so the PyPI project needs a trusted publisher for this repository, the workflow `publish.yml` and the environment `pypi`.
