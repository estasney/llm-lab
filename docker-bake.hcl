variable "CUDA_IMAGE" {
  default = "nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63"
}

variable "UV_IMAGE" {
  default = "ghcr.io/astral-sh/uv:0.13.9@sha256:d3b601f0c7b118bc1753febf7c41cc80981df678445e0254284eecf84db79a7d"
}

variable "PYTHON_VERSION" {
  default = "3.12"
}

variable "JUPYTERLAB_VERSION" {
  default = "4.6.6"
}

variable "IPYKERNEL_VERSION" {
  default = "7.4.0"
}

# It must match the CUDA version of CUDA_IMAGE.
variable "TORCH_BACKEND" {
  default = "cu132"
}

variable "VLLM_COMMIT" {
  default = "2ad233060010b2223834719d44f8420214159746"
}

variable "UNSLOTH_VERSION" {
  default = "2026.12.1"
}

variable "TRL_VERSION" {
  default = "1.15.0"
}

variable "PEFT_VERSION" {
  default = "0.22.0"
}

variable "BITSANDBYTES_VERSION" {
  default = "0.50.2"
}

variable "TENSORBOARD_VERSION" {
  default = "2.21.0"
}

variable "RUSTUP_VERSION" {
  default = "1.29.3"
}

variable "RUSTUP_SHA256" {
  default = "b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55"
}

group "default" {
  targets = ["vllm", "unsloth"]
}

target "base" {
  dockerfile = "docker/base/Dockerfile"
  args = {
    CUDA_IMAGE         = CUDA_IMAGE
    UV_IMAGE           = UV_IMAGE
    PYTHON_VERSION     = PYTHON_VERSION
    JUPYTERLAB_VERSION = JUPYTERLAB_VERSION
  }
}

target "router" {
  dockerfile = "docker/router/Dockerfile"
  contexts = {
    base = "target:base"
  }
  args = {
    RUSTUP_VERSION = RUSTUP_VERSION
    RUSTUP_SHA256  = RUSTUP_SHA256
  }
}

target "vllm" {
  dockerfile = "docker/vllm/Dockerfile"
  contexts = {
    base   = "target:base"
    router = "target:router"
  }
  args = {
    VLLM_COMMIT       = VLLM_COMMIT
    TORCH_BACKEND     = TORCH_BACKEND
    IPYKERNEL_VERSION = IPYKERNEL_VERSION
  }
  tags = ["llm-lab-vllm"]
}

target "unsloth" {
  dockerfile = "docker/unsloth/Dockerfile"
  contexts = {
    base = "target:base"
  }
  args = {
    TORCH_BACKEND        = TORCH_BACKEND
    UNSLOTH_VERSION      = UNSLOTH_VERSION
    TRL_VERSION          = TRL_VERSION
    PEFT_VERSION         = PEFT_VERSION
    BITSANDBYTES_VERSION = BITSANDBYTES_VERSION
    TENSORBOARD_VERSION  = TENSORBOARD_VERSION
    IPYKERNEL_VERSION    = IPYKERNEL_VERSION
  }
  tags = ["llm-lab-unsloth"]
}
