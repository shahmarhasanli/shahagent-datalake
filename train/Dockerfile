# The `lake-train` command on a GPU machine (RunPod or any CUDA host). Build from the repo root:
#
#   docker build -f train/Dockerfile --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t <registry>/shahagent-train:<tag> .
#
# The CUDA runtime comes inside the PyTorch wheels (cu126), so the base is plain Python; the host only
# needs an NVIDIA driver (>= 525, which every RunPod GPU has). gcc is there because Triton compiles its
# GPU kernels at run time on Linux.
#
# Holds no data and no credentials. Gold comes from R2 at run time with a read-only gold token
# (LAKE_GOLD_ONLY=true), and runs, adapters and the model cache go to the /workspace volume.

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --group train --no-install-project

COPY lake ./lake
COPY config ./config
COPY train ./train
RUN uv sync --locked --no-dev --group train

ARG GIT_COMMIT=unknown
ENV LAKE_GIT_COMMIT=${GIT_COMMIT} \
    LAKE_MODE=r2 \
    LAKE_GOLD_ONLY=true \
    HF_HOME=/workspace/hf \
    PATH="/app/.venv/bin:${PATH}"

# Runs as root: RunPod mounts /workspace owned by root, and the pod is private to you.
WORKDIR /workspace

# Stays up so you can start training in the pod (web terminal, SSH or the RunPod exec API).
CMD ["sleep", "infinity"]
