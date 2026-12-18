# The `lake` CLI as a container. Runs anywhere Docker does; scheduling (an Azure Container Apps job)
# comes later. Settings come from LAKE_* environment variables at run time, never from the image.
#
#   docker build --build-arg GIT_COMMIT=$(git rev-parse HEAD) -t shahagent-datalake .
#   docker run --rm -v C:/lake:/data shahagent-datalake doctor

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.10 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first (cached between code changes). The spaCy name model is one of them, so it is
# baked into the image and nothing is downloaded at run time.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

COPY lake ./lake
COPY config ./config
RUN uv sync --locked --no-dev

# Recorded in every gold manifest.
ARG GIT_COMMIT=unknown
ENV LAKE_GIT_COMMIT=${GIT_COMMIT} \
    LAKE_LOCAL_ROOT=/data \
    PATH="/app/.venv/bin:${PATH}"

RUN useradd --uid 10001 --no-create-home lake && mkdir -p /data && chown lake /data
USER lake

ENTRYPOINT ["lake"]
CMD ["--help"]
