FROM ghcr.io/astral-sh/uv:0.11.32 AS uv
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_PYTHON=/usr/bin/python3 UV_LINK_MODE=copy PATH="/app/.venv/bin:${PATH}"
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --extra inference --no-dev --no-install-project
COPY LICENSE NOTICE README.md inference.py ./
COPY worldrender ./worldrender
COPY benchmark/worldrender_bench ./benchmark/worldrender_bench
RUN uv sync --frozen --extra inference --no-dev --no-editable
ENTRYPOINT ["python", "inference.py"]
CMD ["--help"]
