FROM python:3.13-slim
RUN pip install --no-cache-dir uv==0.9.27
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY data ./data
RUN uv sync --frozen --no-dev
ENV PATH="/app/.venv/bin:$PATH" CHECKPOINT_DB=/data/checkpoints.db ORDERS_DB=/data/orders.db
VOLUME /data
EXPOSE 8080
CMD ["uvicorn", "shop_agent.api:app", "--host", "0.0.0.0", "--port", "8080"]
