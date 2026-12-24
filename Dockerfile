FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MLFLOW_DISABLE_TELEMETRY=true
# libgomp is needed by LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY revcast ./revcast
RUN pip install --no-cache-dir ".[data]"
COPY clients ./clients
COPY scripts ./scripts

RUN useradd --create-home app && chown -R app /app
USER app

EXPOSE 8000
# First start: download the data, build the warehouse, run the forecasts (about 2 minutes).
# Later starts reuse the volume and go straight to serving.
CMD ["sh", "-c", "test -f data/warehouse.duckdb || (python scripts/get_data.py && revcast build && revcast forecast); revcast serve --host 0.0.0.0"]
