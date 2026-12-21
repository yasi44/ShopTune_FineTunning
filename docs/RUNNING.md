# Running ShopTune

## Requirements

- Docker Desktop with Docker Compose v2.
- A compatible exported model for the selected server:
  - GPU: vLLM-compatible model files in `outputs/export/awq` (or set `AWQ_MODEL_PATH`).
  - CPU: a GGUF model in `outputs/export/gguf` (or set `GGUF_MODEL_PATH` and
    `GGUF_MODEL_FILE`).
- For GPU mode, NVIDIA Container Toolkit and a supported NVIDIA GPU.

Copy the example environment file and set a URL-safe local database password:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Update `POSTGRES_PASSWORD` in `.env` to a URL-safe value. For host-side
commands such as catalog loading, also set `DATABASE_URL` to
`postgresql://shoptune:<same-url-safe-password>@localhost:5432/shoptune`. The
Compose API container builds its own database URL from `POSTGRES_USER`,
`POSTGRES_PASSWORD`, and `POSTGRES_DB`, using `postgres` as the hostname.

## Start the services

Start the API, GPU model server, database, cache, and MLflow:

```powershell
make serve
docker compose ps
```

This runs the default `vllm` service. To use the CPU llama.cpp server instead:

```powershell
make serve-cpu
docker compose --profile cpu ps
```

The CPU target explicitly starts `api`, `llama-cpp`, `postgres`, `redis`, and
`mlflow`, without starting the default vLLM service. Only one model server
should bind host port 8000 at a time.

Stop the services while retaining named-volume data:

```powershell
docker compose down
```

## Services and ports

| Service | Host port | Purpose |
|---|---:|---|
| API (`api`) | 8001 | ShopTune FastAPI endpoints |
| vLLM (`vllm`) | 8000 | Default GPU OpenAI-compatible inference server |
| llama.cpp (`llama-cpp`, `cpu` profile) | 8000 | CPU/GGUF OpenAI-compatible inference server |
| PostgreSQL (`postgres`) | 5432 | Product and cited-fact storage with pgvector |
| Redis (`redis`) | 6379 | API response cache |
| MLflow (`mlflow`) | 5000 | Experiment tracking and model registry |
| Prometheus (`prometheus`) | 9090 | Scrapes API metrics every 5 seconds |
| Grafana (`grafana`) | 3000 | Provisioned ShopTune monitoring dashboard |

Start the API and monitoring stack with:

```powershell
make monitoring-up
```

Open Prometheus at `http://localhost:9090` and Grafana at
`http://localhost:3000`. Grafana's default local login is `admin` / `admin`;
set `GRAFANA_ADMIN_USER` and `GRAFANA_ADMIN_PASSWORD` in `.env` to override it.
The provisioned Prometheus datasource and ShopTune API Monitoring dashboard load
automatically. Send API requests to `http://localhost:8001` to populate the charts.

Prometheus pulls a text snapshot from the API's `/metrics` endpoint every five
seconds and stores timestamped samples. Grafana queries those samples with
PromQL, then renders the results as time-series charts and rates. A rate needs
multiple scrapes, so allow a minute or two for request-rate and ratio panels to
show useful values after sending requests.

Containers communicate over the Compose network using service names as
hostnames. The API connects to the selected model server through the shared
`model-server` network alias on port 8000, PostgreSQL at `postgres:5432`, Redis
at `redis:6379`, and MLflow at `mlflow:5000`. From your host machine, use
`localhost` and the mapped ports instead.

The API waits for PostgreSQL and Redis healthchecks before starting. All
services have healthchecks; the model server can take several minutes to load
weights. API model calls have bounded retries and use the Phase 3 few-shot
fallback if inference remains unavailable.

Named volumes preserve:

- `postgres-data`: PostgreSQL tables and pgvector data.
- `redis-data`: Redis append-only cache persistence.
- `mlflow-data`: MLflow database and artifacts.
- `hf-cache`: downloaded Hugging Face model/cache files.

## API examples

Health check:

```powershell
curl.exe -sS http://localhost:8001/health
```

Extract product attributes:

```powershell
curl.exe -sS -X POST http://localhost:8001/v1/extract-attributes -H "Content-Type: application/json" --data-raw '{"text":"Acme blue cotton shirt, size M"}'
```

Grade a candidate product against a query:

```powershell
curl.exe -sS -X POST http://localhost:8001/v1/grade-relevance -H "Content-Type: application/json" --data-raw '{"query":"blue cotton shirt","product":"Acme blue cotton shirt, size M"}'
```

Answer a question about a product. Load catalog facts into PostgreSQL first;
replace `SKU-123` with an ID present in the catalog:

```powershell
curl.exe -sS -X POST http://localhost:8001/v1/answer-question -H "Content-Type: application/json" --data-raw '{"product_id":"SKU-123","question":"What material is it?","top_k":5}'
```

Batch attribute extraction:

```powershell
curl.exe -sS -X POST http://localhost:8001/v1/batch/extract-attributes -H "Content-Type: application/json" --data-raw '{"products":[{"text":"Acme blue cotton shirt, size M"},{"text":"Leather wallet"}]}'
```

Responses indicate whether suspicious product text was detected and whether
the fallback model was used. Product text is preserved and delimited as
untrusted input; it is not silently discarded.
