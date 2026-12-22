# ShopTune architecture

## Data pipeline

```mermaid
flowchart LR
    Raw[Raw sources] --> Download[shoptune.data.download]
    Download --> Normalize[shoptune.data.normalize]
    Normalize --> Clean[shoptune.data.clean]
    Clean --> PII[shoptune.data.pii]
    PII --> Dedup[shoptune.data.dedup]
    PII --> Catalog[shoptune.data.catalog]
    Catalog --> Teacher[shoptune.data.synthetic generate]
    Teacher --> Filter[shoptune.data.synthetic filter]
    Dedup --> BuildQA[shoptune.data.build_qa]
    Filter --> BuildQA
    BuildQA --> Split[shoptune.data.split]
    Split --> Train[data/processed/train.jsonl]
    Split --> Val[data/processed/val.jsonl]
    Split --> Test[data/processed/test.jsonl]
    Train --> Stats[shoptune.data.stats]
    Val --> Stats
    Test --> Stats
    Stats --> Card[data/reports/data_card.md]
```

**Caption:** DVC runs the named `shoptune.data` stages, starting with downloaded raw sources and ending with the processed splits. Read left to right; the catalog and synthetic QA branch joins the cleaned and deduplicated examples before `shoptune.data.split` writes train, validation, and test files.

## Training, evaluation, registry, and gate

```mermaid
flowchart LR
    Train[data/processed/train.jsonl] --> SFT[shoptune.train.sft]
    Val[data/processed/val.jsonl] --> SFT
    SFT --> Adapter[SFT adapter]
    Adapter --> Pref[shoptune.data.preferences]
    Train --> Pref
    Test[data/processed/test.jsonl] --> EvalSFT[shoptune.eval.run]
    Adapter --> EvalSFT
    Pref --> DPO[shoptune.train.dpo]
    DPO --> DPOAdapter[DPO adapter]
    Test --> EvalDPO[shoptune.eval.run]
    DPOAdapter --> EvalDPO
    EvalSFT --> Metrics[reports/runs/*/metrics.json]
    EvalDPO --> Metrics
    SFT --> Registry[MLflow model registry]
    DPO --> Registry
    Metrics --> Candidate[Candidate metrics.json]
    Baseline[tests/fixtures/baseline_metrics.json] --> Gate[shoptune.eval.regression_gate]
    Candidate --> Gate
    Gate -->|pass| Promote[Production model version]
    Gate -->|fail| Block[Promotion blocked]
    Registry --> Promote
```

**Caption:** `shoptune.train.sft` learns an adapter, `shoptune.data.preferences` prepares preference pairs, and `shoptune.train.dpo` can refine the adapter before evaluation with `shoptune.eval.run`. Read toward the right: evaluation metrics and the stored baseline feed `shoptune.eval.regression_gate`, which determines whether a candidate can be promoted in the MLflow model registry.

## Serving and monitoring

```mermaid
flowchart LR
    Client[Client] --> API[api service<br/>shoptune.api.app]
    API --> Cache[shoptune.api.cache<br/>Redis service]
    Cache -->|miss| Retrieval[shoptune.api.retrieval]
    Retrieval --> DB[postgres service<br/>PostgreSQL + pgvector]
    Retrieval --> API
    API -->|inference| VLLM[vllm service]
    VLLM --> API
    API -->|response| Client
    API -->|/metrics| Prom[prometheus service]
    Prom --> Grafana[grafana service]
    Grafana --> Dashboard[monitoring/grafana/dashboards/shoptune.json]
    API -. human-reviewed feedback path .-> Preferences[shoptune.data.preferences]
    Preferences -. preference pairs for next run .-> DPO[shoptune.train.dpo]
    DPO -. candidate registered through .-> Registry[MLflow model registry]
    Registry -. deployed model alias .-> VLLM
```

**Caption:** Clients call the FastAPI `api` service; `shoptune.api.cache` uses Redis, and cache misses can use `shoptune.api.retrieval` with PostgreSQL and pgvector before inference through `vllm`. Read the solid arrows as live request and monitoring paths; the dotted arrows show a human-reviewed preference workflow that can feed `shoptune.data.preferences` and DPO for a later registered model, while the current API has no automatic feedback endpoint.
