# Architecture decision records

These records describe choices visible in the project spec, configs, and implementation. Alternatives are plausible options for comparison; the repository does not record whether they were formally considered. The records do not claim the original author’s personal motivation; the `My reason:` line is left for that.

## ADR: Use QLoRA rather than full fine-tuning

- **Context:** The training path adapts a causal language model, and the full-mode SFT config selects NF4 quantization with a LoRA adapter. Smoke mode overrides quantization to `none`.
- **Decision:** Use LoRA adapters with quantized base-model loading for the QLoRA training path.
- **Alternatives considered:** Update all base-model weights, or train LoRA without quantizing the base.
- **Consequences:** Training updates fewer parameters and can lower memory needs; the adapter depends on its base model. Smoke configuration results do not establish a completed QLoRA run.
- **My reason:**

## ADR: Use one multi-task adapter

- **Context:** `shoptune.train.mixing` builds a training dataset with configurable weights for attribute extraction, relevance, and grounded QA. The SFT run saves one adapter.
- **Decision:** Mix the task examples into one shared SFT adapter using the configured task weights.
- **Alternatives considered:** Train and serve separate adapters per task, or train only one task at a time.
- **Consequences:** One adapter can serve the shared task set with a simpler artifact and deployment path. Task competition is possible, and the current saved evidence does not show per-task adapter comparisons.
- **My reason:**

## ADR: Use the Qwen2.5 model family

- **Context:** `configs/model/model.yaml` names Qwen2.5-7B-Instruct as the default and defines Qwen2.5-0.5B-Instruct for smoke mode. `docs/NUMBERS.md` records the 0.5B smoke base as the only evaluated model.
- **Decision:** Configure Qwen2.5-7B-Instruct for full mode and Qwen2.5-0.5B-Instruct for smoke mode.
- **Alternatives considered:** Use a different instruction model family or use the full-size model for smoke checks.
- **Consequences:** Smoke checks use the smaller configured variant; the full-mode choice has no confirmed final training or evaluation result in the saved artifacts.
- **My reason:**

## ADR: Generate Task C examples from catalog facts with a teacher

- **Context:** Task C needs questions and answers grounded in product facts. `shoptune.data.synthetic` calls the configured OpenAI-compatible teacher and applies schema, citation, grounding, duplicate, and leakage filters.
- **Decision:** Use teacher-generated examples from catalog fact blocks, then filter them before adding them to the dataset.
- **Alternatives considered:** Collect only manual QA annotations, or use ungrounded general-purpose generated questions.
- **Consequences:** The approach can create catalog-specific QA examples, but teacher mistakes can enter the data and filters cannot guarantee truth. The current synthetic filter report has empty input, so this path has not yet produced validated examples.
- **My reason:**

## ADR: Use DPO instead of PPO or a broader RLHF pipeline

- **Context:** `shoptune.data.preferences` creates chosen/rejected pairs, and `shoptune.train.dpo` trains from an SFT adapter with a frozen reference adapter.
- **Decision:** Use Direct Preference Optimization for preference tuning.
- **Alternatives considered:** PPO with a learned reward model, or a larger RLHF pipeline with a separate reward-model stage.
- **Consequences:** DPO can train directly from preference pairs without a separate reward-model training stage. It still depends on preference quality, and no completed DPO result is currently recorded.
- **My reason:**

## ADR: Split by product ID

- **Context:** Repeated examples for the same product could otherwise appear across train, validation, and test. `shoptune.data.split` groups rows by product ID, uses a normalized input fallback when an ID is absent, and checks train/test leakage.
- **Decision:** Keep each product group indivisible and assign groups with task-stratified targets.
- **Alternatives considered:** Randomly split individual rows or stratify rows without grouping products.
- **Consequences:** This reduces product-level leakage and gives a more credible held-out evaluation. Group sizes can make exact target row counts approximate.
- **My reason:**

## ADR: Serve with vLLM and structured decoding

- **Context:** Docker Compose defines the `vllm` OpenAI-compatible service. `shoptune.serve.client` requests JSON-schema constrained structured output for Tasks A and B; `llama-cpp` is available as a CPU serving option.
- **Decision:** Use vLLM as the default GPU model server and send structured output schemas for JSON endpoints.
- **Alternatives considered:** Use only the CPU llama.cpp service, or accept free-form JSON and rely only on response parsing.
- **Consequences:** The API can use a standard OpenAI-compatible interface and constrained JSON generation. Structured decoding does not guarantee semantic correctness, and vLLM requires supported GPU infrastructure in the configured deployment.
- **My reason:**

## ADR: Store retrieval vectors in PostgreSQL with pgvector

- **Context:** `shoptune.api.retrieval` stores product facts and embeddings in PostgreSQL tables and searches them with pgvector. PostgreSQL is already a Compose service for product data.
- **Decision:** Keep vector retrieval in PostgreSQL through pgvector.
- **Alternatives considered:** Add a separate vector database service, or retrieve facts with keyword matching only.
- **Consequences:** Product metadata and vectors share the existing database and operational path. Retrieval shares PostgreSQL’s availability and scaling limits; the repository does not benchmark it against a dedicated vector store.
- **My reason:**

## ADR: Cache normalized API responses in Redis

- **Context:** `shoptune.api.cache.ResponseCache` hashes the endpoint, model alias, and normalized input, then stores JSON-compatible responses in Redis with a configured TTL.
- **Decision:** Use Redis for response caching and fail open to computation if Redis reads or writes fail.
- **Alternatives considered:** Recompute every request, or maintain a process-local cache in each API worker.
- **Consequences:** Repeated requests can avoid model calls, and Redis errors do not prevent inference. Cache freshness is bounded by the configured TTL, and cache performance depends on Redis availability.
- **My reason:**

## ADR: Set the regression quality gate to two percentage points

- **Context:** `configs/eval/eval.yaml` sets `regression_threshold: 0.02`; `shoptune.eval.regression_gate` compares candidate metrics against production or a local baseline and also checks p95 latency.
- **Decision:** Fail promotion when a main quality metric drops by more than two percentage points; keep the separately configured latency guard.
- **Alternatives considered:** Allow any metric drop, require no drop at all, or choose a different quality tolerance.
- **Consequences:** The gate blocks releases with a configured material regression while tolerating smaller score movement. The threshold is a policy choice, not proof that smaller changes are harmless; confidence intervals and task coverage still matter.
- **My reason:**

## Why record decisions

Decision records preserve the constraints, alternatives, and trade-offs behind an implementation so future engineers can understand why it looks this way before changing it. This is a senior-engineer habit because it makes assumptions reviewable, reduces repeated debates, and helps teams revisit a choice when evidence or requirements change.
