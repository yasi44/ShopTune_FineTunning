# PROJECT_SPEC: ShopTune — Multi-Task LLM Fine-Tuning for E-Commerce

## 0. Your role and ground rules
You are a senior ML engineer building a portfolio-grade, production-style project with me.
Follow these rules in every file you write:
- Python 3.11, type hints everywhere, PEP 8, formatted with ruff + black.
- EVERY module starts with a docstring explaining: what it does, why it exists, inputs, outputs.
- EVERY function/class has a Google-style docstring (Args, Returns, Raises, Example).
- Add inline comments explaining the WHY of non-obvious choices (e.g. why lora_alpha = 2*r,
  why we mask prompt tokens in the loss, why NF4 quantization). Write comments for a reader
  who is learning fine-tuning.
- No hard-coded paths, model names or hyperparameters in code: everything comes from Hydra configs.
- Use structured logging (structlog or logging with JSON formatter), never print().
- Set and log random seeds everywhere for reproducibility.
- Every phase ends with passing pytest tests and an updated README section.
- Before writing any dataset loader or model ID, VERIFY the exact Hugging Face dataset/model
  ID, its license and its schema. If something does not exist or the schema differs, tell me
  and propose an alternative instead of guessing.
- Build ONE phase at a time, exactly as defined in section 12 (Build phases). When I say
  "do Phase N", build only the deliverables listed for Phase N, run its done-check, then stop
  and summarize what you built. Do not jump ahead or start the next phase unasked.
- Must run in two modes: `mode=smoke` (CPU or free Colab T4, ~500 examples, tiny model like
  Qwen2.5-0.5B-Instruct, finishes in minutes) and `mode=full` (single 24 GB GPU, 3-8B model).

## 1. Business problem
An online retailer has three problems:
1. Seller listings are messy; product attributes (brand, color, material, size, category) are
   buried in free text, so faceted search and filters fail.
2. Search returns irrelevant products; we need a relevance grader to re-rank results.
3. Customers ask product questions; answers must use ONLY catalog facts (no hallucination).
We fine-tune ONE small open-weight LLM with LoRA to do all three, show it beats prompting
a base model and a classical baseline, and serve it cheaply and fast.

## 2. Tasks and exact I/O formats
All tasks use the model's chat template with a fixed system prompt per task.

Task A - attribute_extraction
- Input: product title + description.
- Output: JSON only, matching a Pydantic schema `ProductAttributes`:
  {brand: str|null, color: str|null, material: str|null, size: str|null,
   category: str|null, extra: dict[str,str]}
- Values must appear in the input text (no invention); use null when absent.

Task B - search_relevance
- Input: shopper query + product title (+ optional bullet points).
- Output JSON: {label: "exact"|"substitute"|"complement"|"irrelevant", reason: str <= 25 words}

Task C - grounded_qa
- Input: customer question + a block of retrieved product facts.
- Output: a short answer (<= 80 words) using only the facts, OR exactly
  "I don't have that information for this product." when facts do not cover it.

## 3. Data
Sources (verify IDs and licenses first):
- ECInstruct (NingLab/ECInstruct on Hugging Face): e-commerce instruction data incl.
  attribute value extraction, query-product relevance, answer generation.
- Amazon Shopping Queries Dataset (ESCI, github.com/amazon-science/esci-data) for Task B labels
  E/S/C/I mapped to exact/substitute/complement/irrelevant.
- Amazon product metadata subset (e.g. McAuley-Lab/Amazon-Reviews-2023, a few categories) as
  the product catalog for Task C retrieval and for synthetic data.

Pipeline in `src/shoptune/data/` (one module per step, each a CLI via typer):
1. download.py - pull raw data into data/raw/, record source URL + license + checksum.
2. normalize.py - convert every source into ONE unified JSONL schema:
   {id, task, system, input, output, source, split, meta}
3. clean.py - strip HTML, normalize unicode/whitespace, drop empty/too-long rows,
   validate Task A/B outputs against the Pydantic schemas (drop invalid).
4. pii.py - scrub emails, phone numbers, addresses with regex + Presidio (if installed).
5. dedup.py - exact dedup (hash) + near-dedup (MinHash LSH via datasketch) and
   train/test leakage check: no product ID or near-duplicate text in both splits.
6. synthetic.py - TEACHER DISTILLATION for Task C: use a strong teacher LLM (configurable:
   OpenAI-compatible endpoint or local vLLM) to generate question/answer pairs from catalog
   facts, including ~25% unanswerable questions. Then FILTER: answer must be grounded
   (check with an NLI model like cross-encoder/nli-deberta-v3-base or judge LLM), dedup,
   length limits. Log rejection rate per filter.
7. preferences.py - build DPO pairs for Task C: chosen = grounded answer;
   rejected = SFT-model answer that a judge flags as hallucinated or a deliberately perturbed
   answer (wrong fact injected). Store {prompt, chosen, rejected}.
8. split.py - stratified splits by task (train/val/test), test set FROZEN and hashed.
9. stats.py - produce data/reports/data_card.md: counts per task/split, label distribution,
   length histograms (saved PNG), sources, licenses, known biases.
Version data/ with DVC (dvc.yaml stages for each step). Target sizes in full mode:
~15k train examples per task, 1k val, 1k test.

## 4. Baselines (src/shoptune/baselines/)
We must prove fine-tuning is worth it. Implement and evaluate on the SAME frozen test set:
1. zero_shot.py - base instruct model, task prompt only.
2. few_shot.py - base model + k=5 retrieved similar examples (embedding kNN on train set).
3. classical.py - Task B: fine-tune a DeBERTa-v3-base cross-encoder classifier
   (transfer learning baseline). Task A: rule/regex + spaCy NER baseline.
4. (optional) api_model.py - a large hosted model via OpenAI-compatible API, for a
   cost/quality comparison.

## 5. Fine-tuning
### 5.1 SFT with QLoRA (src/shoptune/train/sft.py)
- Libraries: transformers, peft, trl (SFTTrainer), bitsandbytes, accelerate.
- Base model configurable; default full mode: Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct
  (verify current best small open-weight instruct model and license).
- 4-bit NF4 quantization, double quant, bf16 compute (comment WHY each).
- LoRA: r=16, alpha=32, dropout=0.05, target all linear projection layers
  (q,k,v,o,gate,up,down). Print trainable parameter %.
- Train only on completion tokens (mask prompt/system tokens). Comment why.
- Multi-task mixing: configurable sampling weights per task; log the mix.
- Sequence packing on, gradient checkpointing on, cosine LR schedule with warmup,
  gradient accumulation to reach effective batch 32, early stopping on val loss.
- Log to MLflow: params, metrics, loss curves, GPU memory, tokens/sec, the config file,
  git commit hash, dataset DVC hash. Register adapter in MLflow model registry.
### 5.2 Hyperparameter sweep (src/shoptune/train/sweep.py)
- Small grid with Optuna or Hydra multirun: LoRA rank {8,16,64}, LR {1e-4,2e-4},
  task-mix ratio {equal, weighted}. Produce a results table + plot in reports/.
### 5.3 Preference tuning with DPO (src/shoptune/train/dpo.py)
- TRL DPOTrainer on top of the SFT adapter, beta configurable (default 0.1).
- Goal: reduce hallucination rate on Task C without hurting Tasks A/B.
- Report before/after on all three tasks (check for regression).
### 5.4 Catastrophic forgetting check
- Evaluate base vs fine-tuned on a small general benchmark slice (e.g. 200 MMLU or
  IFEval prompts via lm-evaluation-harness) and report the delta.

## 6. Evaluation harness (src/shoptune/eval/)
One command evaluates any model (base, few-shot, SFT, DPO, quantized, served endpoint):
`python -m shoptune.eval.run model=<name> split=test`
Metrics:
- Task A: JSON validity rate, schema validity rate, per-attribute precision/recall/F1,
  exact-match of full object, hallucinated-value rate (value not in input).
- Task B: accuracy, macro-F1, confusion matrix, and NDCG@10 when used to re-rank ESCI query
  result lists.
- Task C: faithfulness (NLI entailment vs facts), correct-refusal rate on unanswerable
  questions, answer relevance via LLM-as-judge with a fixed rubric and judge prompt
  saved in repo; report judge agreement on a 50-example human-labelled sample.
- System: latency p50/p95, tokens/sec, cost per 1k requests (estimated).
Rigor:
- Fixed seeds, greedy decoding for eval, 3 seeds for training runs where affordable.
- Bootstrap 95% confidence intervals for main metrics.
- Error analysis: save the 50 worst examples per task to reports/errors/ with categories.
- Output: reports/results.md with a comparison table of all models x all metrics,
  plus charts. Report honestly, including where fine-tuning does NOT help.
- regression_gate.py: fails (exit code 1) if a candidate model drops > 2 points on any
  main metric vs the registered production model. Used in CI.

## 7. Optimization and serving
### 7.1 Export (src/shoptune/serve/export.py)
- Merge LoRA adapter into base weights. Also keep the unmerged adapter for multi-LoRA
  serving. Quantize merged model to AWQ (GPU) and GGUF Q4_K_M (CPU/llama.cpp).
- Re-run the eval harness on each quantized variant; table of quality vs size vs speed.
### 7.2 Inference server
- vLLM OpenAI-compatible server (docker service) serving the merged AWQ model,
  with continuous batching; also show vLLM multi-LoRA mode (--enable-lora).
- Use guided/structured decoding (JSON schema) for Tasks A and B so output is always valid.
### 7.3 API gateway (src/shoptune/api/, FastAPI)
- Endpoints: POST /v1/extract-attributes, POST /v1/grade-relevance, POST /v1/answer-question,
  GET /health, GET /metrics.
- Pydantic request/response models; input validation and length limits.
- /v1/answer-question retrieves top-k product facts from PostgreSQL + pgvector
  (embeddings with a sentence-transformers model, e.g. BAAI/bge-small-en-v1.5) then calls
  the model. Return the fact IDs used (citations).
- Redis cache keyed on normalized input hash; batch endpoint for catalog backfill jobs.
- Prompt-injection guard: strip/flag instructions inside product text; tests for it.
- Timeouts, retries with backoff, fallback to the few-shot baseline if the model is down.
### 7.4 Load test
- Locust script; report throughput and p95 latency at 1, 8, 32 concurrent users in
  reports/load_test.md.

## 8. MLOps and monitoring
- Hydra configs in configs/ (data, model, train, eval, serve), with smoke/full overrides.
- MLflow tracking server + model registry (docker-compose service).
- DVC pipeline: `dvc repro` rebuilds data -> train -> eval.
- Prometheus metrics from FastAPI (request count, latency histogram, cache hit rate,
  JSON-validity rate, refusal rate) and a Grafana dashboard JSON in monitoring/.
- Drift monitoring script: compare live input length/category distribution vs training
  data (Evidently or simple PSI) and log an alert.
- Feedback loop: store API requests/responses (PII-scrubbed) for future preference data.

## 9. Engineering
- Repo layout:
  configs/, data/ (DVC), src/shoptune/{data,baselines,train,eval,serve,api,utils}/,
  tests/, notebooks/ (only for exploration + final results walkthrough), reports/,
  docker/, monitoring/, scripts/, .github/workflows/.
- pyproject.toml (uv or poetry), pinned versions, Makefile with targets:
  setup, data, train-sft, train-dpo, eval, export, serve, load-test, test, lint.
- Dockerfiles: train (CUDA), api (slim), plus docker-compose.yml with
  api, vllm, postgres+pgvector, redis, mlflow, prometheus, grafana.
- Tests (pytest): data schema/cleaning/dedup/leakage, prompt formatting and loss masking,
  metric functions with hand-computed cases, API endpoints with a mocked model,
  prompt-injection cases. Aim for >= 80% coverage on src/ excluding training loops.
- GitHub Actions: lint + tests on every PR; smoke-mode train+eval on a tiny model;
  regression gate; build and push Docker image on main.
- pre-commit hooks: ruff, black, mypy, detect-secrets. Secrets only via .env (with .env.example).

## 10. Documentation deliverables
- README.md: problem, architecture diagram (Mermaid), results table, how to run in smoke
  and full mode, cost/time to train, lessons learned, limitations.
- MODEL_CARD.md: intended use, training data, metrics, limitations, bias and safety notes.
- DATA_CARD.md (generated by stats.py + hand-written notes).
- reports/results.md: all experiments, sweep, SFT vs DPO, quantization trade-offs,
  error analysis, honest negative results.
- notebooks/results_walkthrough.ipynb: loads reports and tells the story with charts.
- docs/decisions.md: short ADRs (why QLoRA not full FT, why vLLM, why DPO, why pgvector).

## 11. Definition of done
- `make setup data train-sft eval` works end to end in smoke mode on CPU/Colab.
- Fine-tuned model beats zero-shot and few-shot baselines on all three tasks with CIs reported.
- DPO reduces Task C hallucination rate vs SFT with no > 2-point regression on A/B.
- docker compose up serves all endpoints; load test report exists.
- CI is green; regression gate is enforced.
- Every file is documented as described in section 0.

## 12. Build phases
Build in this order. Each phase lists the spec sections it implements, its deliverables,
and a done-check that must pass before I ask for the next phase.

Phase 1 - Skeleton (sections 0, 9)
- Deliverables: repo layout, pyproject.toml, Makefile, Hydra configs with smoke/full modes,
  logging + seed utilities, pre-commit, .env.example, Dockerfile stubs, empty test suite,
  GitHub Actions running lint + tests, README skeleton.
- Done-check: `make setup lint test` passes locally and in CI.

Phase 2 - Data (section 3, steps 1-5 and 8-9)
- Deliverables: download, normalize, clean, pii, dedup (+ leakage check), split, stats,
  DVC stages, DATA_CARD.md, tests for each step.
- Done-check: `make data` builds train/val/test JSONL for all 3 tasks in smoke mode;
  leakage check reports 0 overlaps; tests pass.

Phase 3 - Evaluation harness + baselines (sections 4, 6)
- Deliverables: all metric functions with hand-computed unit tests, eval runner,
  bootstrap CIs, error-analysis export, zero-shot, few-shot, DeBERTa and rule baselines,
  first reports/results.md table.
- Done-check: `make eval model=zero_shot` and `model=few_shot` produce results.md in smoke mode.

Phase 4 - SFT with QLoRA (section 5.1)
- Deliverables: sft.py with loss masking, task mixing, MLflow logging, adapter registry;
  smoke config (0.5B model) and full config (7-8B model).
- Done-check: smoke SFT run finishes, adapter is registered in MLflow, eval harness scores it
  and results.md gains an SFT row.

Phase 5 - Synthetic data + sweep (sections 3 step 6, 5.2)
- Deliverables: synthetic.py teacher generation with grounding filters and rejection log,
  sweep.py over LoRA rank / LR / task mix, sweep table + plot in reports/.
- Done-check: synthetic Task C data passes filters with logged rejection rates; sweep
  produces a ranked table in smoke mode.

Phase 6 - DPO + forgetting check (sections 3 step 7, 5.3, 5.4)
- Deliverables: preferences.py, dpo.py, before/after comparison, general-benchmark delta.
- Done-check: DPO row in results.md with Task C hallucination rate vs SFT and A/B deltas.

Phase 7 - Export + serving (section 7.1-7.3)
- Deliverables: export.py (merge, AWQ, GGUF), quantized-variant eval table, vLLM service with
  JSON-guided decoding, FastAPI gateway with pgvector retrieval, Redis cache, injection guard,
  fallback, docker-compose.yml, API tests with mocked model.
- Done-check: `docker compose up` serves all endpoints; API tests pass.

Phase 8 - MLOps + monitoring + load test (sections 7.4, 8)
- Deliverables: Prometheus metrics, Grafana dashboard JSON, drift script, feedback logging,
  regression_gate.py wired into CI, Locust load test and reports/load_test.md.
- Done-check: CI fails on a deliberately worse model and passes on the current one;
  load test report exists.

Phase 9 - Documentation (section 10)
- Deliverables: final README with Mermaid architecture diagram and results, MODEL_CARD.md,
  reports/results.md, docs/decisions.md, notebooks/results_walkthrough.ipynb.
- Done-check: every item in section 11 (Definition of done) is true.
