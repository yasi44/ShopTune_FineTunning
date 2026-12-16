#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MAX_TRIALS="${MAX_TRIALS:-12}"
while (($#)); do
  case "$1" in
    --max-trials)
      if (($# < 2)); then
        echo "--max-trials requires a value" >&2
        exit 2
      fi
      MAX_TRIALS="$2"
      shift 2
      ;;
    --max-trials=*)
      MAX_TRIALS="${1#*=}"
      shift
      ;;
    -h|--help)
      echo "Usage: bash scripts/run_full.sh [--max-trials 1..12]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
done
if ! [[ "$MAX_TRIALS" =~ ^[0-9]+$ ]] || ((MAX_TRIALS < 1 || MAX_TRIALS > 12)); then
  echo "--max-trials must be an integer from 1 to 12" >&2
  exit 2
fi

REPORT_DIR="reports/full"
mkdir -p "$REPORT_DIR" reports/sweep
RUN_LOG="$REPORT_DIR/full_run.log"
touch "$RUN_LOG"
run_logged() {
  "$@" 2>&1 | tee -a "$RUN_LOG"
}

if [[ ! -f data/interim/catalog_pii_scrubbed.jsonl || ! -f data/interim/deduped.jsonl ]]; then
  echo "Full source data is missing. Run the data preparation pipeline first." >&2
  exit 1
fi

python - "$MAX_TRIALS" "${FULL_GPU_HOURS_PER_SFT_RUN:-4}" \
  "${FULL_GPU_USD_PER_HOUR:-0}" "${FULL_TEACHER_PRODUCTS_PER_HOUR:-600}" <<'PY' | tee -a "$RUN_LOG"
import math
import sys
from pathlib import Path

from shoptune.utils.config import load_config

trials = int(sys.argv[1])
gpu_hours_per_sft = float(sys.argv[2])
gpu_rate = float(sys.argv[3])
teacher_rate = float(sys.argv[4])
cfg = load_config(["mode=full"])
facts = Path(str(cfg.data.interim_dir)) / "catalog_facts.jsonl"
filtered = Path(str(cfg.data.interim_dir)) / "qa_filtered.jsonl"
if filtered.exists():
    products = 0
elif facts.exists():
    products = sum(1 for line in facts.open(encoding="utf-8") if line.strip())
else:
    products = int(cfg.data.synthetic_product_limit or 10000)
teacher_hours = products / teacher_rate if products and teacher_rate > 0 else 0.0
sft_runs = trials + 3
evaluation_hours = 3.0
runtime_hours = teacher_hours + sft_runs * gpu_hours_per_sft + evaluation_hours
teacher_cost = products * (
    1000 * float(cfg.data.teacher_input_price_per_1k_tokens)
    + 300 * float(cfg.data.teacher_output_price_per_1k_tokens)
) / 1000
gpu_cost = sft_runs * gpu_hours_per_sft * gpu_rate
print(
    f"Preflight estimate (mode=full, max_trials={trials}): "
    f"~{runtime_hours:.1f} hours; estimated API + GPU cost "
    f"~${teacher_cost + gpu_cost:.2f} "
    f"(teacher generation assumes 1k input/300 output tokens per product; "
    f"GPU rate ${gpu_rate:.2f}/hour; set FULL_GPU_HOURS_PER_SFT_RUN, "
    "FULL_GPU_USD_PER_HOUR, and FULL_TEACHER_PRODUCTS_PER_HOUR to adjust)."
)
PY

FACTS="data/interim/catalog_facts.jsonl"
RAW_QA="data/interim/qa_raw.jsonl"
FILTERED_QA="data/interim/qa_filtered.jsonl"
if [[ ! -s "$FILTERED_QA" ]]; then
  if [[ ! -s "$FACTS" ]]; then
    run_logged python -m shoptune.data.catalog \
      --catalog-path data/interim/catalog_pii_scrubbed.jsonl --output-path "$FACTS"
  else
    echo "Using cached catalog facts: $FACTS" | tee -a "$RUN_LOG"
  fi
  if [[ ! -s "$RAW_QA" ]]; then
    run_logged python -m shoptune.data.synthetic generate --mode full
  else
    echo "Using cached teacher responses: $RAW_QA" | tee -a "$RUN_LOG"
  fi
  run_logged python -m shoptune.data.synthetic filter --mode full \
    --report-path "$REPORT_DIR/synthetic_filter_report.json"
else
  echo "Using cached filtered teacher data: $FILTERED_QA" | tee -a "$RUN_LOG"
fi

# Make the filtered teacher examples available to the full-mode SFT dataset.
run_logged python -m shoptune.data.build_qa
run_logged python - <<'PY'
from pathlib import Path

from shoptune.data.split import split_file
from shoptune.utils.config import load_config

cfg = load_config(["mode=full"])
report = split_file(
    input_path=Path(str(cfg.data.interim_dir)) / "deduped_with_qa.jsonl",
    output_dir=Path(str(cfg.data.processed_dir)),
    train_size=int(cfg.data.train_examples_per_task),
    val_size=int(cfg.data.val_examples_per_task),
    test_size=int(cfg.data.test_examples_per_task),
    seed=int(cfg.train.seed),
    threshold=float(cfg.data.near_duplicate_threshold),
)
print(f"Full-mode train/val/test splits ready: {report}")
PY

mkdir -p "$REPORT_DIR/teacher"
cp "$FACTS" "$RAW_QA" "$FILTERED_QA" "$REPORT_DIR/teacher/"
if [[ -f data/reports/synthetic_filter_report.json ]]; then
  cp data/reports/synthetic_filter_report.json "$REPORT_DIR/teacher/"
fi

run_logged python -m shoptune.train.sweep --max-trials "$MAX_TRIALS" mode=full
run_logged python -m shoptune.eval.sweep_report \
  --trials reports/sweep/trials.csv --output reports/sweep/summary.md

python - "$RUN_LOG" <<'PY' 2>&1 | tee -a "$RUN_LOG"
import csv
import json
from pathlib import Path

from shoptune.eval.run import _create_model, run_evaluation
from shoptune.train.sft import run_sft
from shoptune.utils.config import load_config

trial_path = Path("reports/sweep/trials.csv")
with trial_path.open(newline="", encoding="utf-8") as file:
    best = max(csv.DictReader(file), key=lambda row: float(row["combined_score"]))
rank = int(best["rank"])
learning_rate = float(best["learning_rate"])
task_mix = best["task_mix"]
weights = (
    {"attribute_extraction": 1.0, "search_relevance": 1.0, "grounded_qa": 1.0}
    if task_mix == "equal"
    else {"attribute_extraction": 2.0, "search_relevance": 1.0, "grounded_qa": 1.0}
)
seeds = (42, 43, 44)
summary = {"best_trial": best, "seeds": list(seeds), "runs": []}
Path("reports/full/models").mkdir(parents=True, exist_ok=True)
trained_runs = []
for seed in seeds:
    overrides = [
        "mode=full",
        f"train.seed={seed}",
        f"train.output_dir=reports/full/models/seed_{seed}",
        f"train.lora.r={rank}",
        f"train.lora.alpha={rank * 2}",
        f"train.learning_rate={learning_rate}",
        f"train.task_mix_weights.attribute_extraction={weights['attribute_extraction']}",
        f"train.task_mix_weights.search_relevance={weights['search_relevance']}",
        f"train.task_mix_weights.grounded_qa={weights['grounded_qa']}",
    ]
    train_cfg = load_config(overrides)
    adapter_path = run_sft(train_cfg)
    trained_runs.append((seed, overrides, adapter_path))
    print(f"Completed final SFT seed {seed}; adapter saved at {adapter_path}")

for seed, overrides, adapter_path in trained_runs:
    eval_cfg = load_config(
        overrides
        + [
        "model.backend=sft",
        f"model.adapter_path={json.dumps(str(adapter_path))}",
        "eval.split=test",
        ]
    )
    model = _create_model(eval_cfg)
    metrics = run_evaluation(
        eval_cfg,
        model,
        split="test",
        reports_dir=Path("reports/full/test") / f"seed_{seed}",
    )
    summary["runs"].append({
        "seed": seed,
        "adapter_path": str(adapter_path),
        "test_metrics_path": metrics["predictions_path"].replace("predictions.jsonl", "metrics.json"),
        "test_combined_score": metrics,
    })
    print(f"Completed held-out test evaluation for seed {seed}")

Path("reports/full/final_runs.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
)
print("Saved best configuration and three final-seed runs to reports/full/final_runs.json")
PY

echo "Full run complete. Reports and model artifacts are under reports/." | tee -a "$RUN_LOG"
