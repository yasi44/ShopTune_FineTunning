#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

host="${LOAD_TEST_HOST:-http://localhost:8001}"
duration="${LOAD_TEST_DURATION:-60s}"
output_dir="${LOAD_TEST_OUTPUT_DIR:-reports/load}"
mkdir -p "$output_dir"

if ! command -v locust >/dev/null 2>&1; then
  echo 'Locust is required. Install project dev dependencies with: python -m pip install -e ".[dev]"' >&2
  exit 1
fi

for users in 1 8 32; do
  echo "Running $users concurrent users against $host for $duration"
  LOAD_TEST_USERS="$users" \
  LOAD_TEST_CACHE_CSV="$output_dir/cache_users_${users}.csv" \
  locust \
    --locustfile tests/load/locustfile.py \
    --headless \
    --host "$host" \
    --users "$users" \
    --spawn-rate "$users" \
    --run-time "$duration" \
    --csv "$output_dir/users_${users}" \
    --csv-full-history \
    --html "$output_dir/users_${users}.html" \
    --only-summary
done

python -m shoptune.eval.load_report --load-dir "$output_dir"
