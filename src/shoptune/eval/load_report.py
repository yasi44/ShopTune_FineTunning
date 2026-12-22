"""Summarize Locust concurrency CSVs and render a latency comparison chart."""

from __future__ import annotations

import argparse
import csv
import math
import os
import platform
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


@dataclass(frozen=True)
class LoadResult:
    """Aggregated load-test measurements for one Locust concurrency stage."""

    users: int
    requests_per_second: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    error_rate: float
    cache_hit_rate: float | None
    endpoint_p95_ms: dict[str, float]


def _float(row: dict[str, str], key: str, default: float = 0.0) -> float:
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _locust_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _aggregate_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    return next(
        (row for row in rows if row.get("Name", "").strip().casefold() == "aggregated"), None
    )


def _cache_rate(load_dir: Path, users: int) -> float | None:
    path = load_dir / f"cache_users_{users}.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return None
    row = rows[-1]
    if row.get("cache_hit_rate", "").strip():
        return _float(row, "cache_hit_rate")
    hits = _float(row, "cache_hits")
    misses = _float(row, "cache_misses")
    return hits / (hits + misses) if hits + misses else 0.0


def read_load_results(load_dir: str | Path) -> list[LoadResult]:
    """Read one Locust summary CSV per concurrency and its cache metrics companion."""
    directory = Path(load_dir)
    paths = sorted(
        path
        for path in directory.glob("users_*_stats.csv")
        if not path.name.endswith("_stats_history.csv")
    )
    if not paths:
        raise FileNotFoundError(f"No Locust summary CSVs found in {directory}")
    results: list[LoadResult] = []
    for path in paths:
        match = re.fullmatch(r"users_(\d+)_stats\.csv", path.name)
        if match is None:
            continue
        users = int(match.group(1))
        rows = _locust_rows(path)
        aggregate = _aggregate_row(rows)
        if aggregate is None:
            raise ValueError(f"Locust CSV has no Aggregated row: {path}")
        endpoint_p95 = {
            row.get("Name", ""): _float(row, "95%")
            for row in rows
            if row.get("Name", "").startswith("/v1/")
        }
        request_count = _float(aggregate, "Request Count")
        failures = _float(aggregate, "Failure Count")
        results.append(
            LoadResult(
                users=users,
                requests_per_second=_float(aggregate, "Requests/s"),
                p50_ms=_float(aggregate, "50%", _float(aggregate, "Median Response Time")),
                p95_ms=_float(aggregate, "95%"),
                p99_ms=_float(aggregate, "99%"),
                error_rate=failures / request_count if request_count else 0.0,
                cache_hit_rate=_cache_rate(directory, users),
                endpoint_p95_ms=endpoint_p95,
            )
        )
    if not results:
        raise ValueError(f"No valid users_<count>_stats.csv files found in {directory}")
    return sorted(results, key=lambda result: result.users)


def _detect_hardware() -> str:
    override = os.getenv("LOAD_TEST_HARDWARE_PROFILE", "").strip()
    if override:
        return override
    if shutil.which("nvidia-smi"):
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        gpu = result.stdout.strip().splitlines()
        if result.returncode == 0 and gpu:
            return f"GPU: {', '.join(gpu)}"
    cpu = platform.processor() or platform.machine() or "unknown CPU"
    return f"CPU profile: {cpu}"


def _detect_server() -> tuple[str, str, str]:
    server = os.getenv("LOAD_TEST_SERVER", "").strip()
    if not server:
        running_services: set[str] = set()
        if shutil.which("docker"):
            try:
                services = subprocess.run(
                    ["docker", "compose", "ps", "--services", "--filter", "status=running"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=5,
                )
                if services.returncode == 0:
                    running_services = set(services.stdout.splitlines())
            except subprocess.TimeoutExpired:
                running_services = set()
        if "llama-cpp" in running_services or os.getenv("GGUF_MODEL_FILE"):
            server = "llama.cpp"
        else:
            server = "vLLM"
    variant = os.getenv("LOAD_TEST_MODEL_VARIANT", "").strip()
    if not variant:
        variant = "GGUF" if "llama" in server.casefold() else "AWQ"
    version = os.getenv("LOAD_TEST_SERVER_VERSION", "").strip()
    if not version:
        service = "llama-cpp" if "llama" in server.casefold() else "vllm"
        version_command = (
            ["docker", "compose", "exec", "-T", service, "llama-server", "--version"]
            if service == "llama-cpp"
            else [
                "docker",
                "compose",
                "exec",
                "-T",
                service,
                "python",
                "-c",
                "import vllm; print(vllm.__version__)",
            ]
        )
        if shutil.which("docker"):
            try:
                result = subprocess.run(
                    version_command,
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                version = (
                    result.stdout.strip().splitlines()[-1]
                    if (result.returncode == 0 and result.stdout.strip())
                    else "not available from the running container"
                )
            except subprocess.TimeoutExpired:
                version = "not available (container version query timed out)"
        else:
            version = "not recorded (Docker CLI unavailable)"
    return server, variant, version


def collect_metadata() -> dict[str, str]:
    """Collect explicit deployment metadata and the current git commit."""
    server, variant, version = _detect_server()
    commit = os.getenv("LOAD_TEST_GIT_COMMIT", "").strip()
    if not commit:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        commit = result.stdout.strip() if result.returncode == 0 else "unknown"
    return {
        "Hardware": _detect_hardware(),
        "Model variant": variant,
        "Inference server": server,
        "Server version": version,
        "Git commit": commit,
    }


def _conclusion(results: list[LoadResult]) -> str:
    if len(results) < 2:
        return "Only one concurrency level was recorded, so a latency climb could not be assessed."
    increases = [
        (previous, current, current.p95_ms / previous.p95_ms - 1)
        for previous, current in zip(results, results[1:], strict=False)
        if previous.p95_ms > 0
    ]
    sharp = next((item for item in increases if item[2] >= 0.5), None)
    if sharp is None:
        peak = max(increases, key=lambda item: item[2], default=None)
        if peak is None:
            climb = "p95 latency did not show a measurable increase across the recorded stages"
        else:
            climb = (
                f"the largest p95 increase was {peak[2] * 100:.1f}% between "
                f"{peak[0].users} and {peak[1].users} users"
            )
    else:
        climb = (
            f"p95 latency starts climbing sharply between {sharp[0].users} and "
            f"{sharp[1].users} users ({sharp[2] * 100:.1f}% increase)"
        )

    lowest = results[0]
    highest = results[-1]
    throughput_change = (
        highest.requests_per_second / lowest.requests_per_second - 1
        if (lowest.requests_per_second > 0)
        else 0.0
    )
    if throughput_change < 0.15 and highest.users > lowest.users:
        capacity = "throughput is nearly flat while concurrency rises, which suggests saturation"
    else:
        capacity = (
            f"throughput changes by {throughput_change * 100:.1f}% from the first to last stage"
        )

    endpoints = highest.endpoint_p95_ms
    qa = endpoints.get("/v1/answer-question")
    others = [value for name, value in endpoints.items() if name != "/v1/answer-question"]
    if qa is not None and others and qa > 1.5 * max(others):
        bottleneck = (
            "Q&A is much slower than extraction and relevance, so inspect retrieval/PostgreSQL and "
            "Q&A model-call timings; endpoint latency alone cannot separate those components."
        )
    elif len(endpoints) >= 2 and sharp is not None:
        bottleneck = (
            "Several endpoints share the p95 climb, pointing first to shared model-server or API "
            "capacity; compare model-call histograms with API request latency to separate them."
        )
    else:
        bottleneck = (
            "The load CSVs show end-to-end latency only. Use API model-call histograms and "
            "PostgreSQL query timings to distinguish model-server, API, and database bottlenecks."
        )
    return f"{climb}; {capacity}. Likely bottleneck: {bottleneck}"


def _save_chart(results: list[LoadResult], path: Path) -> None:
    figure = Figure(figsize=(8, 5))
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    users = [result.users for result in results]
    axis.plot(users, [result.p50_ms for result in results], marker="o", label="p50")
    axis.plot(users, [result.p95_ms for result in results], marker="o", label="p95")
    axis.plot(users, [result.p99_ms for result in results], marker="o", label="p99")
    axis.set_title("ShopTune latency vs concurrency")
    axis.set_xlabel("Concurrent users")
    axis.set_ylabel("Response latency (ms)")
    axis.set_xticks(users)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)


def generate_load_report(
    load_dir: str | Path = "reports/load",
    output_path: str | Path = "reports/load_test.md",
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write the markdown summary and its latency chart from Locust CSV files."""
    directory = Path(load_dir)
    results = read_load_results(directory)
    chart_path = directory / "latency_vs_concurrency.png"
    _save_chart(results, chart_path)
    header = metadata or collect_metadata()
    lines = [
        "# ShopTune load test report",
        "",
        "## Run profile",
        "",
        *(f"- **{name}:** {value}" for name, value in header.items()),
        "",
        "## Results",
        "",
        "| Users | Requests/sec | p50 (ms) | p95 (ms) | p99 (ms) | Error rate | Cache hit rate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        hit_rate = "n/a" if result.cache_hit_rate is None else f"{result.cache_hit_rate * 100:.1f}%"
        lines.append(
            f"| {result.users} | {result.requests_per_second:.2f} | {result.p50_ms:.1f} | "
            f"{result.p95_ms:.1f} | {result.p99_ms:.1f} | {result.error_rate * 100:.2f}% | "
            f"{hit_rate} |"
        )
    lines.extend(
        [
            "",
            "## Latency vs concurrency",
            "",
            "![Latency vs concurrency](load/latency_vs_concurrency.png)",
            "",
            "## Conclusion",
            "",
            _conclusion(results),
            "",
        ]
    )
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-dir", default="reports/load")
    parser.add_argument("--output", default="reports/load_test.md")
    arguments = parser.parse_args()
    output = generate_load_report(arguments.load_dir, arguments.output)
    print(f"Load report written to {output}")


if __name__ == "__main__":
    main()
