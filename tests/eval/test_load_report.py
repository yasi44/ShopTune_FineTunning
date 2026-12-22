"""Tests for load report generation from fake Locust and cache CSVs."""

import csv

from shoptune.eval.load_report import generate_load_report, read_load_results

HEADERS = [
    "Type",
    "Name",
    "Request Count",
    "Failure Count",
    "Median Response Time",
    "Average Response Time",
    "Min Response Time",
    "Max Response Time",
    "Requests/s",
    "Failures/s",
    "50%",
    "95%",
    "99%",
]


def _write_locust_csv(directory, users, throughput, p50, p95, p99):
    rows = [
        {
            "Type": "",
            "Name": "Aggregated",
            "Request Count": "1000",
            "Failure Count": "10",
            "Median Response Time": str(p50),
            "Average Response Time": str(p50),
            "Min Response Time": "1",
            "Max Response Time": str(p99),
            "Requests/s": str(throughput),
            "Failures/s": "0.1",
            "50%": str(p50),
            "95%": str(p95),
            "99%": str(p99),
        },
        {
            "Type": "POST",
            "Name": "/v1/extract-attributes",
            "Request Count": "400",
            "Failure Count": "3",
            "Median Response Time": str(p50),
            "Average Response Time": str(p50),
            "Min Response Time": "1",
            "Max Response Time": str(p99),
            "Requests/s": str(throughput * 0.5),
            "Failures/s": "0.03",
            "50%": str(p50),
            "95%": str(p95 * 0.6),
            "99%": str(p99 * 0.6),
        },
        {
            "Type": "POST",
            "Name": "/v1/answer-question",
            "Request Count": "200",
            "Failure Count": "2",
            "Median Response Time": str(p50),
            "Average Response Time": str(p50),
            "Min Response Time": "1",
            "Max Response Time": str(p99),
            "Requests/s": str(throughput * 0.2),
            "Failures/s": "0.02",
            "50%": str(p50),
            "95%": str(p95 * 1.6),
            "99%": str(p99 * 1.6),
        },
    ]
    with (directory / f"users_{users}_stats.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=HEADERS)
        writer.writeheader()
        writer.writerows(rows)
    with (directory / f"cache_users_{users}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["users", "cache_hits", "cache_misses", "cache_hit_rate"]
        )
        writer.writeheader()
        writer.writerow(
            {"users": users, "cache_hits": 80, "cache_misses": 20, "cache_hit_rate": 0.8}
        )


def test_load_report_summarizes_fake_locust_csv_and_writes_chart(tmp_path):
    load_dir = tmp_path / "load"
    load_dir.mkdir()
    _write_locust_csv(load_dir, 1, 10, 20, 100, 150)
    _write_locust_csv(load_dir, 8, 50, 30, 130, 190)
    _write_locust_csv(load_dir, 32, 55, 60, 230, 340)

    results = read_load_results(load_dir)
    assert [result.users for result in results] == [1, 8, 32]
    assert results[0].error_rate == 0.01
    assert results[0].cache_hit_rate == 0.8
    assert results[-1].p99_ms == 340

    output = generate_load_report(
        load_dir,
        tmp_path / "load_test.md",
        metadata={
            "Hardware": "CPU test fixture",
            "Model variant": "BF16",
            "Inference server": "vLLM",
            "Server version": "test-version",
            "Git commit": "abcdef0",
        },
    )
    markdown = output.read_text(encoding="utf-8")
    assert "Requests/sec" in markdown
    assert "Cache hit rate" in markdown
    assert "starts climbing sharply between 8 and 32 users" in markdown
    assert "inspect retrieval/PostgreSQL" in markdown
    assert (load_dir / "latency_vs_concurrency.png").is_file()
