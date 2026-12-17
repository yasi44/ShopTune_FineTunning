"""Run evaluation for a configured model and save metrics plus predictions."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from statistics import mean
from typing import Any

from omegaconf import DictConfig, OmegaConf

from shoptune.data.io import read_jsonl
from shoptune.data.prompts import (
    ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    GROUNDED_QA_SYSTEM_PROMPT,
    SEARCH_RELEVANCE_SYSTEM_PROMPT,
)
from shoptune.data.schemas import Example, ProductAttributes, RelevanceLabel, Task
from shoptune.eval.metrics_extraction import (
    ExtractionMetrics,
    compute_extraction_metrics,
)
from shoptune.eval.metrics_relevance import RelevanceMetrics, compute_relevance_metrics
from shoptune.eval.models import HFLocalModel, OpenAICompatModel, TextModel
from shoptune.eval.parsing import (
    extract_json_objects,
    parse_product_attributes,
    parse_relevance_label,
)
from shoptune.eval.stats import bootstrap_ci
from shoptune.eval.system_metrics import RequestMeasurement, SystemMetrics
from shoptune.utils.config import load_config
from shoptune.utils.logging import get_logger
from shoptune.utils.run_info import collect_run_info, get_git_commit
from shoptune.utils.seed import set_seed

REFUSAL_TEXT = "I don't have that information for this product."
TASK_ORDER: tuple[Task, ...] = (
    "attribute_extraction",
    "search_relevance",
    "grounded_qa",
)
SYSTEM_PROMPTS: dict[Task, str] = {
    "attribute_extraction": ATTRIBUTE_EXTRACTION_SYSTEM_PROMPT,
    "search_relevance": SEARCH_RELEVANCE_SYSTEM_PROMPT,
    "grounded_qa": GROUNDED_QA_SYSTEM_PROMPT,
}


@dataclass(frozen=True)
class Prediction:
    """Keep a validated source example together with its model response."""

    example: Example
    raw_output: str
    parsed_output: ProductAttributes | RelevanceLabel | str | None
    parse_error: str | None
    measurement: RequestMeasurement


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    position = probability * (len(sorted_values) - 1)
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    fraction = position - lower_index
    return sorted_values[lower_index] * (1 - fraction) + sorted_values[upper_index] * fraction


def _bootstrap_metric_intervals(
    sample_count: int,
    statistic: Callable[[list[int]], Mapping[str, float]],
    metric_names: Sequence[str],
    n: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    if sample_count == 0:
        return {}
    if n <= 0:
        raise ValueError("bootstrap_samples must be a positive integer")

    random_generator = random.Random(seed)
    bootstrap_values: dict[str, list[float]] = {name: [] for name in metric_names}
    for _ in range(n):
        indices = random_generator.choices(range(sample_count), k=sample_count)
        values = statistic(indices)
        for name in metric_names:
            bootstrap_values[name].append(values.get(name, 0.0))

    return {
        name: (
            _percentile(sorted(values), 0.025),
            _percentile(sorted(values), 0.975),
        )
        for name, values in bootstrap_values.items()
    }


def _mean_metric(scores: Sequence[float], n: int, seed: int) -> dict[str, Any]:
    if not scores:
        return {"value": None, "ci_95": None}
    score_mean, interval = bootstrap_ci(scores, n=n, seed=seed)
    return {"value": score_mean, "ci_95": list(interval)}


def _metric_with_interval(
    value: float,
    interval: tuple[float, float] | None,
) -> dict[str, Any]:
    return {"value": value, "ci_95": list(interval) if interval is not None else None}


def _json_is_valid(raw_output: str) -> bool:
    try:
        json.loads(raw_output)
    except json.JSONDecodeError:
        candidates, _ = extract_json_objects(raw_output)
        return bool(candidates)
    return True


def _format_prompt(example: Example) -> str:
    return f"{SYSTEM_PROMPTS[example.task]}\n\nInput:\n{example.input}"


def _parse_output(
    example: Example,
    raw_output: str,
) -> tuple[ProductAttributes | RelevanceLabel | str | None, str | None]:
    if example.task == "attribute_extraction":
        return parse_product_attributes(raw_output)
    if example.task == "search_relevance":
        return parse_relevance_label(raw_output)
    return raw_output, None


def _query_group(example: Example) -> str:
    query_id = example.meta.get("query_id")
    if isinstance(query_id, str) and query_id:
        return query_id
    try:
        input_fields = json.loads(example.input)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Relevance input for {example.id!r} is not valid JSON") from exc
    if isinstance(input_fields, dict):
        query = input_fields.get("query")
        if isinstance(query, str) and query:
            return query
    raise ValueError(f"Relevance example {example.id!r} has no query_id or query text")


def _qa_context(example: Example) -> tuple[str, str]:
    try:
        input_fields = json.loads(example.input)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Grounded-QA input for {example.id!r} is not valid JSON") from exc
    if not isinstance(input_fields, dict):
        raise ValueError(f"Grounded-QA input for {example.id!r} must be a JSON object")

    question = input_fields.get("question", input_fields.get("customer_question"))
    facts = input_fields.get("product_facts", input_fields.get("facts"))
    if not isinstance(question, str) or not question:
        raise ValueError(f"Grounded-QA example {example.id!r} has no question")
    if isinstance(facts, str):
        fact_text = facts
    elif facts is not None:
        fact_text = json.dumps(facts, ensure_ascii=False)
    else:
        raise ValueError(f"Grounded-QA example {example.id!r} has no product facts")
    return question, fact_text


def _prediction_record(prediction: Prediction) -> dict[str, Any]:
    parsed = prediction.parsed_output
    if isinstance(parsed, ProductAttributes | RelevanceLabel):
        parsed_value: Any = parsed.model_dump(mode="json")
    else:
        parsed_value = parsed
    return {
        "id": prediction.example.id,
        "task": prediction.example.task,
        "split": prediction.example.split,
        "input": prediction.example.input,
        "gold_output": prediction.example.output,
        "raw_prediction": prediction.raw_output,
        "parsed_prediction": parsed_value,
        "parse_error": prediction.parse_error,
        "latency_seconds": prediction.measurement.latency_seconds,
        "input_tokens_estimate": prediction.measurement.input_tokens,
        "output_tokens_estimate": prediction.measurement.output_tokens,
        "tokens_per_second_estimate": prediction.measurement.tokens_per_second,
        "meta": prediction.example.meta,
    }


def _task_a_metrics(
    predictions: Sequence[Prediction],
    n: int,
    seed: int,
) -> dict[str, Any]:
    examples = [prediction.example for prediction in predictions]
    raw_outputs = [prediction.raw_output for prediction in predictions]
    gold_outputs = [example.output for example in examples]
    input_texts = [example.input for example in examples]
    metrics: ExtractionMetrics = compute_extraction_metrics(
        raw_outputs,
        gold_outputs,
        input_texts,
    )

    json_scores = [float(_json_is_valid(output)) for output in raw_outputs]
    schema_scores = [float(prediction.parsed_output is not None) for prediction in predictions]
    exact_scores: list[float] = []
    for prediction in predictions:
        gold = ProductAttributes.model_validate_json(prediction.example.output)
        exact_scores.append(
            float(
                isinstance(prediction.parsed_output, ProductAttributes)
                and prediction.parsed_output.model_dump() == gold.model_dump()
            )
        )

    attribute_names = sorted(metrics.per_attribute)
    bootstrap_names = ["hallucinated_value_rate"] + [
        f"per_attribute.{attribute}.{metric_name}"
        for attribute in attribute_names
        for metric_name in ("precision", "recall", "f1")
    ]

    def statistic(indices: list[int]) -> Mapping[str, float]:
        sampled = compute_extraction_metrics(
            [raw_outputs[index] for index in indices],
            [gold_outputs[index] for index in indices],
            [input_texts[index] for index in indices],
        )
        values: dict[str, float] = {"hallucinated_value_rate": sampled.hallucinated_value_rate}
        for attribute in attribute_names:
            score = sampled.per_attribute.get(attribute)
            for metric_name in ("precision", "recall", "f1"):
                values[f"per_attribute.{attribute}.{metric_name}"] = (
                    getattr(score, metric_name) if score is not None else 0.0
                )
        return values

    intervals = _bootstrap_metric_intervals(
        len(predictions),
        statistic,
        bootstrap_names,
        n,
        seed,
    )
    per_attribute: dict[str, Any] = {}
    for name, score in metrics.per_attribute.items():
        per_attribute[name] = {
            metric_name: _metric_with_interval(
                getattr(score, metric_name),
                intervals[f"per_attribute.{name}.{metric_name}"],
            )
            for metric_name in ("precision", "recall", "f1")
        }
        per_attribute[name]["counts"] = {
            "true_positives": score.true_positives,
            "false_positives": score.false_positives,
            "false_negatives": score.false_negatives,
        }

    return {
        "example_count": len(predictions),
        "json_validity_rate": _mean_metric(json_scores, n, seed),
        "schema_validity_rate": _mean_metric(schema_scores, n, seed + 1),
        "exact_match_rate": _mean_metric(exact_scores, n, seed + 2),
        "hallucinated_value_rate": _metric_with_interval(
            metrics.hallucinated_value_rate,
            intervals["hallucinated_value_rate"],
        ),
        "per_attribute": per_attribute,
    }


def _task_b_metrics(
    predictions: Sequence[Prediction],
    n: int,
    seed: int,
    confusion_matrix_path: Path,
    logger: Any,
) -> dict[str, Any]:
    gold_labels: list[str] = []
    valid_predictions: list[Prediction] = []
    predicted_labels: list[str] = []
    query_ids: list[str] = []
    for prediction in predictions:
        gold = RelevanceLabel.model_validate_json(prediction.example.output)
        gold_labels.append(gold.label)
        if isinstance(prediction.parsed_output, RelevanceLabel):
            valid_predictions.append(prediction)
            predicted_labels.append(prediction.parsed_output.label)
            query_ids.append(_query_group(prediction.example))

    schema_scores = [
        float(isinstance(prediction.parsed_output, RelevanceLabel)) for prediction in predictions
    ]
    overall_accuracy_scores = [
        float(
            isinstance(prediction.parsed_output, RelevanceLabel)
            and prediction.parsed_output.label == gold.label
        )
        for prediction, gold in zip(
            predictions,
            [RelevanceLabel.model_validate_json(item.example.output) for item in predictions],
            strict=True,
        )
    ]

    output: dict[str, Any] = {
        "example_count": len(predictions),
        "schema_validity_rate": _mean_metric(schema_scores, n, seed),
        "overall_accuracy_including_invalid": _mean_metric(
            overall_accuracy_scores,
            n,
            seed + 1,
        ),
        "valid_prediction_count": len(valid_predictions),
        "invalid_prediction_count": len(predictions) - len(valid_predictions),
        "classification_on_valid_predictions": None,
    }
    if not valid_predictions:
        logger.info(
            "relevance_metrics_skipped",
            reason="no_schema_valid_predictions",
        )
        return output

    valid_gold = [
        gold_labels[index]
        for index, prediction in enumerate(predictions)
        if isinstance(prediction.parsed_output, RelevanceLabel)
    ]
    result: RelevanceMetrics = compute_relevance_metrics(
        valid_gold,
        predicted_labels,
        query_ids,
        confusion_matrix_path=confusion_matrix_path,
    )
    metric_names = ("accuracy", "macro_f1", "ndcg_at_10")
    # Resample whole queries so ranking groups remain intact in each bootstrap replicate.
    query_group_indices: dict[str, list[int]] = {}
    for index, query_id in enumerate(query_ids):
        query_group_indices.setdefault(query_id, []).append(index)
    unique_queries = list(query_group_indices)

    def statistic(indices: list[int]) -> Mapping[str, float]:
        sampled_gold: list[str] = []
        sampled_predictions: list[str] = []
        sampled_queries: list[str] = []
        for bootstrap_query_index, query_index in enumerate(indices):
            query_rows = query_group_indices[unique_queries[query_index]]
            sampled_gold.extend(valid_gold[index] for index in query_rows)
            sampled_predictions.extend(predicted_labels[index] for index in query_rows)
            sampled_queries.extend([str(bootstrap_query_index)] * len(query_rows))
        sampled = compute_relevance_metrics(
            sampled_gold,
            sampled_predictions,
            sampled_queries,
            confusion_matrix_path=None,
        )
        return {
            "accuracy": sampled.accuracy,
            "macro_f1": sampled.macro_f1,
            "ndcg_at_10": sampled.ndcg_at_10,
        }

    intervals = _bootstrap_metric_intervals(
        len(unique_queries),
        statistic,
        metric_names,
        n,
        seed + 2,
    )
    output["classification_on_valid_predictions"] = {
        "accuracy": _metric_with_interval(result.accuracy, intervals["accuracy"]),
        "macro_f1": _metric_with_interval(result.macro_f1, intervals["macro_f1"]),
        "ndcg_at_10": _metric_with_interval(result.ndcg_at_10, intervals["ndcg_at_10"]),
        "confusion_matrix_labels": ["exact", "substitute", "complement", "irrelevant"],
        "confusion_matrix": [list(row) for row in result.confusion_matrix],
        "confusion_matrix_png": str(confusion_matrix_path),
    }
    return output


def _task_c_metrics(
    predictions: Sequence[Prediction],
    n: int,
    seed: int,
    nli_scorer: Any,
    judge_model: TextModel | None,
    logger: Any,
) -> dict[str, Any]:
    from shoptune.eval.metrics_qa import (
        REFUSAL_TEXT,
        compute_qa_metrics,
        judge_qa_answers,
    )

    questions: list[str] = []
    product_facts: list[str] = []
    answers = [prediction.raw_output for prediction in predictions]
    gold_outputs = [prediction.example.output for prediction in predictions]
    for prediction in predictions:
        question, facts = _qa_context(prediction.example)
        questions.append(question)
        product_facts.append(facts)
    answerable = [gold != REFUSAL_TEXT for gold in gold_outputs]

    refusal_metrics = compute_qa_metrics(product_facts, answers, answerable)
    correct_refusal_scores = [
        float(answer == REFUSAL_TEXT)
        for answer, can_answer in zip(answers, answerable, strict=True)
        if not can_answer
    ]
    false_refusal_scores = [
        float(answer == REFUSAL_TEXT)
        for answer, can_answer in zip(answers, answerable, strict=True)
        if can_answer
    ]

    faithfulness_scores: list[float] = []
    if nli_scorer is not None:
        scored_indices = [index for index, answer in enumerate(answers) if answer != REFUSAL_TEXT]
        if scored_indices:
            faithfulness_scores = nli_scorer.score(
                [product_facts[index] for index in scored_indices],
                [answers[index] for index in scored_indices],
            )
            if len(faithfulness_scores) != len(scored_indices):
                raise ValueError("NLI scorer returned a different number of scores than requested")
            if any(
                not math.isfinite(score) or not 0.0 <= score <= 1.0 for score in faithfulness_scores
            ):
                raise ValueError("NLI entailment scores must be probabilities between 0 and 1")
    else:
        logger.info("qa_faithfulness_skipped", reason="NLI scorer is not enabled")

    judge_results = (
        judge_qa_answers(
            questions,
            product_facts,
            answers,
            judge_model,
        )
        if judge_model is not None
        else []
    )
    if judge_model is None:
        logger.info("qa_judge_skipped", reason="no judge model configured")

    return {
        "example_count": len(predictions),
        "faithfulness": _mean_metric(faithfulness_scores, n, seed),
        "correct_refusal_rate": _mean_metric(correct_refusal_scores, n, seed + 1),
        "false_refusal_rate": _mean_metric(false_refusal_scores, n, seed + 2),
        "llm_judge_mean_score": _mean_metric(
            [float(result.score) for result in judge_results],
            n,
            seed + 3,
        ),
        "llm_judge_results": [
            {"score": result.score, "reason": result.reason} for result in judge_results
        ],
        "refusal_rates": {
            "correct_refusal_rate": refusal_metrics.correct_refusal_rate,
            "false_refusal_rate": refusal_metrics.false_refusal_rate,
        },
    }


def _system_metrics_report(
    metrics: SystemMetrics,
    n: int,
    seed: int,
) -> dict[str, Any]:
    measurements = metrics.measurements
    if not measurements:
        return {
            "request_count": 0,
            "latency_p50_seconds": None,
            "latency_p95_seconds": None,
            "mean_tokens_per_second": None,
            "estimated_cost_per_1k_requests": None,
            "confidence_intervals_95": {},
            "token_count_method": "whitespace-delimited word estimate",
        }

    metric_names = ["latency_p50_seconds", "latency_p95_seconds", "mean_tokens_per_second"]
    if metrics.estimated_cost_per_1k_requests is not None:
        metric_names.append("estimated_cost_per_1k_requests")

    def statistic(indices: list[int]) -> Mapping[str, float]:
        sampled = [measurements[index] for index in indices]
        latencies = sorted(item.latency_seconds for item in sampled)
        values: dict[str, float] = {
            "latency_p50_seconds": _percentile(latencies, 0.50),
            "latency_p95_seconds": _percentile(latencies, 0.95),
            "mean_tokens_per_second": mean(item.tokens_per_second for item in sampled),
        }
        input_price = metrics.input_price_per_1k_tokens
        output_price = metrics.output_price_per_1k_tokens
        if input_price is not None and output_price is not None:
            mean_input = mean(item.input_tokens for item in sampled)
            mean_output = mean(item.output_tokens for item in sampled)
            values["estimated_cost_per_1k_requests"] = (
                mean_input * input_price + mean_output * output_price
            )
        return values

    intervals = _bootstrap_metric_intervals(
        len(measurements),
        statistic,
        metric_names,
        n,
        seed,
    )
    return {
        "request_count": len(measurements),
        "latency_p50_seconds": _metric_with_interval(
            metrics.p50_latency_seconds or 0.0,
            intervals["latency_p50_seconds"],
        ),
        "latency_p95_seconds": _metric_with_interval(
            metrics.p95_latency_seconds or 0.0,
            intervals["latency_p95_seconds"],
        ),
        "mean_tokens_per_second": _metric_with_interval(
            metrics.mean_tokens_per_second or 0.0,
            intervals["mean_tokens_per_second"],
        ),
        "estimated_cost_per_1k_requests": (
            _metric_with_interval(
                metrics.estimated_cost_per_1k_requests,
                intervals["estimated_cost_per_1k_requests"],
            )
            if metrics.estimated_cost_per_1k_requests is not None
            else None
        ),
        "confidence_intervals_95": {name: list(interval) for name, interval in intervals.items()},
        "token_count_method": "whitespace-delimited word estimate",
    }


def _create_model(config: DictConfig) -> TextModel:
    backend = OmegaConf.select(config, "model.backend", default="hf")
    if backend in {"hf", "sft", "dpo"}:
        adapter_path = OmegaConf.select(config, "model.adapter_path", default=None)
        if backend in {"sft", "dpo"} and adapter_path is None:
            raise ValueError(f"model={backend} requires an adapter path")
        model = HFLocalModel(config)
        if model.adapter_path is not None:
            adapter_name = (
                model.adapter_path.parent.name
                if model.adapter_path.name == "adapter"
                else model.adapter_path.name
            )
            variant = "DPO" if backend == "dpo" else "LoRA"
            config.model.name = f"{model.model_name} + {variant} ({adapter_name})"
        return model
    if backend == "openai_compat":
        return OpenAICompatModel(config)
    raise ValueError(f"Unsupported model backend: {backend!r}")


def _model_directory_name(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("._-") or "model"


def run_evaluation(
    config: DictConfig,
    model: TextModel,
    *,
    split: str | None = None,
    limit: int | None = None,
    reports_dir: str | Path = "reports/runs",
    nli_scorer: Any = None,
    judge_model: TextModel | None = None,
) -> dict[str, Any]:
    """Evaluate labeled task rows using an injected TextModel and save run artifacts."""
    logger = get_logger(__name__)
    eval_split = split or str(config.eval.split)
    if eval_split not in {"train", "val", "test"}:
        raise ValueError(f"Unsupported evaluation split: {eval_split!r}")
    if limit is not None and (isinstance(limit, bool) or limit <= 0):
        raise ValueError("limit must be a positive integer")

    seed = int(config.eval.seed)
    bootstrap_samples = int(config.eval.bootstrap_samples)
    if bootstrap_samples <= 0:
        raise ValueError("eval.bootstrap_samples must be a positive integer")
    set_seed(seed)

    repository_root = Path(__file__).resolve().parents[3]
    run_info = collect_run_info()
    git_hash = get_git_commit(repository_root)
    run_info["git_commit"] = git_hash
    resolved_config = OmegaConf.to_container(config, resolve=True)
    model_name = str(config.model.name)
    logger.info(
        "evaluation_run_started",
        model=model_name,
        split=eval_split,
        seed=seed,
        git_hash=git_hash,
        config=resolved_config,
        run_info=run_info,
    )

    split_path = Path(str(config.data.processed_dir)) / f"{eval_split}.jsonl"
    examples = [example for example in read_jsonl(split_path) if example.split == eval_split]
    if limit is not None:
        examples = examples[:limit]
    if not examples:
        raise ValueError(f"No examples found for split {eval_split!r} at {split_path}")

    output_dir = Path(reports_dir) / _model_directory_name(model_name)
    prices = (
        config.eval.input_price_per_1k_tokens,
        config.eval.output_price_per_1k_tokens,
    )
    system_metrics = SystemMetrics(*prices)
    predictions: list[Prediction] = []
    task_metrics: dict[str, Any] = {}
    labeled_by_task = {
        task: [example for example in examples if example.task == task and example.output.strip()]
        for task in TASK_ORDER
    }

    for task in TASK_ORDER:
        task_examples = labeled_by_task[task]
        if not task_examples:
            logger.info(
                "evaluation_task_skipped",
                task=task,
                reason="no_labelled_rows",
                split=eval_split,
            )
            continue

        task_predictions: list[Prediction] = []
        for example in task_examples:
            prompt = _format_prompt(example)
            input_text = model.input_text_for_example(example, prompt)

            raw_output = system_metrics.measure_request(
                partial(model.generate_for_example, example, prompt),
                input_tokens=len(input_text.split()),
                output_token_counter=lambda output: len(output.split()),
            )
            parsed_output, parse_error = _parse_output(example, raw_output)
            prediction = Prediction(
                example=example,
                raw_output=raw_output,
                parsed_output=parsed_output,
                parse_error=parse_error,
                measurement=system_metrics.measurements[-1],
            )
            predictions.append(prediction)
            task_predictions.append(prediction)

        if task == "attribute_extraction":
            task_metrics[task] = _task_a_metrics(task_predictions, bootstrap_samples, seed)
        elif task == "search_relevance":
            task_metrics[task] = _task_b_metrics(
                task_predictions,
                bootstrap_samples,
                seed,
                output_dir / "confusion_matrix_relevance.png",
                logger,
            )
        else:
            active_nli = nli_scorer
            if active_nli is None and bool(config.eval.nli_enabled):
                from shoptune.eval.metrics_qa import NLIEntailmentScorer

                active_nli = NLIEntailmentScorer()
            active_judge = judge_model
            judge_model_name = config.eval.judge_model_name
            if active_judge is None and judge_model_name:
                judge_config_candidate = OmegaConf.create(
                    OmegaConf.to_container(config, resolve=True)
                )
                if not isinstance(judge_config_candidate, DictConfig):
                    raise TypeError("Resolved evaluation configuration must be a mapping")
                judge_config = judge_config_candidate
                judge_config.model.name = str(judge_model_name)
                active_judge = _create_model(judge_config)
            task_metrics[task] = _task_c_metrics(
                task_predictions,
                bootstrap_samples,
                seed,
                active_nli,
                active_judge,
                logger,
            )

    ordered_predictions = {item.example.id: item for item in predictions}
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as file:
        for example in examples:
            matched_prediction = ordered_predictions.get(example.id)
            if matched_prediction is not None:
                file.write(
                    json.dumps(_prediction_record(matched_prediction), ensure_ascii=False) + "\n"
                )

    metrics_payload = {
        "model": model_name,
        "split": eval_split,
        "seed": seed,
        "git_hash": git_hash,
        "config": resolved_config,
        "run_info": run_info,
        "example_count": len(predictions),
        "tasks": task_metrics,
        "system": _system_metrics_report(system_metrics, bootstrap_samples, seed),
        "predictions_path": str(prediction_path),
    }
    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "evaluation_run_completed",
        model=model_name,
        split=eval_split,
        evaluated_examples=len(predictions),
        metrics_path=str(metrics_path),
        predictions_path=str(prediction_path),
    )
    return metrics_payload


def _parse_cli_arguments(argv: Sequence[str] | None) -> tuple[int | None, list[str]]:
    parser = argparse.ArgumentParser(description="Evaluate a ShopTune model on a data split.")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N split examples.")
    arguments, overrides = parser.parse_known_args(argv)
    if arguments.limit is not None and arguments.limit <= 0:
        parser.error("--limit must be a positive integer")

    config_overrides: list[str] = []
    for override in overrides:
        if override in {"model=sft", "model=dpo"}:
            config_overrides.append(f"model.backend={override.partition('=')[2]}")
        elif override.startswith("model="):
            config_overrides.append(f"model.name={override.partition('=')[2]}")
        elif override.startswith("split="):
            config_overrides.append(f"eval.split={override.partition('=')[2]}")
        elif override.startswith("backend="):
            config_overrides.append(f"model.backend={override.partition('=')[2]}")
        elif override.startswith("adapter="):
            adapter_path = override.partition("=")[2].replace("\\", "/")
            config_overrides.append(f"model.adapter_path={json.dumps(adapter_path)}")
        else:
            config_overrides.append(override)
    return arguments.limit, config_overrides


def main(argv: Sequence[str] | None = None) -> None:
    """Parse Hydra-style overrides and launch the selected model backend."""
    limit, overrides = _parse_cli_arguments(argv)
    config = load_config(overrides)
    model = _create_model(config)
    metrics = run_evaluation(config, model, limit=limit)
    backend = OmegaConf.select(config, "model.backend")
    if backend in {"sft", "dpo"}:
        from shoptune.train.registry import register_adapter

        adapter_path = OmegaConf.select(config, "model.adapter_path")
        if not isinstance(adapter_path, str) or not adapter_path:
            raise ValueError("model=sft requires a non-empty adapter path")
        model_registry_name = "shoptune-dpo" if backend == "dpo" else "shoptune-sft"
        register_adapter(adapter_path, metrics, model_name=model_registry_name)

    from shoptune.eval.report import generate_report

    report_path = generate_report()
    get_logger(__name__).info("evaluation_comparison_report_updated", path=str(report_path))


if __name__ == "__main__":
    main()
