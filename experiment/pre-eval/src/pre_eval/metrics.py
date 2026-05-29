"""Metric aggregation helpers for pre-eval reports."""

from __future__ import annotations

import math
from typing import Any


RAGAS_SCORE_COLUMNS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
)

TRACE_COLUMNS = (
    "retrieve_ms",
    "generate_ms",
    "total_ms",
    "output_tokens",
)

MEAN_COLUMNS = (
    "mean_faithfulness",
    "mean_answer_relevancy",
    "mean_context_precision",
    "mean_context_recall",
    "retrieve_ms_mean",
    "generate_ms_mean",
    "total_ms_mean",
    "output_tokens_mean",
)


def prediction_metadata(row: dict[str, Any]) -> dict[str, Any]:
    trace = row.get("trace") or {}
    latency = trace.get("latency_ms") or {}
    return {
        "retrieve_ms": latency.get("retrieval"),
        "generate_ms": latency.get("generation"),
        "total_ms": latency.get("total"),
        "output_tokens": trace.get("output_tokens"),
    }


def mean(values: list[Any]) -> float | None:
    numeric = [float(value) for value in values if _is_number(value)]
    if not numeric:
        return None
    return sum(numeric) / len(numeric)


def missing_score_count(rows: list[dict[str, Any]]) -> int:
    count = 0
    for row in rows:
        if any(not _is_number(row.get(column)) for column in RAGAS_SCORE_COLUMNS):
            count += 1
    return count


def summarize_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "rows": len(rows),
        "ragas_error_count": missing_score_count(rows),
    }
    summary["ragas_error_rate"] = (summary["ragas_error_count"] / len(rows)) if rows else 0.0
    for column in RAGAS_SCORE_COLUMNS:
        summary[f"mean_{column}"] = mean([row.get(column) for row in rows])
    for column in TRACE_COLUMNS:
        summary[f"{column}_mean"] = mean([row.get(column) for row in rows])
    return summary


def _is_number(value: Any) -> bool:
    if value is None or value == "":
        return False
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return not math.isnan(number)
