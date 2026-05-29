"""Build aggregate CSV reports for pre-eval runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


SUMMARY_FIELDS = (
    "dataset",
    "dataset_variant",
    "run_id",
    "chunk_size",
    "chunk_overlap",
    "retrieval_top_k",
    "rows",
    "ragas_error_count",
    "ragas_error_rate",
    "mean_faithfulness",
    "mean_answer_relevancy",
    "mean_context_precision",
    "mean_context_recall",
    "retrieve_ms_mean",
    "generate_ms_mean",
    "total_ms_mean",
    "output_tokens_mean",
)

BEST_FIELDS = (
    "dataset_variant",
    "criterion",
    "run_id",
    "chunk_size",
    "retrieval_top_k",
    "value",
    "mean_faithfulness",
    "mean_answer_relevancy",
    "mean_context_precision",
    "mean_context_recall",
    "total_ms_mean",
)


def write_reports(pre_eval_root: Path) -> tuple[Path, Path]:
    reports_dir = pre_eval_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = _collect_summary_rows(pre_eval_root)
    summary_path = reports_dir / "summary.csv"
    best_path = reports_dir / "best_by_dataset.csv"
    _write_csv(summary_path, SUMMARY_FIELDS, summary_rows)
    _write_csv(best_path, BEST_FIELDS, _best_rows(summary_rows))
    return summary_path, best_path


def _collect_summary_rows(pre_eval_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    runs_root = pre_eval_root / "runs"
    for path in sorted(runs_root.glob("*/*/ragas_mean_score.csv")):
        if "_jobs" in path.parts:
            continue
        with path.open("r", encoding="utf-8", newline="") as file:
            rows.extend(csv.DictReader(file))
    rows.sort(key=lambda row: (row["dataset"], row["dataset_variant"], int(row["chunk_size"]), int(row["retrieval_top_k"])))
    return rows


def _best_rows(summary_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in summary_rows:
        by_dataset.setdefault(row["dataset_variant"], []).append(row)

    for dataset_variant, rows in sorted(by_dataset.items()):
        for criterion, column, reverse in (
            ("best_context_recall", "mean_context_recall", True),
            ("best_context_precision", "mean_context_precision", True),
            ("best_faithfulness", "mean_faithfulness", True),
            ("best_answer_relevancy", "mean_answer_relevancy", True),
            ("lowest_total_latency", "total_ms_mean", False),
        ):
            candidates = [row for row in rows if _to_float(row.get(column)) is not None]
            if not candidates:
                continue
            selected = sorted(candidates, key=lambda row: _to_float(row[column]) or 0.0, reverse=reverse)[0]
            output.append(_best_row(dataset_variant, criterion, column, selected))
    return output


def _best_row(dataset_variant: str, criterion: str, column: str, selected: dict[str, Any]) -> dict[str, Any]:
    return {
        "dataset_variant": dataset_variant,
        "criterion": criterion,
        "run_id": selected["run_id"],
        "chunk_size": selected["chunk_size"],
        "retrieval_top_k": selected["retrieval_top_k"],
        "value": selected[column],
        "mean_faithfulness": selected.get("mean_faithfulness"),
        "mean_answer_relevancy": selected.get("mean_answer_relevancy"),
        "mean_context_precision": selected.get("mean_context_precision"),
        "mean_context_recall": selected.get("mean_context_recall"),
        "total_ms_mean": selected.get("total_ms_mean"),
    }


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
