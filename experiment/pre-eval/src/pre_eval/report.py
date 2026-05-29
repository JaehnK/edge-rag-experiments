"""Build CSV reports from completed pre-eval runs."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .manifest import read_json
from .metrics import MEAN_COLUMNS


SUMMARY_COLUMNS = [
    "dataset",
    "dataset_variant",
    "run_id",
    "index_id",
    "chunk_size",
    "chunk_overlap",
    "retrieval_top_k",
    "limit",
    "prediction_rows",
    "rows",
    "ragas_error_count",
    "ragas_error_rate",
    *MEAN_COLUMNS,
    "status",
]

BEST_CRITERIA = [
    ("best_context_recall", "mean_context_recall", "max"),
    ("best_context_precision", "mean_context_precision", "max"),
    ("best_faithfulness", "mean_faithfulness", "max"),
    ("best_answer_relevancy", "mean_answer_relevancy", "max"),
    ("lowest_total_latency", "total_ms_mean", "min"),
]


def build_reports(pre_eval_root: Path) -> tuple[Path, Path]:
    reports_dir = pre_eval_root / "reports"
    summary_path = reports_dir / "summary.csv"
    best_path = reports_dir / "best_by_dataset.csv"
    rows = collect_summary_rows(pre_eval_root)
    _write_csv(summary_path, SUMMARY_COLUMNS, rows)
    _write_csv(best_path, ["criterion", "selected_value", *SUMMARY_COLUMNS], _best_rows(rows))
    return summary_path, best_path


def collect_summary_rows(pre_eval_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    runs_root = pre_eval_root / "runs"
    for mean_path in sorted(runs_root.glob("*/*/ragas_mean_score.csv")):
        if "_jobs" in mean_path.parts:
            continue
        run_dir = mean_path.parent
        manifest = read_json(run_dir / "manifest.json") if (run_dir / "manifest.json").exists() else {}
        mean_row = _read_first_csv_row(mean_path)
        row = {
            "dataset": manifest.get("dataset", mean_row.get("dataset")),
            "dataset_variant": manifest.get("dataset_variant", mean_row.get("dataset_variant")),
            "run_id": manifest.get("run_id", mean_row.get("run_id")),
            "index_id": manifest.get("index_id"),
            "chunk_size": manifest.get("chunk_size", mean_row.get("chunk_size")),
            "chunk_overlap": manifest.get("chunk_overlap", mean_row.get("chunk_overlap")),
            "retrieval_top_k": manifest.get("retrieval_top_k", mean_row.get("retrieval_top_k")),
            "limit": manifest.get("limit"),
            "prediction_rows": manifest.get("prediction_rows"),
            "status": manifest.get("status", "unknown"),
        }
        for column in ("rows", "ragas_error_count", "ragas_error_rate", *MEAN_COLUMNS):
            row[column] = mean_row.get(column)
        rows.append(row)
    return rows


def _best_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_dataset: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_dataset.setdefault(str(row.get("dataset_variant")), []).append(row)

    best_rows: list[dict[str, Any]] = []
    for dataset_variant in sorted(by_dataset):
        dataset_rows = by_dataset[dataset_variant]
        for criterion, metric, direction in BEST_CRITERIA:
            selected = _select(dataset_rows, metric, direction)
            if selected is None:
                continue
            best_rows.append({"criterion": criterion, "selected_value": selected.get(metric), **selected})
    return best_rows


def _select(rows: list[dict[str, Any]], metric: str, direction: str) -> dict[str, Any] | None:
    scored = [(row, _number(row.get(metric))) for row in rows]
    scored = [(row, value) for row, value in scored if value is not None]
    if not scored:
        return None
    reverse = direction == "max"
    return sorted(scored, key=lambda item: item[1], reverse=reverse)[0][0]


def _read_first_csv_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return next(reader)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def _number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
