"""RAGAS evaluation for C++ RAG prediction files."""

from __future__ import annotations

import csv
import json
import math
import os
import warnings
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from .config_writer import PreparedRun
from .manifest import count_jsonl_rows, file_record, read_json, write_json
from .metrics import RAGAS_SCORE_COLUMNS, TRACE_COLUMNS, prediction_metadata, summarize_scores


DEFAULT_RAGAS_MODEL = "gpt-5.5"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_REASONING_EFFORT = "low"
MAX_ERROR_RATE = 0.10


@dataclass(frozen=True)
class RagasRunResult:
    prepared: PreparedRun
    rows: int
    error_count: int
    error_rate: float
    mean_scores_path: Path
    scores_path: Path


def evaluate_ragas_runs(pre_eval_root: Path, prepared: list[PreparedRun], force: bool) -> list[RagasRunResult]:
    _load_env(pre_eval_root / ".env")
    project_root = pre_eval_root.parent.parent
    results: list[RagasRunResult] = []
    for item in prepared:
        result = evaluate_ragas_run(project_root, item, force=force)
        results.append(result)
    return results


def evaluate_ragas_run(project_root: Path, item: PreparedRun, force: bool) -> RagasRunResult:
    paths = item.paths
    if not paths.predictions_path.exists():
        raise RuntimeError(f"predictions.jsonl not found: {paths.predictions_path}")
    if not force:
        existing = _existing_ragas_result(item)
        if existing is not None:
            _write_ragas_success_manifest(project_root, item, existing)
            return RagasRunResult(
                prepared=item,
                rows=int(existing["rows"]),
                error_count=int(existing["ragas_error_count"]),
                error_rate=float(existing["ragas_error_rate"]),
                mean_scores_path=paths.ragas_mean_score_path,
                scores_path=paths.ragas_scores_path,
            )

    prediction_rows = _load_prediction_rows(paths.predictions_path)
    if len(prediction_rows) != item.run.limit:
        raise RuntimeError(f"predictions rows mismatch: expected {item.run.limit}, got {len(prediction_rows)}")

    _require_openai_key()
    ragas_records = _run_ragas(prediction_rows)
    score_rows = _merge_scores(item, prediction_rows, ragas_records)
    summary = summarize_scores(score_rows)
    _write_scores_csv(paths.ragas_scores_path, score_rows)
    _write_mean_csv(paths.ragas_mean_score_path, item, summary)
    if summary["ragas_error_rate"] > MAX_ERROR_RATE:
        _write_ragas_failure(item, f"RAGAS error_rate exceeded {MAX_ERROR_RATE}: {summary['ragas_error_rate']}", summary)
        raise RuntimeError(f"RAGAS error_rate exceeded {MAX_ERROR_RATE}: {summary['ragas_error_rate']}")

    _write_ragas_success_manifest(project_root, item, summary)
    return RagasRunResult(
        prepared=item,
        rows=len(score_rows),
        error_count=int(summary["ragas_error_count"]),
        error_rate=float(summary["ragas_error_rate"]),
        mean_scores_path=paths.ragas_mean_score_path,
        scores_path=paths.ragas_scores_path,
    )


def _run_ragas(prediction_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.llms.base import LangchainLLMWrapper
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    model = os.getenv("RAGAS_MODEL", DEFAULT_RAGAS_MODEL)
    embedding_model = os.getenv("RAGAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    reasoning_effort = os.getenv("RAGAS_REASONING_EFFORT", DEFAULT_REASONING_EFFORT)
    llm = LangchainLLMWrapper(
        ChatOpenAI(model=model, reasoning_effort=reasoning_effort),
        bypass_temperature=True,
        bypass_n=True,
    )
    embeddings = OpenAIEmbeddings(model=embedding_model)
    dataset = EvaluationDataset.from_list(
        [
            {
                "user_input": row["user_input"],
                "response": row["response"],
                "retrieved_contexts": row["retrieved_contexts"],
                "reference": row["reference"],
            }
            for row in prediction_rows
        ]
    )
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(name="faithfulness"),
            ResponseRelevancy(name="answer_relevancy"),
            LLMContextPrecisionWithReference(name="context_precision"),
            LLMContextRecall(name="context_recall"),
        ],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
        show_progress=False,
    )
    return _evaluation_result_records(result)


def _evaluation_result_records(result: Any) -> list[dict[str, Any]]:
    if hasattr(result, "to_pandas"):
        return result.to_pandas().to_dict(orient="records")
    if hasattr(result, "scores"):
        return [dict(row) for row in result.scores]
    raise RuntimeError("Unsupported RAGAS EvaluationResult shape")


def _merge_scores(
    item: PreparedRun,
    prediction_rows: list[dict[str, Any]],
    ragas_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(prediction_rows) != len(ragas_records):
        raise RuntimeError(f"RAGAS row count mismatch: expected {len(prediction_rows)}, got {len(ragas_records)}")

    rows: list[dict[str, Any]] = []
    for prediction, ragas_record in zip(prediction_rows, ragas_records):
        row = {
            "sample_id": prediction.get("sample_id"),
            "dataset": prediction.get("dataset", item.run.dataset),
            "split": prediction.get("split", "test"),
            "chunk_size": item.run.chunk_size,
            "chunk_overlap": item.run.chunk_overlap,
            "retrieval_top_k": item.run.retrieval_top_k,
        }
        for column in RAGAS_SCORE_COLUMNS:
            row[column] = _score_value(ragas_record, column)
        row.update(prediction_metadata(prediction))
        row["ragas_error"] = "missing_score" if any(row.get(column) is None for column in RAGAS_SCORE_COLUMNS) else ""
        rows.append(row)
    return rows


def _existing_ragas_result(item: PreparedRun) -> dict[str, Any] | None:
    paths = item.paths
    if not paths.ragas_scores_path.exists() or not paths.ragas_mean_score_path.exists():
        return None
    summary = _read_first_csv_row(paths.ragas_mean_score_path)
    rows = int(float(summary.get("rows") or count_jsonl_rows(paths.ragas_scores_path) - 1))
    error_rate = float(summary.get("ragas_error_rate") or 0.0)
    if rows != item.run.limit or count_jsonl_rows(paths.ragas_scores_path) - 1 != rows or error_rate > MAX_ERROR_RATE:
        return None
    return {
        "rows": rows,
        "ragas_error_count": int(float(summary.get("ragas_error_count") or 0)),
        "ragas_error_rate": error_rate,
    }


def _load_prediction_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"predictions.jsonl is empty: {path}")
    return rows


def _write_scores_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "sample_id",
        "dataset",
        "split",
        "chunk_size",
        "chunk_overlap",
        "retrieval_top_k",
        *RAGAS_SCORE_COLUMNS,
        *TRACE_COLUMNS,
        "ragas_error",
    ]
    _write_csv(path, columns, rows)


def _write_mean_csv(path: Path, item: PreparedRun, summary: dict[str, Any]) -> None:
    row = {
        "dataset": item.run.dataset,
        "dataset_variant": item.run.dataset_variant,
        "run_id": item.run.run_id,
        "chunk_size": item.run.chunk_size,
        "chunk_overlap": item.run.chunk_overlap,
        "retrieval_top_k": item.run.retrieval_top_k,
        **summary,
    }
    _write_csv(path, list(row.keys()), [row])


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _write_ragas_success_manifest(project_root: Path, item: PreparedRun, summary: dict[str, Any]) -> None:
    if item.paths.error_path.exists():
        item.paths.error_path.unlink()
    manifest = read_json(item.paths.run_manifest_path) if item.paths.run_manifest_path.exists() else {}
    artifacts = manifest.setdefault("artifacts", {})
    artifacts["ragas_scores"] = _repo_file_record(project_root, item.paths.ragas_scores_path)
    artifacts["ragas_mean_score"] = _repo_file_record(project_root, item.paths.ragas_mean_score_path)
    manifest["status"] = "ok" if int(summary["ragas_error_count"]) == 0 else "partial_ok"
    manifest["ragas"] = {
        "provider": "openai",
        "model": os.getenv("RAGAS_MODEL", DEFAULT_RAGAS_MODEL),
        "embedding_model": os.getenv("RAGAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        "ragas_version": _package_version("ragas"),
        "openai_version": _package_version("openai"),
        "scores_path": _repo_relative(project_root, item.paths.ragas_scores_path),
        "mean_score_path": _repo_relative(project_root, item.paths.ragas_mean_score_path),
        "reasoning_effort_requested": os.getenv("RAGAS_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
        "reasoning_effort_applied": True,
        "rows": summary["rows"],
        "error_count": summary["ragas_error_count"],
        "error_rate": summary["ragas_error_rate"],
    }
    write_json(item.paths.run_manifest_path, manifest)


def _write_ragas_failure(item: PreparedRun, message: str, summary: dict[str, Any]) -> None:
    error = {"status": "error", "stage": "ragas", "message": message, "summary": summary}
    write_json(item.paths.error_path, error)
    if item.paths.run_manifest_path.exists():
        manifest = read_json(item.paths.run_manifest_path)
        manifest["status"] = "error"
        manifest["error"] = error
        write_json(item.paths.run_manifest_path, manifest)


def _read_first_csv_row(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return next(reader)


def _load_env(path: Path) -> None:
    from dotenv import load_dotenv

    load_dotenv(path)
    if "OPENAI_API_KEY" not in os.environ and "OPEN_API_KEY" in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["OPEN_API_KEY"]


def _require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for RAGAS evaluation")


def _clean_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(number):
        return None
    return number


def _score_value(record: dict[str, Any], column: str) -> float | None:
    aliases = {
        "context_precision": (
            "context_precision",
            "context_precision_with_reference",
            "llm_context_precision_with_reference",
        )
    }
    for key in aliases.get(column, (column,)):
        value = _clean_number(record.get(key))
        if value is not None:
            return value
    return None


def _csv_value(value: Any) -> Any:
    return "" if value is None else value


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _repo_file_record(project_root: Path, path: Path) -> dict[str, Any]:
    record = file_record(path)
    record["path"] = _repo_relative(project_root, path)
    return record


def _repo_relative(project_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)
