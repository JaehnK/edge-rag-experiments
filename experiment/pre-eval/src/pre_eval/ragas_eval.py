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
from .manifest import file_record, read_json, write_json
from .metrics import RAGAS_SCORE_COLUMNS, TRACE_COLUMNS, prediction_metadata, summarize_scores


DEFAULT_RAGAS_MODEL = "gpt-5-mini"
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"
DEFAULT_REASONING_EFFORT = "low"
RAGAS_BATCH_SIZE = 5
RAGAS_MAX_WORKERS = 2
RAGAS_TIMEOUT_SECONDS = 600
RAGAS_MAX_RETRIES = 6
RAGAS_MAX_WAIT_SECONDS = 120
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
    prediction_rows = _load_prediction_rows(paths.predictions_path)
    if len(prediction_rows) != item.run.limit:
        raise RuntimeError(f"predictions rows mismatch: expected {item.run.limit}, got {len(prediction_rows)}")

    reusable_rows = {} if force else _load_reusable_score_rows(item, prediction_rows)
    if len(reusable_rows) == len(prediction_rows):
        score_rows = _ordered_score_rows(prediction_rows, reusable_rows)
        summary = summarize_scores(score_rows)
        if summary["ragas_error_rate"] <= MAX_ERROR_RATE:
            _write_ragas_success_manifest(project_root, item, summary)
            return RagasRunResult(
                prepared=item,
                rows=len(score_rows),
                error_count=int(summary["ragas_error_count"]),
                error_rate=float(summary["ragas_error_rate"]),
                mean_scores_path=paths.ragas_mean_score_path,
                scores_path=paths.ragas_scores_path,
            )

    _require_openai_key()
    score_rows_by_sample_id = dict(reusable_rows)
    pending_rows = [row for row in prediction_rows if _sample_id(row) not in score_rows_by_sample_id]
    for batch in _batches(pending_rows, RAGAS_BATCH_SIZE):
        try:
            ragas_records = _run_ragas(batch)
            batch_score_rows = _merge_scores(item, batch, ragas_records)
        except Exception as exc:
            batch_score_rows = [_failed_score_row(item, row, f"{type(exc).__name__}: {exc}") for row in batch]
        for score_row in batch_score_rows:
            score_rows_by_sample_id[_sample_id(score_row)] = score_row
        partial_rows = _ordered_score_rows(prediction_rows, score_rows_by_sample_id)
        partial_summary = summarize_scores(partial_rows)
        _write_scores_csv(paths.ragas_scores_path, partial_rows)
        _write_mean_csv(paths.ragas_mean_score_path, item, partial_summary)
        _write_ragas_progress_manifest(project_root, item, partial_summary)

    score_rows = _ordered_score_rows(prediction_rows, score_rows_by_sample_id)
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
    from ragas.run_config import RunConfig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

    settings = _ragas_settings()
    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings["model"],
            max_retries=RAGAS_MAX_RETRIES,
            reasoning_effort=settings["reasoning_effort_requested"],
            timeout=RAGAS_TIMEOUT_SECONDS,
        ),
        bypass_temperature=True,
        bypass_n=True,
    )
    embeddings = OpenAIEmbeddings(model=settings["embedding_model"])
    run_config = RunConfig(
        timeout=RAGAS_TIMEOUT_SECONDS,
        max_retries=RAGAS_MAX_RETRIES,
        max_wait=RAGAS_MAX_WAIT_SECONDS,
        max_workers=RAGAS_MAX_WORKERS,
    )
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
        run_config=run_config,
        raise_exceptions=False,
        show_progress=False,
        batch_size=RAGAS_BATCH_SIZE,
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


def _load_reusable_score_rows(item: PreparedRun, prediction_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    paths = item.paths
    if not paths.ragas_scores_path.exists() or not paths.ragas_mean_score_path.exists():
        return {}
    if paths.ragas_scores_path.stat().st_mtime_ns < paths.predictions_path.stat().st_mtime_ns:
        return {}
    if not _ragas_manifest_matches_current_settings(item):
        return {}

    prediction_sample_ids = {_sample_id(row) for row in prediction_rows}
    reusable_rows: dict[str, dict[str, Any]] = {}
    for row in _read_csv_rows(paths.ragas_scores_path):
        sample_id = _sample_id(row)
        if sample_id in prediction_sample_ids and _score_row_complete(row):
            reusable_rows[sample_id] = row
    return reusable_rows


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
    manifest["ragas"] = _ragas_manifest(project_root, item, summary)
    write_json(item.paths.run_manifest_path, manifest)


def _write_ragas_progress_manifest(project_root: Path, item: PreparedRun, summary: dict[str, Any]) -> None:
    manifest = read_json(item.paths.run_manifest_path) if item.paths.run_manifest_path.exists() else {}
    artifacts = manifest.setdefault("artifacts", {})
    artifacts["ragas_scores"] = _repo_file_record(project_root, item.paths.ragas_scores_path)
    artifacts["ragas_mean_score"] = _repo_file_record(project_root, item.paths.ragas_mean_score_path)
    manifest["status"] = "ragas_running"
    manifest["ragas"] = _ragas_manifest(project_root, item, summary)
    write_json(item.paths.run_manifest_path, manifest)


def _ragas_manifest(project_root: Path, item: PreparedRun, summary: dict[str, Any]) -> dict[str, Any]:
    return {
        **_ragas_settings(),
        "ragas_version": _package_version("ragas"),
        "openai_version": _package_version("openai"),
        "scores_path": _repo_relative(project_root, item.paths.ragas_scores_path),
        "mean_score_path": _repo_relative(project_root, item.paths.ragas_mean_score_path),
        "reasoning_effort_applied": True,
        "batch_size": RAGAS_BATCH_SIZE,
        "max_workers": RAGAS_MAX_WORKERS,
        "timeout_seconds": RAGAS_TIMEOUT_SECONDS,
        "max_retries": RAGAS_MAX_RETRIES,
        "max_wait_seconds": RAGAS_MAX_WAIT_SECONDS,
        "resume_policy": "reuse_complete_sample_rows_when_ragas_settings_match",
        "rows": summary["rows"],
        "error_count": summary["ragas_error_count"],
        "error_rate": summary["ragas_error_rate"],
    }


def _write_ragas_failure(item: PreparedRun, message: str, summary: dict[str, Any]) -> None:
    error = {"status": "error", "stage": "ragas", "message": message, "summary": summary}
    write_json(item.paths.error_path, error)
    if item.paths.run_manifest_path.exists():
        manifest = read_json(item.paths.run_manifest_path)
        manifest["status"] = "error"
        manifest["error"] = error
        write_json(item.paths.run_manifest_path, manifest)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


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


def _score_row_complete(row: dict[str, Any]) -> bool:
    return all(_clean_number(row.get(column)) is not None for column in RAGAS_SCORE_COLUMNS)


def _ragas_settings() -> dict[str, str]:
    return {
        "provider": "openai",
        "model": os.getenv("RAGAS_MODEL", DEFAULT_RAGAS_MODEL),
        "embedding_model": os.getenv("RAGAS_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        "reasoning_effort_requested": os.getenv("RAGAS_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
    }


def _ragas_manifest_matches_current_settings(item: PreparedRun) -> bool:
    if not item.paths.run_manifest_path.exists():
        return False
    ragas = read_json(item.paths.run_manifest_path).get("ragas")
    if not isinstance(ragas, dict):
        return False
    return all(ragas.get(key) == value for key, value in _ragas_settings().items())


def _sample_id(row: dict[str, Any]) -> str:
    sample_id = row.get("sample_id")
    if sample_id is None or sample_id == "":
        raise RuntimeError("RAGAS resume requires every prediction row to have sample_id")
    return str(sample_id)


def _ordered_score_rows(
    prediction_rows: list[dict[str, Any]],
    rows_by_sample_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [rows_by_sample_id[_sample_id(row)] for row in prediction_rows if _sample_id(row) in rows_by_sample_id]


def _batches(rows: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [rows[index : index + size] for index in range(0, len(rows), size)]


def _failed_score_row(item: PreparedRun, prediction: dict[str, Any], message: str) -> dict[str, Any]:
    row = {
        "sample_id": prediction.get("sample_id"),
        "dataset": prediction.get("dataset", item.run.dataset),
        "split": prediction.get("split", "test"),
        "chunk_size": item.run.chunk_size,
        "chunk_overlap": item.run.chunk_overlap,
        "retrieval_top_k": item.run.retrieval_top_k,
    }
    for column in RAGAS_SCORE_COLUMNS:
        row[column] = None
    row.update(prediction_metadata(prediction))
    row["ragas_error"] = message
    return row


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
