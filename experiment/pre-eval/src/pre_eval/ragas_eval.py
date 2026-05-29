"""Evaluate prediction JSONL files with RAGAS."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, evaluate
from ragas.llms.base import LangchainLLMWrapper
from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, ResponseRelevancy

from .config_writer import PreparedRun
from .manifest import file_record, read_json, write_json
from .metrics import RAGAS_SCORE_COLUMNS, prediction_metadata, summarize_scores


SCORE_FIELDS = (
    "sample_id",
    "dataset",
    "split",
    "chunk_size",
    "chunk_overlap",
    "retrieval_top_k",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "retrieve_ms",
    "generate_ms",
    "total_ms",
    "output_tokens",
    "ragas_error",
)

MEAN_FIELDS = (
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


@dataclass(frozen=True)
class RagasRunResult:
    prepared: PreparedRun
    rows: int
    error_count: int
    error_rate: float


def evaluate_ragas_runs(
    pre_eval_root: Path,
    prepared: list[PreparedRun],
    force: bool = False,
) -> list[RagasRunResult]:
    _load_openai_env(pre_eval_root)
    _ensure_openai_key()
    results: list[RagasRunResult] = []
    for item in prepared:
        results.append(evaluate_ragas_run(pre_eval_root, item, force=force))
    return results


def evaluate_ragas_run(pre_eval_root: Path, item: PreparedRun, force: bool = False) -> RagasRunResult:
    paths = item.paths
    if _ragas_ready(paths.ragas_scores_path, paths.ragas_mean_score_path) and not force:
        rows = _read_csv_rows(paths.ragas_scores_path)
        summary = _read_csv_rows(paths.ragas_mean_score_path)[0]
        _write_ragas_manifest(pre_eval_root, item, summary)
        return RagasRunResult(
            prepared=item,
            rows=len(rows),
            error_count=int(summary.get("ragas_error_count") or 0),
            error_rate=float(summary.get("ragas_error_rate") or 0.0),
        )

    predictions = _read_predictions(paths.predictions_path)
    dataset = EvaluationDataset.from_list([_to_ragas_sample(row) for row in predictions])
    result = evaluate(
        dataset,
        metrics=[
            Faithfulness(),
            ResponseRelevancy(),
            LLMContextPrecisionWithReference(),
            LLMContextRecall(),
        ],
        llm=_judge_llm(),
        embeddings=_judge_embeddings(),
        raise_exceptions=False,
        show_progress=False,
    )

    result_df = result.to_pandas()
    score_rows = _score_rows(item, predictions, result_df.to_dict(orient="records"))
    summary = summarize_scores(score_rows)
    if summary["ragas_error_rate"] > 0.10:
        _write_ragas_failure(item, summary)
        raise RuntimeError(f"RAGAS error_rate exceeded 0.10 for {item.run.dataset_variant}/{item.run.run_id}")

    _write_csv(paths.ragas_scores_path, SCORE_FIELDS, score_rows)
    mean_row = _mean_row(item, summary)
    _write_csv(paths.ragas_mean_score_path, MEAN_FIELDS, [mean_row])
    _write_ragas_manifest(pre_eval_root, item, mean_row)
    return RagasRunResult(
        prepared=item,
        rows=int(summary["rows"]),
        error_count=int(summary["ragas_error_count"]),
        error_rate=float(summary["ragas_error_rate"]),
    )


def _to_ragas_sample(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "user_input": row["user_input"],
        "response": row["response"],
        "retrieved_contexts": row["retrieved_contexts"],
        "reference": row["reference"],
    }


def _score_rows(
    item: PreparedRun,
    predictions: list[dict[str, Any]],
    ragas_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for prediction, ragas_row in zip(predictions, ragas_rows):
        score_row: dict[str, Any] = {
            "sample_id": prediction.get("sample_id"),
            "dataset": item.run.dataset,
            "split": prediction.get("split", "test"),
            "chunk_size": item.run.chunk_size,
            "chunk_overlap": item.run.chunk_overlap,
            "retrieval_top_k": item.run.retrieval_top_k,
            "faithfulness": _value(ragas_row, "faithfulness"),
            "answer_relevancy": _value(ragas_row, "answer_relevancy"),
            "context_precision": _value(
                ragas_row,
                "context_precision",
                "context_precision_with_reference",
                "llm_context_precision_with_reference",
            ),
            "context_recall": _value(ragas_row, "context_recall"),
            "ragas_error": "",
        }
        score_row.update(prediction_metadata(prediction))
        if any(score_row.get(column) == "" for column in RAGAS_SCORE_COLUMNS):
            score_row["ragas_error"] = "missing_score"
        rows.append(score_row)
    return rows


def _mean_row(item: PreparedRun, summary: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {
        "dataset": item.run.dataset,
        "dataset_variant": item.run.dataset_variant,
        "run_id": item.run.run_id,
        "chunk_size": item.run.chunk_size,
        "chunk_overlap": item.run.chunk_overlap,
        "retrieval_top_k": item.run.retrieval_top_k,
    }
    row.update(summary)
    return row


def _write_ragas_manifest(pre_eval_root: Path, item: PreparedRun, mean_row: dict[str, Any]) -> None:
    if item.paths.error_path.exists():
        item.paths.error_path.unlink()
    project_root = pre_eval_root.parent.parent
    manifest = read_json(item.paths.run_manifest_path)
    manifest["status"] = "ok" if float(mean_row["ragas_error_rate"]) == 0.0 else "partial_ok"
    manifest["ragas"] = {
        "provider": "openai",
        "model": _ragas_model(),
        "embedding_model": _embedding_model(),
        "ragas_version": _package_version("ragas"),
        "openai_version": _package_version("openai"),
        "scores_path": _relative_to_root(project_root, item.paths.ragas_scores_path),
        "mean_score_path": _relative_to_root(project_root, item.paths.ragas_mean_score_path),
        "rows": mean_row["rows"],
        "error_count": mean_row["ragas_error_count"],
        "error_rate": mean_row["ragas_error_rate"],
    }
    manifest.setdefault("artifacts", {})
    manifest["artifacts"]["ragas_scores"] = _relative_file_record(project_root, item.paths.ragas_scores_path)
    manifest["artifacts"]["ragas_mean_score"] = _relative_file_record(project_root, item.paths.ragas_mean_score_path)
    write_json(item.paths.run_manifest_path, manifest)


def _write_ragas_failure(item: PreparedRun, summary: dict[str, Any]) -> None:
    error = {
        "status": "error",
        "stage": "ragas",
        "message": "RAGAS error_rate exceeded policy",
        "summary": summary,
    }
    write_json(item.paths.error_path, error)
    if item.paths.run_manifest_path.exists():
        manifest = read_json(item.paths.run_manifest_path)
        manifest["status"] = "error"
        manifest["error"] = error
        write_json(item.paths.run_manifest_path, manifest)


def _read_predictions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise RuntimeError(f"predictions.jsonl not found: {path}")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError(f"predictions.jsonl is empty: {path}")
    return rows


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _write_csv(path: Path, fieldnames: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _ragas_ready(scores_path: Path, mean_path: Path) -> bool:
    return scores_path.is_file() and mean_path.is_file()


def _load_openai_env(pre_eval_root: Path) -> None:
    load_dotenv(pre_eval_root / ".env")
    if "OPENAI_API_KEY" not in os.environ and "OPEN_API_KEY" in os.environ:
        os.environ["OPENAI_API_KEY"] = os.environ["OPEN_API_KEY"]


def _ensure_openai_key() -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for RAGAS evaluation")


def _judge_llm() -> LangchainLLMWrapper:
    llm = ChatOpenAI(
        model=_ragas_model(),
        reasoning_effort=os.environ.get("RAGAS_REASONING_EFFORT", "low"),
    )
    return LangchainLLMWrapper(llm, bypass_temperature=True, bypass_n=True)


def _judge_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=_embedding_model())


def _ragas_model() -> str:
    return os.environ.get("RAGAS_MODEL", "gpt-5.5")


def _embedding_model() -> str:
    return os.environ.get("RAGAS_EMBEDDING_MODEL", "text-embedding-3-small")


def _value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and value == value:
            return value
    return ""


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _relative_file_record(root: Path, path: Path) -> dict[str, Any]:
    record = file_record(path)
    record["path"] = _relative_to_root(root, path)
    return record


def _relative_to_root(pre_eval_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(pre_eval_root))
    except ValueError:
        return str(path)
