"""Run the C++ RAG binaries for prepared pre-eval runs."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config_writer import PreparedRun
from .manifest import count_jsonl_rows, file_record, read_json, write_json


@dataclass(frozen=True)
class RunResult:
    prepared: PreparedRun
    index_reused: bool
    predictions_reused: bool
    prediction_rows: int


def run_cpp_rag(pre_eval_root: Path, prepared: list[PreparedRun], force: bool, force_predict: bool) -> list[RunResult]:
    project_root = pre_eval_root.parent.parent
    results: list[RunResult] = []
    for item in prepared:
        result = _run_one(project_root, item, force=force, force_predict=force_predict)
        results.append(result)
    return results


def _run_one(project_root: Path, item: PreparedRun, force: bool, force_predict: bool) -> RunResult:
    paths = item.paths
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    paths.index_dir.mkdir(parents=True, exist_ok=True)

    try:
        index_reused = _index_ready(paths.index_dir) and not force
        if not index_reused:
            _run_ingest(project_root, item)
            _validate_index(paths.index_dir)

        predictions_reused = _predictions_ready(paths.predictions_path, item.run.limit) and not force and not force_predict
        if not predictions_reused:
            summary = _run_query(project_root, item)
            _validate_query_summary(summary, item.run.limit)

        prediction_rows = count_jsonl_rows(paths.predictions_path)
        if prediction_rows != item.run.limit:
            raise RuntimeError(f"predictions rows mismatch: expected {item.run.limit}, got {prediction_rows}")
        _validate_prediction_manifest(paths.predictions_manifest_path, item.run.limit)
        _write_success_manifest(project_root, item, index_reused, predictions_reused, prediction_rows)
        return RunResult(
            prepared=item,
            index_reused=index_reused,
            predictions_reused=predictions_reused,
            prediction_rows=prediction_rows,
        )
    except RuntimeError as exc:
        if not paths.error_path.exists():
            _write_failure(item, str(exc))
        raise


def _run_ingest(project_root: Path, item: PreparedRun) -> None:
    command = [
        "build/rag_ingest",
        "--model_config",
        _repo_relative(project_root, item.paths.model_config_path),
        "--retrieval_config",
        _repo_relative(project_root, item.paths.retrieval_config_path),
    ]
    result = _run_command(project_root, command, item.paths.ingest_stdout_path, item.paths.ingest_stderr_path)
    if result.returncode != 0:
        raise _write_failure(item, "rag_ingest failed", result)


def _run_query(project_root: Path, item: PreparedRun) -> dict[str, Any]:
    dataset_root = project_root / "data" / "beir" / item.run.dataset
    command = [
        "build/rag_query",
        "--model_config",
        _repo_relative(project_root, item.paths.model_config_path),
        "--retrieval_config",
        _repo_relative(project_root, item.paths.retrieval_config_path),
        "--dataset",
        item.run.dataset,
        "--split",
        "test",
        "--questions",
        _repo_relative(project_root, dataset_root / "queries.jsonl"),
        "--qrels",
        _repo_relative(project_root, dataset_root / "qrels" / "test.tsv"),
        "--corpus",
        _repo_relative(project_root, project_root / "data" / "beir" / f"{item.run.dataset}_corpus" / "corpus.jsonl"),
        "--output_jsonl",
        _repo_relative(project_root, item.paths.predictions_path),
        "--limit",
        str(item.run.limit),
    ]
    result = _run_command(project_root, command, item.paths.query_stdout_path, item.paths.query_stderr_path)
    if result.returncode != 0:
        raise _write_failure(item, "rag_query failed", result)
    summary = _parse_stdout_json(result.stdout)
    return summary


def _run_command(project_root: Path, command: list[str], stdout_path: Path, stderr_path: Path) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, cwd=project_root, text=True, capture_output=True, check=False)
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    return result


def _parse_stdout_json(stdout: str) -> dict[str, Any]:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise RuntimeError("rag_query stdout did not contain a JSON object")


def _validate_query_summary(summary: dict[str, Any], expected_rows: int) -> None:
    if summary.get("status") != "ok":
        raise RuntimeError(f"rag_query status is not ok: {summary.get('status')}")
    if summary.get("rows_written") != expected_rows:
        raise RuntimeError(f"rag_query rows_written mismatch: expected {expected_rows}, got {summary.get('rows_written')}")


def _validate_prediction_manifest(path: Path, expected_rows: int) -> None:
    manifest = read_json(path)
    if manifest.get("status") != "ok":
        raise RuntimeError(f"prediction manifest status is not ok: {manifest.get('status')}")
    if manifest.get("rows_written") != expected_rows:
        raise RuntimeError(
            f"prediction manifest rows_written mismatch: expected {expected_rows}, got {manifest.get('rows_written')}"
        )


def _index_ready(index_dir: Path) -> bool:
    return (index_dir / "faiss.index").is_file() and (index_dir / "chunks.jsonl").is_file()


def _validate_index(index_dir: Path) -> None:
    if not _index_ready(index_dir):
        raise RuntimeError(f"index artifacts missing under {index_dir}")
    if count_jsonl_rows(index_dir / "chunks.jsonl") <= 0:
        raise RuntimeError(f"chunk store is empty: {index_dir / 'chunks.jsonl'}")


def _predictions_ready(path: Path, expected_rows: int) -> bool:
    if not path.is_file() or not Path(str(path) + ".manifest.json").is_file():
        return False
    try:
        return count_jsonl_rows(path) == expected_rows and read_json(Path(str(path) + ".manifest.json")).get("status") == "ok"
    except (OSError, json.JSONDecodeError):
        return False


def _write_success_manifest(
    project_root: Path,
    item: PreparedRun,
    index_reused: bool,
    predictions_reused: bool,
    prediction_rows: int,
) -> None:
    if item.paths.error_path.exists():
        item.paths.error_path.unlink()
    manifest = read_json(item.paths.run_manifest_path)
    manifest.update(
        {
            "status": "ok",
            "index_reused": index_reused,
            "predictions_reused": predictions_reused,
            "prediction_rows": prediction_rows,
            "artifacts": {
                "faiss_index": _repo_file_record(project_root, item.paths.index_dir / "faiss.index"),
                "chunk_store": _repo_file_record(project_root, item.paths.index_dir / "chunks.jsonl"),
                "predictions": _repo_file_record(project_root, item.paths.predictions_path),
                "predictions_manifest": _repo_file_record(project_root, item.paths.predictions_manifest_path),
            },
            "logs": {
                "rag_ingest_stdout": _repo_relative(project_root, item.paths.ingest_stdout_path),
                "rag_ingest_stderr": _repo_relative(project_root, item.paths.ingest_stderr_path),
                "rag_query_stdout": _repo_relative(project_root, item.paths.query_stdout_path),
                "rag_query_stderr": _repo_relative(project_root, item.paths.query_stderr_path),
            },
        }
    )
    write_json(item.paths.run_manifest_path, manifest)


def _write_failure(
    item: PreparedRun,
    message: str,
    result: subprocess.CompletedProcess[str] | None = None,
) -> RuntimeError:
    error: dict[str, Any] = {"status": "error", "message": message}
    if result is not None:
        error.update(
            {
                "returncode": result.returncode,
                "stdout_tail": _tail(result.stdout),
                "stderr_tail": _tail(result.stderr),
            }
        )
    write_json(item.paths.error_path, error)
    if item.paths.run_manifest_path.exists():
        manifest = read_json(item.paths.run_manifest_path)
        manifest["status"] = "error"
        manifest["error"] = error
        write_json(item.paths.run_manifest_path, manifest)
    return RuntimeError(message)


def _tail(text: str, max_lines: int = 20) -> list[str]:
    return text.splitlines()[-max_lines:]


def _repo_file_record(project_root: Path, path: Path) -> dict[str, Any]:
    record = file_record(path)
    record["path"] = _repo_relative(project_root, path)
    return record


def _repo_relative(project_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)
