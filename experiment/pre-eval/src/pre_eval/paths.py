"""Path planning helpers for pre-eval runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .grid import RunSpec


@dataclass(frozen=True)
class RunPaths:
    pre_eval_root: Path
    index_dir: Path
    run_dir: Path
    model_config_path: Path
    retrieval_config_path: Path
    predictions_path: Path
    predictions_manifest_path: Path
    ingest_stdout_path: Path
    ingest_stderr_path: Path
    query_stdout_path: Path
    query_stderr_path: Path
    ragas_scores_path: Path
    ragas_mean_score_path: Path
    run_manifest_path: Path
    error_path: Path


def find_pre_eval_root(grid_path: Path) -> Path:
    resolved = grid_path.resolve()
    if resolved.parent.name == "grids" and resolved.parent.parent.name == "configs":
        return resolved.parent.parent.parent
    return Path.cwd().resolve()


def paths_for_run(pre_eval_root: Path, run: RunSpec) -> RunPaths:
    index_dir = pre_eval_root / "indexes" / run.dataset_variant / run.index_id
    run_dir = pre_eval_root / "runs" / run.dataset_variant / run.run_id
    predictions_path = run_dir / "predictions.jsonl"
    return RunPaths(
        pre_eval_root=pre_eval_root,
        index_dir=index_dir,
        run_dir=run_dir,
        model_config_path=run_dir / "model.yaml",
        retrieval_config_path=run_dir / "retrieval.yaml",
        predictions_path=predictions_path,
        predictions_manifest_path=Path(str(predictions_path) + ".manifest.json"),
        ingest_stdout_path=run_dir / "rag_ingest.stdout.log",
        ingest_stderr_path=run_dir / "rag_ingest.stderr.log",
        query_stdout_path=run_dir / "rag_query.stdout.log",
        query_stderr_path=run_dir / "rag_query.stderr.log",
        ragas_scores_path=run_dir / "ragas_scores.csv",
        ragas_mean_score_path=run_dir / "ragas_mean_score.csv",
        run_manifest_path=run_dir / "manifest.json",
        error_path=run_dir / "error.json",
    )
