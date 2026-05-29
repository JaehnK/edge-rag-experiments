"""CLI entrypoint for the pre-eval grid harness."""

from __future__ import annotations

import argparse
from pathlib import Path

from .config_writer import PreparedRun, prepare_runs
from .grid import GridSpec, RunSpec, load_grid
from .paths import find_pre_eval_root, paths_for_run
from .ragas_eval import RagasRunResult, evaluate_ragas_runs
from .report import write_reports
from .subprocess_runner import RunResult, run_cpp_rag


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pre_eval.run_grid",
        description="Run or inspect the C++ RAG pre-evaluation grid.",
    )
    parser.add_argument(
        "--grid",
        type=Path,
        default=Path("configs/grids/default.yaml"),
        help="Path to the grid YAML file. Defaults to configs/grids/default.yaml.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned runs without executing C++ binaries.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Write per-run C++ configs and manifests without executing C++ binaries.",
    )
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Run ingest/prediction only and skip RAGAS evaluation.",
    )
    parser.add_argument(
        "--ragas-only",
        action="store_true",
        help="Evaluate existing predictions without running C++ ingest/query.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recreate selected runs and related indexes.",
    )
    parser.add_argument(
        "--force-predict",
        action="store_true",
        help="Reuse indexes but recreate prediction and RAGAS outputs.",
    )
    parser.add_argument(
        "--dataset",
        choices=("scifact_full", "nq_subset"),
        help="Optional dataset variant filter.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="Optional chunk_size filter.",
    )
    parser.add_argument(
        "--retrieval-top-k",
        type=int,
        help="Optional retrieval_top_k filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Override the grid limit for selected runs.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.ragas_only and args.skip_ragas:
        parser.error("--ragas-only cannot be combined with --skip-ragas")
    if args.force and args.force_predict:
        parser.error("--force cannot be combined with --force-predict")

    if args.prepare_only and args.ragas_only:
        parser.error("--prepare-only cannot be combined with --ragas-only")

    grid, runs = _load_selected_runs(parser, args)
    pre_eval_root = find_pre_eval_root(args.grid)

    if args.dry_run:
        _print_dry_run(args.grid, grid, runs)
        return 0

    if args.prepare_only:
        prepared = prepare_runs(pre_eval_root, runs)
        _print_prepare_result(prepared)
        return 0

    if args.ragas_only:
        prepared = _planned_runs(pre_eval_root, runs)
        try:
            ragas_results = evaluate_ragas_runs(pre_eval_root, prepared, force=args.force or args.force_predict)
            summary_path, best_path = write_reports(pre_eval_root)
        except RuntimeError as exc:
            parser.error(str(exc))
        _print_ragas_results(pre_eval_root, ragas_results, summary_path, best_path)
        return 0

    prepared = prepare_runs(pre_eval_root, runs)
    if args.skip_ragas:
        try:
            results = run_cpp_rag(pre_eval_root, prepared, force=args.force, force_predict=args.force_predict)
        except RuntimeError as exc:
            parser.error(str(exc))
        _print_run_results(results)
        return 0

    try:
        results = run_cpp_rag(pre_eval_root, prepared, force=args.force, force_predict=args.force_predict)
        ragas_results = evaluate_ragas_runs(pre_eval_root, prepared, force=args.force or args.force_predict)
        summary_path, best_path = write_reports(pre_eval_root)
    except RuntimeError as exc:
        parser.error(str(exc))
    _print_run_results(results)
    _print_ragas_results(pre_eval_root, ragas_results, summary_path, best_path)
    return 0


def _load_selected_runs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[GridSpec, list[RunSpec]]:
    try:
        grid = load_grid(args.grid)
        runs = grid.iter_runs(
            dataset=args.dataset,
            chunk_size=args.chunk_size,
            retrieval_top_k=args.retrieval_top_k,
            limit_override=args.limit,
        )
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

    if not runs:
        parser.error("selected filters matched no runs")
    return grid, runs


def _print_dry_run(grid_path: Path, grid: GridSpec, runs: list[RunSpec]) -> None:
    pre_eval_root = find_pre_eval_root(grid_path)
    index_paths: dict[tuple[str, int], Path] = {}
    for run in runs:
        run_paths = paths_for_run(pre_eval_root, run)
        index_paths.setdefault((run.dataset_variant, run.chunk_size), run_paths.index_dir)

    print(f"grid = {grid_path}")
    print(f"pre_eval_root = {pre_eval_root}")
    print("dry_run = true")
    print(f"chunk_overlap = {grid.chunk_overlap} fixed")
    print(f"runs = {len(runs)}")
    print(f"indexes = {len(index_paths)}")
    print(f"expected prediction rows = {sum(run.limit for run in runs)}")
    print("index paths:")
    for key, index_path in index_paths.items():
        print(f"  {key[0]}/cs_{key[1]} -> {_relative_to_root(pre_eval_root, index_path)}")
    print("run paths:")
    for run in runs:
        run_dir = paths_for_run(pre_eval_root, run).run_dir
        print(f"  {run.dataset_variant}/{run.run_id} -> {_relative_to_root(pre_eval_root, run_dir)}")


def _print_prepare_result(prepared: list[PreparedRun]) -> None:
    print(f"prepared runs = {len(prepared)}")
    print("generated configs:")
    for item in prepared:
        model_path = _relative_to_root(item.paths.pre_eval_root, item.paths.model_config_path)
        retrieval_path = _relative_to_root(item.paths.pre_eval_root, item.paths.retrieval_config_path)
        print(f"  {item.run.dataset_variant}/{item.run.run_id} -> {model_path}, {retrieval_path}")


def _print_run_results(results: list[RunResult]) -> None:
    print(f"completed runs = {len(results)}")
    print(f"predictions rows = {sum(result.prediction_rows for result in results)}")
    for result in results:
        run = result.prepared.run
        index_status = "reused" if result.index_reused else "built"
        predictions_status = "reused" if result.predictions_reused else "written"
        print(
            f"  {run.dataset_variant}/{run.run_id} "
            f"index={index_status} predictions={predictions_status} rows={result.prediction_rows} manifest.status=ok"
        )


def _planned_runs(pre_eval_root: Path, runs: list[RunSpec]) -> list[PreparedRun]:
    return [PreparedRun(run=run, paths=paths_for_run(pre_eval_root, run)) for run in runs]


def _print_ragas_results(
    pre_eval_root: Path,
    results: list[RagasRunResult],
    summary_path: Path,
    best_path: Path,
) -> None:
    print(f"ragas runs = {len(results)}")
    print(f"ragas rows = {sum(result.rows for result in results)}")
    for result in results:
        run = result.prepared.run
        print(
            f"  {run.dataset_variant}/{run.run_id} "
            f"rows={result.rows} error_rate={result.error_rate:.4f} manifest.status=ok"
        )
    print(f"summary = {_relative_to_root(pre_eval_root, summary_path)}")
    print(f"best_by_dataset = {_relative_to_root(pre_eval_root, best_path)}")


def _relative_to_root(pre_eval_root: Path, path: Path) -> Path:
    try:
        return path.relative_to(pre_eval_root)
    except ValueError:
        return path


if __name__ == "__main__":
    raise SystemExit(main())
