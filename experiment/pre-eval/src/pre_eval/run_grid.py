"""CLI entrypoint for the pre-eval grid harness."""

from __future__ import annotations

import argparse
from pathlib import Path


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

    if args.dry_run:
        print(f"grid={args.grid}")
        print("dry_run=true")
        print("planning is implemented in the next commit")
        return 0

    parser.error("execution is not implemented yet; use --dry-run or --help")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
