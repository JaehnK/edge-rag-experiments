"""Grid loading and run expansion for pre-eval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class DatasetSpec:
    dataset: str
    variant: str

    @property
    def dataset_variant(self) -> str:
        return f"{self.dataset}_{self.variant}"

    @classmethod
    def parse(cls, value: str) -> "DatasetSpec":
        if "_" not in value:
            raise ValueError(f"Dataset must include a variant suffix: {value}")
        dataset, variant = value.rsplit("_", 1)
        if not dataset or not variant:
            raise ValueError(f"Invalid dataset variant: {value}")
        return cls(dataset=dataset, variant=variant)


@dataclass(frozen=True)
class RunSpec:
    dataset: str
    dataset_variant: str
    variant: str
    chunk_size: int
    chunk_overlap: int
    retrieval_top_k: int
    limit: int

    @property
    def run_id(self) -> str:
        return f"cs_{self.chunk_size}__k_{self.retrieval_top_k}"

    @property
    def index_id(self) -> str:
        return f"cs_{self.chunk_size}"


@dataclass(frozen=True)
class GridSpec:
    datasets: tuple[DatasetSpec, ...]
    chunk_size: tuple[int, ...]
    chunk_overlap: int
    retrieval_top_k: tuple[int, ...]
    limit: int

    def iter_runs(
        self,
        dataset: str | None = None,
        chunk_size: int | None = None,
        retrieval_top_k: int | None = None,
        limit_override: int | None = None,
    ) -> list[RunSpec]:
        runs: list[RunSpec] = []
        selected_limit = self.limit if limit_override is None else limit_override
        if selected_limit <= 0:
            raise ValueError("limit must be positive")

        for dataset_spec in self.datasets:
            if dataset is not None and dataset_spec.dataset_variant != dataset:
                continue
            for selected_chunk_size in self.chunk_size:
                if chunk_size is not None and selected_chunk_size != chunk_size:
                    continue
                for selected_top_k in self.retrieval_top_k:
                    if retrieval_top_k is not None and selected_top_k != retrieval_top_k:
                        continue
                    runs.append(
                        RunSpec(
                            dataset=dataset_spec.dataset,
                            dataset_variant=dataset_spec.dataset_variant,
                            variant=dataset_spec.variant,
                            chunk_size=selected_chunk_size,
                            chunk_overlap=self.chunk_overlap,
                            retrieval_top_k=selected_top_k,
                            limit=selected_limit,
                        )
                    )
        return runs

    def index_keys(self, runs: Iterable[RunSpec]) -> set[tuple[str, int]]:
        return {(run.dataset_variant, run.chunk_size) for run in runs}


def load_grid(path: Path) -> GridSpec:
    raw = _load_simple_yaml(path)
    datasets = tuple(DatasetSpec.parse(str(value)) for value in _require_list(raw, "datasets"))
    chunk_sizes = tuple(int(value) for value in _require_list(raw, "chunk_size"))
    retrieval_top_k = tuple(int(value) for value in _require_list(raw, "retrieval_top_k"))
    chunk_overlap = int(_require_scalar(raw, "chunk_overlap"))
    limit = int(_require_scalar(raw, "limit"))

    if not datasets:
        raise ValueError("datasets must not be empty")
    if not chunk_sizes:
        raise ValueError("chunk_size must not be empty")
    if not retrieval_top_k:
        raise ValueError("retrieval_top_k must not be empty")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if limit <= 0:
        raise ValueError("limit must be positive")
    for value in chunk_sizes:
        if value <= 0:
            raise ValueError("chunk_size values must be positive")
        if chunk_overlap >= value:
            raise ValueError("chunk_overlap must be smaller than every chunk_size")
    for value in retrieval_top_k:
        if value <= 0:
            raise ValueError("retrieval_top_k values must be positive")

    return GridSpec(
        datasets=datasets,
        chunk_size=chunk_sizes,
        chunk_overlap=chunk_overlap,
        retrieval_top_k=retrieval_top_k,
        limit=limit,
    )


def _load_simple_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Grid file not found: {path}")

    data: dict[str, Any] = {}
    current_key: str | None = None
    for line_no, original_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = original_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue

        if line.startswith("  - "):
            if current_key is None or not isinstance(data.get(current_key), list):
                raise ValueError(f"Unexpected list item at {path}:{line_no}")
            data[current_key].append(_parse_scalar(line[4:].strip()))
            continue

        if line.startswith(" "):
            raise ValueError(f"Unsupported indentation at {path}:{line_no}")

        if ":" not in line:
            raise ValueError(f"Expected key/value at {path}:{line_no}")
        key, raw_value = line.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()
        if not key:
            raise ValueError(f"Missing key at {path}:{line_no}")
        if raw_value:
            data[key] = _parse_scalar(raw_value)
            current_key = None
        else:
            data[key] = []
            current_key = key

    return data


def _parse_scalar(value: str) -> int | str:
    if value.startswith(('"', "'")) and value.endswith(('"', "'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        return value


def _require_list(raw: dict[str, Any], key: str) -> list[Any]:
    value = raw.get(key)
    if not isinstance(value, list):
        raise ValueError(f"Grid key must be a list: {key}")
    return value


def _require_scalar(raw: dict[str, Any], key: str) -> Any:
    value = raw.get(key)
    if value is None or isinstance(value, list):
        raise ValueError(f"Grid key must be a scalar: {key}")
    return value
