"""Generate per-run C++ config files."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .grid import RunSpec
from .manifest import file_record, read_json, write_json
from .paths import RunPaths, paths_for_run


@dataclass(frozen=True)
class PreparedRun:
    run: RunSpec
    paths: RunPaths


def prepare_runs(pre_eval_root: Path, runs: list[RunSpec]) -> list[PreparedRun]:
    project_root = pre_eval_root.parent.parent
    prepared: list[PreparedRun] = []
    for run in runs:
        run_paths = paths_for_run(pre_eval_root, run)
        write_run_configs(project_root, run, run_paths)
        write_run_manifest(project_root, run, run_paths)
        prepared.append(PreparedRun(run=run, paths=run_paths))
    return prepared


def write_run_configs(project_root: Path, run: RunSpec, run_paths: RunPaths) -> None:
    run_paths.run_dir.mkdir(parents=True, exist_ok=True)
    run_paths.index_dir.mkdir(parents=True, exist_ok=True)

    model_template_path = project_root / "configs" / "model.yaml"
    retrieval_template_path = _retrieval_template_path(project_root, run)
    retrieval_template = _load_retrieval_template(retrieval_template_path)
    _write_model_config(model_template_path, run_paths.model_config_path, retrieval_template)
    _write_retrieval_config(
        run_paths.retrieval_config_path,
        project_root,
        run,
        run_paths,
        retrieval_template,
    )


def write_run_manifest(project_root: Path, run: RunSpec, run_paths: RunPaths) -> None:
    model_template_path = project_root / "configs" / "model.yaml"
    retrieval_template_path = _retrieval_template_path(project_root, run)
    existing = read_json(run_paths.run_manifest_path) if run_paths.run_manifest_path.exists() else {}
    manifest = {
        "status": "prepared",
        "dataset": run.dataset,
        "dataset_variant": run.dataset_variant,
        "variant": run.variant,
        "run_id": run.run_id,
        "index_id": run.index_id,
        "chunk_size": run.chunk_size,
        "chunk_overlap": run.chunk_overlap,
        "retrieval_top_k": run.retrieval_top_k,
        "limit": run.limit,
        "paths": {
            "index_dir": _repo_relative(project_root, run_paths.index_dir),
            "run_dir": _repo_relative(project_root, run_paths.run_dir),
            "model_config_path": _repo_relative(project_root, run_paths.model_config_path),
            "retrieval_config_path": _repo_relative(project_root, run_paths.retrieval_config_path),
            "predictions_path": _repo_relative(project_root, run_paths.predictions_path),
        },
        "templates": {
            "model": _repo_file_record(project_root, model_template_path),
            "retrieval": _repo_file_record(project_root, retrieval_template_path),
        },
        "generated": {
            "model_config": _repo_file_record(project_root, run_paths.model_config_path),
            "retrieval_config": _repo_file_record(project_root, run_paths.retrieval_config_path),
        },
    }
    if isinstance(existing.get("ragas"), dict):
        manifest["ragas"] = existing["ragas"]
    write_json(run_paths.run_manifest_path, manifest)


def _write_model_config(template_path: Path, output_path: Path, retrieval_template: dict[str, Any]) -> None:
    shutil.copyfile(template_path, output_path)
    prompt_path = retrieval_template["prompt"]["system_prompt_path"]
    with output_path.open("a", encoding="utf-8") as file:
        file.write(f'\nprompt_system_path: "{prompt_path}"\n')


def _retrieval_template_path(project_root: Path, run: RunSpec) -> Path:
    path = project_root / "configs" / f"retrieval_{run.dataset}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Retrieval template not found: {path}")
    return path


def _write_retrieval_config(
    path: Path,
    project_root: Path,
    run: RunSpec,
    run_paths: RunPaths,
    template: dict[str, Any],
) -> None:
    prompt = template["prompt"]
    content = "\n".join(
        [
            f'data_dir: "{template["data_dir"]}"',
            f'index_path: "{_repo_relative(project_root, run_paths.index_dir / "faiss.index")}"',
            f'chunk_store_path: "{_repo_relative(project_root, run_paths.index_dir / "chunks.jsonl")}"',
            "",
            f"chunk_size: {run.chunk_size}",
            f"chunk_overlap: {run.chunk_overlap}",
            f"top_k: {run.retrieval_top_k}",
            "",
            "prompt:",
            f'  system_prompt_path: "{prompt["system_prompt_path"]}"',
            f'  context_section: "{prompt["context_section"]}"',
            f'  context_item_label: "{prompt["context_item_label"]}"',
            f'  query_section: "{prompt["query_section"]}"',
            f'  output_section: "{prompt["output_section"]}"',
            "",
        ]
    )
    path.write_text(content, encoding="utf-8")


def _load_retrieval_template(path: Path) -> dict[str, Any]:
    raw: dict[str, Any] = {}
    prompt: dict[str, str] = {}
    in_prompt = False
    for line_no, original_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = original_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if line == "prompt:":
            in_prompt = True
            continue
        if in_prompt:
            if not line.startswith("  "):
                raise ValueError(f"Unsupported retrieval template structure at {path}:{line_no}")
            key, value = _split_key_value(path, line_no, line.strip())
            prompt[key] = str(_parse_scalar(value))
            continue
        key, value = _split_key_value(path, line_no, line)
        raw[key] = _parse_scalar(value)

    raw["prompt"] = prompt
    _validate_retrieval_template(path, raw)
    return raw


def _validate_retrieval_template(path: Path, raw: dict[str, Any]) -> None:
    for key in ("data_dir", "prompt"):
        if key not in raw:
            raise ValueError(f"Missing retrieval template key at {path}: {key}")
    prompt = raw["prompt"]
    for key in ("system_prompt_path", "context_section", "context_item_label", "query_section", "output_section"):
        if key not in prompt:
            raise ValueError(f"Missing retrieval prompt key at {path}: {key}")


def _split_key_value(path: Path, line_no: int, line: str) -> tuple[str, str]:
    if ":" not in line:
        raise ValueError(f"Expected key/value at {path}:{line_no}")
    key, value = line.split(":", 1)
    key = key.strip()
    value = value.strip()
    if not key or not value:
        raise ValueError(f"Invalid key/value at {path}:{line_no}")
    return key, value


def _parse_scalar(value: str) -> int | str:
    if value.startswith(('"', "'")) and value.endswith(('"', "'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        return value


def _repo_relative(project_root: Path, path: Path) -> str:
    try:
        return str(path.relative_to(project_root))
    except ValueError:
        return str(path)


def _repo_file_record(project_root: Path, path: Path) -> dict[str, Any]:
    record = file_record(path)
    record["path"] = _repo_relative(project_root, path)
    return record
