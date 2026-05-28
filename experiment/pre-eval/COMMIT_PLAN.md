# Pre-Eval Commit Plan

이 문서는 `experiment/pre-eval/` 구현을 어떤 단위로 커밋할지 정리한다. 각 커밋은 가능한 한 작고, 독립적으로 검증 가능한 상태를 목표로 한다.

## 원칙

```text
1. 문서 정책을 구현 기준으로 삼는다.
2. 각 커밋은 최소 하나의 검증 명령을 가진다.
3. RAGAS/OpenAI 의존 구현은 마지막 단계로 미룬다.
4. C++ subprocess smoke 전까지 대량 실행하지 않는다.
5. 루트 C++ 소스와 루트 configs/는 수정하지 않는다.
6. experiment/pre-eval/ 내부 파일만 생성/수정한다.
```

## Commit 1: Scaffold pre-eval Python package

목표:

```text
uv 기반 Python package와 CLI entrypoint를 만든다.
```

포함 파일:

```text
pyproject.toml
configs/grids/default.yaml
src/pre_eval/__init__.py
src/pre_eval/run_grid.py
```

기능:

```text
python -m pre_eval.run_grid --help 실행 가능
기본 CLI 옵션 정의
아직 실제 grid 실행은 하지 않음
```

검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid --help
```

커밋 메시지:

```text
Scaffold pre-eval Python package
```

## Commit 2: Add grid and path planning

목표:

```text
default.yaml을 읽고 18 runs, 6 indexes, 900 expected rows를 계산한다.
```

포함 파일:

```text
src/pre_eval/grid.py
src/pre_eval/paths.py
src/pre_eval/run_grid.py
```

기능:

```text
GridSpec, DatasetSpec, RunSpec 정의
run_id = cs_<chunk_size>__k_<retrieval_top_k>
index_id = cs_<chunk_size>
--dry-run 출력
```

검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml --dry-run
```

기대 확인:

```text
runs = 18
indexes = 6
expected prediction rows = 900
chunk_overlap = 32 fixed
```

커밋 메시지:

```text
Add pre-eval grid planning
```

## Commit 3: Add run config generation and manifests

목표:

```text
run 디렉토리 안에 C++ 바이너리용 model.yaml, retrieval.yaml을 생성한다.
```

포함 파일:

```text
src/pre_eval/config_writer.py
src/pre_eval/manifest.py
src/pre_eval/run_grid.py
```

기능:

```text
루트 configs/는 읽기만 함
runs/<dataset_variant>/<run_id>/model.yaml 생성
runs/<dataset_variant>/<run_id>/retrieval.yaml 생성
retrieval.yaml은 indexes/<dataset_variant>/<index_id>/를 가리킴
model.yaml에는 현재 C++ 바이너리 호환용 prompt_system_path 포함
sha256/row count helper 추가
```

검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml --dry-run
```

추가 검증 옵션이 구현되면:

```bash
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml --prepare-only --dataset scifact_full --limit 1
```

커밋 메시지:

```text
Add pre-eval config generation
```

## Commit 4: Run C++ RAG from pre-eval harness

목표:

```text
Python에서 subprocess로 현재 build/rag_ingest, build/rag_query를 실행한다.
```

포함 파일:

```text
src/pre_eval/subprocess_runner.py
src/pre_eval/run_grid.py
src/pre_eval/manifest.py
```

기능:

```text
rag_ingest subprocess 실행
rag_query batch export subprocess 실행
stdout JSON status 확인
stderr 로그 보존/요약
predictions.jsonl row count 검증
--skip-ragas MVP 지원
```

검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid \
  --grid configs/grids/default.yaml \
  --dataset scifact_full \
  --chunk-size 256 \
  --retrieval-top-k 3 \
  --limit 1 \
  --skip-ragas
```

기대 확인:

```text
index 생성 또는 재사용
predictions.jsonl 생성
predictions rows = 1
manifest.status = ok
```

커밋 메시지:

```text
Run C++ RAG from pre-eval harness
```

## Commit 5: Add RAGAS evaluation and reporting

목표:

```text
predictions.jsonl을 RAGAS로 평가하고 summary report를 생성한다.
```

포함 파일:

```text
src/pre_eval/ragas_eval.py
src/pre_eval/metrics.py
src/pre_eval/report.py
src/pre_eval/run_grid.py
```

기능:

```text
RAGAS 4개 지표 평가
faithfulness
answer_relevancy
context_precision
context_recall
ragas_scores.csv 생성
ragas_mean_score.csv 생성
summary.csv 생성
best_by_dataset.csv 생성
실행 시간 메타데이터 집계
```

검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid \
  --grid configs/grids/default.yaml \
  --dataset scifact_full \
  --chunk-size 256 \
  --retrieval-top-k 3 \
  --limit 1
```

또는 기존 prediction만 평가:

```bash
uv run python -m pre_eval.run_grid \
  --grid configs/grids/default.yaml \
  --dataset scifact_full \
  --chunk-size 256 \
  --retrieval-top-k 3 \
  --limit 1 \
  --ragas-only
```

기대 확인:

```text
ragas_scores.csv 생성
ragas_mean_score.csv 생성
summary.csv 생성
RAGAS 4개 평균 지표 기록
retrieve/generate/total ms 평균 기록
weighted score 없음
hit_at/mrr 없음
```

커밋 메시지:

```text
Add RAGAS evaluation and reporting
```

## 최종 통합 검증

MVP 전체 검증:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml --dry-run
uv run python -m pre_eval.run_grid \
  --grid configs/grids/default.yaml \
  --dataset scifact_full \
  --chunk-size 256 \
  --retrieval-top-k 3 \
  --limit 1 \
  --skip-ragas
```

RAGAS 포함 검증은 OpenAI API key와 비용을 확인한 뒤 수행한다.
