# Pre-Eval Run Policy

이 문서는 `experiment/pre-eval/` 구현 전 실행 계약을 고정한다. 목표는 grid 실행, 재시작, 실패 처리, 결과 해석에서 임의 판단을 줄이는 것이다.

## 고정 전제

```yaml
cpp_binary_policy: current_build_binary
datasets:
  - dataset: scifact
    variant: full
  - dataset: nq
    variant: subset
chunk_size: [128, 256, 512]
chunk_overlap: 32
retrieval_top_k: [3, 5, 10]
limit: 50
ragas_provider: openai
ragas_model: gpt-5-mini
ragas_embedding_model: text-embedding-3-large
ranking_score: none
```

현재 `build/rag_ingest`, `build/rag_query`의 실제 동작을 기준으로 한다. 최신 C++ 소스나 문서와 다르면 현재 build 바이너리 계약을 우선한다.

## 실행 규모

```text
datasets 2 * chunk_size 3 * chunk_overlap 1 * retrieval_top_k 3 = 18 runs
18 runs * limit 50 = 900 prediction rows
```

Index build 수:

```text
datasets 2 * chunk_size 3 * chunk_overlap 1 = 6 index builds
```

`chunk_overlap=32`는 ablation 없이 고정한다. 따라서 run id와 index id에는 overlap을 넣지 않고, 모든 manifest와 summary에만 `chunk_overlap=32`를 기록한다.

## 핵심 원칙

1. 루트 `configs/`는 수정하지 않는다.
2. 실험용 config는 각 run 디렉토리 안에 생성한다.
3. index는 `retrieval_top_k`와 무관하므로 별도 `indexes/`에 저장하고 재사용한다.
4. run은 `dataset_variant + chunk_size + retrieval_top_k` 단위로 관리한다.
5. 모든 provenance는 `manifest.json`에 기록한다.
6. weighted ranking score는 사용하지 않는다.

## 디렉토리 구조

```text
experiment/pre-eval/
  configs/
    grids/
      default.yaml

  indexes/
    <dataset_variant>/
      cs_<chunk_size>/
        faiss.index
        chunks.jsonl
        manifest.json

  runs/
    <dataset_variant>/
      cs_<chunk_size>__k_<retrieval_top_k>/
        model.yaml
        retrieval.yaml
        predictions.jsonl
        predictions.jsonl.manifest.json
        ragas_scores.csv
        ragas_mean_score.csv
        manifest.json
        error.json

  reports/
    summary.csv
    best_by_dataset.csv
```

실험용 config와 run 결과를 같은 디렉토리에 두어 run 단위 삭제, 재실행, 검토를 단순하게 만든다.

## ID 규칙

```text
index_id = cs_<chunk_size>
run_id   = cs_<chunk_size>__k_<retrieval_top_k>
```

예:

```text
indexes/scifact_full/cs_256/
runs/scifact_full/cs_256__k_3/
runs/scifact_full/cs_256__k_5/
runs/scifact_full/cs_256__k_10/
```

## Index 재사용

같은 dataset과 `chunk_size` 조합은 같은 index를 사용한다. `chunk_overlap=32`는 모든 index에서 동일하게 적용되는 고정값이다.

```text
scifact_full + chunk_size=256 + fixed chunk_overlap=32
-> indexes/scifact_full/cs_256/
```

`retrieval_top_k`가 달라도 index는 다시 만들지 않는다.

## Run 디렉토리 책임

각 run 디렉토리는 해당 run을 재현하는 데 필요한 config와 결과를 가진다.

```text
model.yaml
retrieval.yaml
predictions.jsonl
predictions.jsonl.manifest.json
ragas_scores.csv
ragas_mean_score.csv
manifest.json
error.json
```

현재 C++ 바이너리 호환을 위해 run별 `model.yaml`에는 dataset별 `prompt_system_path`를 포함한다. Run별 `retrieval.yaml`에도 `prompt.system_prompt_path`를 포함하되, 현재 build 바이너리에서 무시될 수 있음을 허용한다.

Run별 `retrieval.yaml`의 `index_path`와 `chunk_store_path`는 해당 `indexes/<dataset_variant>/<index_id>/` 아래 파일을 가리킨다. `chunk_overlap=32`는 config와 manifest에만 기록한다. Grid의 `retrieval_top_k`는 C++ retrieval config의 `top_k`로 기록한다.

## 실행 경계

Pre-eval은 Python orchestration layer와 C++ RAG binary layer를 분리한다. Python은 RAG 로직을 재구현하지 않고, 현재 build된 C++ 바이너리를 `subprocess`로 실행한다.

```text
Python pre_eval.run_grid
  -> run별 model.yaml/retrieval.yaml 생성
  -> subprocess로 build/rag_ingest 실행
  -> subprocess로 build/rag_query 실행
  -> predictions.jsonl 검증
  -> Python/RAGAS 평가
  -> CSV report 생성
```

역할 분리:

```text
C++ layer:
  - rag_ingest
  - rag_query
  - document chunking
  - embedding
  - FAISS retrieval
  - local LLM generation
  - predictions.jsonl 생성

Python layer:
  - grid orchestration
  - config 생성
  - subprocess 실행/timeout/failure 처리
  - row count 검증
  - RAGAS 평가
  - metric 집계/report 생성
```

Subprocess 성공 판정은 exit code만 보지 않는다. 실행 단계별로 다음 조건을 함께 확인한다.

```text
rag_ingest:
  returncode == 0
  faiss.index 존재
  chunks.jsonl 존재
  chunk_count > 0

rag_query batch export:
  returncode == 0
  stdout JSON status == ok
  predictions.jsonl 존재
  predictions.jsonl row count == expected_rows
  predictions manifest.status == ok
  predictions manifest.rows_written == expected_rows
```

`stderr`는 운영 로그로 취급하고, 실패 시 요약해 `error.json`과 run manifest에 기록한다.

## Preflight

실행 전 다음 조건을 검사한다.

```text
1. build/rag_ingest 실행 가능
2. build/rag_query 실행 가능
3. model GGUF 존재
4. ONNX embedding model 존재
5. tokenizer.json 존재
6. dataset별 corpus/queries/qrels 존재
7. run별 model.yaml/retrieval.yaml 생성 가능
8. rag_query --limit 1 smoke 성공
9. smoke predictions row count == 1
```

NQ 파일이 없으면 자동 다운로드하지 않고 다음 안내만 출력한다.

```bash
scripts/setup_nq_data.sh
```

SciFact 파일이 없으면 다음 안내만 출력한다.

```bash
scripts/setup_scifact_data.sh
```

## 완료 판정

Index 완료:

```text
faiss.index 존재
chunks.jsonl 존재
manifest.json 존재
manifest.status == ok
```

Prediction 완료:

```text
predictions.jsonl 존재
predictions.jsonl.manifest.json 존재
predictions.jsonl row count == expected_rows
predictions manifest.status == ok
predictions manifest.rows_written == expected_rows
```

RAGAS 완료:

```text
ragas_scores.csv 존재
ragas_mean_score.csv 존재
ragas_scores.csv data row count == expected_rows
error_rate <= 0.10
```

Run 완료:

```text
manifest.json 존재
manifest.status == ok 또는 partial_ok
```

`expected_rows`는 `min(limit, unique positive query-id count)`로 계산한다. 현재 기본 `limit=50`에서는 dataset별 positive query가 50개 이상이면 50이다.

## 실패 처리

Ingest 실패:

```text
status=failed
stage=ingest
error.json 기록
summary.csv에 실패 row 기록
```

Prediction 실패:

```text
status=failed
stage=predict
stdout/stderr 요약과 error message 기록
summary.csv에 실패 row 기록
```

RAGAS sample 실패:

```text
sample row에 error 기록
해당 metric은 빈 값으로 둠
run은 계속 진행
```

RAGAS 실행 안정화 정책:

```yaml
ragas_batch_size: 5
ragas_max_workers: 2
ragas_timeout_seconds: 600
ragas_max_retries: 6
ragas_max_wait_seconds: 120
ragas_resume_policy: reuse_complete_sample_rows_when_ragas_settings_match
```

RAGAS는 run 전체 50 samples를 한 번에 평가하지 않고 `ragas_batch_size` 단위로 나누어 평가한다. 각 batch가 끝날 때마다 `ragas_scores.csv`와 `ragas_mean_score.csv`를 갱신한다.

재시작 시 `ragas_scores.csv`가 현재 `predictions.jsonl`보다 최신이고, run manifest의 RAGAS provider/model/embedding/reasoning effort가 현재 설정과 같으며, sample row의 RAGAS 4개 지표가 모두 존재하면 해당 sample은 재사용한다. 하나라도 빈 지표가 있거나 RAGAS 설정이 다르면 그 sample은 재평가한다.

RAGAS run 실패:

```text
error_rate > 0.10 이면 status=failed
error_rate <= 0.10 이면 status=partial_ok
mean metric은 성공 sample 기준으로 계산
```

실패한 run도 `elapsed_ms`, `stage`, `error`를 남긴다.

## 재실행 정책

기본 동작:

```text
완료된 index 재사용
완료된 prediction 재사용
완료된 RAGAS 결과 재사용
미완료 또는 실패 run만 실행
```

옵션 정책:

```text
--force
  선택된 run과 관련 index를 다시 생성한다.

--force-predict
  index는 재사용하고 prediction/RAGAS만 다시 생성한다.

--ragas-only
  기존 predictions.jsonl을 사용해 RAGAS만 다시 수행한다.

--skip-ragas
  ingest와 prediction까지만 수행한다.

--dry-run
  파일 생성 없이 조합 수, 예상 경로, 예상 row 수만 출력한다.
```

## Report 정책

`summary.csv`는 weighted score를 포함하지 않는다.

필수 컬럼:

```text
dataset
dataset_variant
run_id
chunk_size
chunk_overlap
retrieval_top_k
limit
expected_rows
prediction_rows
ragas_rows
status
stage
error_rate
mean_faithfulness
mean_answer_relevancy
mean_context_precision
mean_context_recall
retrieve_ms_mean
generate_ms_mean
total_ms_mean
output_tokens_mean
prompt_tokens_mean
prompt_truncated_count
rag_query_sha256
rag_ingest_sha256
model_config_sha256
retrieval_config_sha256
```

기본 정렬:

```text
dataset asc
dataset_variant asc
chunk_size asc
retrieval_top_k asc
```

`best_by_dataset.csv`는 단일 최고 조합을 선언하지 않는다. 대신 dataset별로 다음 관점의 후보를 별도 row로 기록한다.

```text
best_context_recall
best_context_precision
best_faithfulness
best_answer_relevancy
lowest_total_latency
```

결과 해석은 다음 지표를 분리해서 수행한다.

```text
RAGAS retrieval quality: mean_context_recall
RAGAS context selectivity: mean_context_precision
RAGAS answer grounding: mean_faithfulness
RAGAS answer fit: mean_answer_relevancy
execution time: retrieve_ms_mean, generate_ms_mean, total_ms_mean
output metadata: output_tokens_mean
```

## Provenance

각 index manifest는 다음 정보를 기록한다.

```text
dataset files path/count/sha256
NQ subset policy
C++ binary path/mtime/sha256
chunk_size
chunk_overlap
chunk_count
start_time/end_time/elapsed_ms
```

각 run manifest는 다음 정보를 기록한다.

```text
dataset files path/count/sha256
index path/id/sha256 또는 mtime
C++ binary path/mtime/sha256
run config path/sha256
model path/sha256 when feasible
ragas version
openai sdk version
ragas provider/model/embedding/reasoning effort
command argv
start_time/end_time/elapsed_ms
```

대용량 모델 파일 hash 계산이 실행 시간을 과도하게 늘리면 model path와 file size, mtime만 기록하고 `model_sha256=null`로 둔다.

## 이 구조를 선택하는 이유

```text
generated config와 run 결과가 같은 디렉토리에 있어 추적이 쉽다.
실험용 config와 run 결과 사이의 동기화 문제가 없다.
run 단위 삭제/재실행이 단순하다.
index 재사용 구조는 유지된다.
1차 구현에 충분히 단순하다.
```
