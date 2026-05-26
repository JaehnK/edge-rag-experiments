# Pre-Eval Grid Search

이 디렉토리는 직접 구현한 C++ RAG의 검색/청킹 하이퍼파라미터를 BEIR와 RAGAS로 사전 평가하기 위한 독립 실험 공간이다.

작업 범위는 `experiment/pre-eval/` 내부로 제한한다. 루트의 C++ 소스, 기존 `configs/`, 기존 `docs/naive_record/`는 읽기만 하고 수정하지 않는다.

## 목표

BEIR `nq`, `scifact`에 대해 다음 파라미터 조합을 grid search하고, RAGAS 점수와 실행 메타데이터를 비교한다.

- `chunk_size`
- `chunk_overlap`
- `top_k`

최종 산출물은 데이터셋별 최적 조합과 전체 실험 결과 테이블이다.

## 전제

- 실행 환경은 `uv` 기반 Python 프로젝트로 구성한다.
- RAG 응답 생성은 루트 프로젝트의 C++ 바이너리 `rag_ingest`, `rag_query`를 호출한다.
- BEIR 데이터는 루트 프로젝트의 기존 `data/beir/*` 경로를 사용한다.
- RAGAS 평가는 `rag_query` batch export 결과인 `predictions.jsonl`을 입력으로 사용한다.
- `chunk_size`, `chunk_overlap`은 ingest 시점 파라미터이므로 조합마다 index와 chunk store를 새로 만든다.
- `top_k`는 query 시점 파라미터이므로 같은 chunk/index 조합 안에서 여러 값으로 평가할 수 있다.

## 실험 단계

1. 파라미터 grid 정의
   - 검증: 실행 전 모든 조합 수와 예상 output path를 출력한다.

2. 임시 retrieval config 생성
   - 검증: 각 config에 `data_dir`, `index_path`, `chunk_store_path`, `chunk_size`, `chunk_overlap`, `top_k`, `prompt`가 포함된다.

3. ingest 실행
   - 검증: `faiss.index`, `chunks.jsonl` 생성 여부와 chunk 개수를 기록한다.

4. BEIR batch prediction 생성
   - 검증: `predictions.jsonl` row 수가 요청한 limit 또는 qrels 대상 수와 일치한다.

5. RAGAS 평가
   - 검증: 샘플별 `ragas_scores.csv`와 평균 `ragas_mean_score.csv`를 생성한다.

6. 결과 집계
   - 검증: 모든 조합을 하나의 `summary.csv`에 합치고 ranking 기준으로 정렬한다.

## 디렉토리 구조

```text
experiment/pre-eval/
  README.md
  pyproject.toml
  uv.lock
  src/
    pre_eval/
      __init__.py
      grid.py
      run_grid.py
      ragas_eval.py
      report.py
  configs/
    grids/
      default.yaml
    generated/
      <dataset>/
        <run_id>.retrieval.yaml
  runs/
    <dataset>/
      <run_id>/
        faiss.index
        chunks.jsonl
        predictions.jsonl
        predictions.jsonl.manifest.json
        ragas_scores.csv
        ragas_mean_score.csv
  reports/
    summary.csv
    best_by_dataset.csv
```

위 구조는 구현 목표다. 현재 단계에서 없는 파일은 이후 구현하면서 추가한다.

## 기본 Grid 후보

초기 후보는 작게 시작한다. 전체 실행 비용을 확인한 뒤 넓힌다.

```yaml
datasets:
  - scifact
  - nq

chunk_size:
  - 128
  - 256
  - 512

chunk_overlap:
  - 0
  - 32
  - 64

top_k:
  - 3
  - 5
  - 10

limit: 50
```

제약:

- `chunk_overlap < chunk_size`
- 같은 `chunk_size`, `chunk_overlap`, `dataset`이면 index를 재사용할 수 있다.
- 같은 index에서 `top_k`만 바꿔 여러 prediction/eval을 수행한다.

## Run ID

run id는 파라미터가 바로 보이도록 만든다.

```text
cs_<chunk_size>__ov_<chunk_overlap>__k_<top_k>
```

예:

```text
cs_256__ov_32__k_3
```

## 평가 지표

RAGAS 평균 지표:

- `mean_faithfulness`
- `mean_answer_relevancy`
- `mean_context_precision`
- `mean_context_recall`

추가 집계 지표:

- `retrieve_ms_mean`
- `generate_ms_mean`
- `total_ms_mean`
- `output_tokens_mean`
- `hit_at_1`
- `hit_at_k`
- `mrr`

기본 ranking score는 다음처럼 둔다.

```text
score = mean_context_recall * 0.4
      + mean_context_precision * 0.2
      + mean_faithfulness * 0.2
      + mean_answer_relevancy * 0.2
```

이 기준은 초기값이다. 검색 최적화가 목적이면 `context_recall` 가중치를 더 높인다.

## 실행 방식

예상 명령 형태:

```bash
cd experiment/pre-eval
uv sync
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml
uv run python -m pre_eval.report --runs runs --out reports/summary.csv
```

루트 C++ 바이너리는 기본적으로 다음 경로를 사용한다.

```text
../../build/rag_ingest
../../build/rag_query
```

바이너리가 없으면 실험 스크립트는 즉시 실패하고 빌드 안내를 출력한다.

## 결과 해석

우선순위는 다음 순서로 본다.

1. `context_recall`: 정답 문서 또는 관련 context를 검색했는지
2. `faithfulness`: 검색 context에 근거한 응답인지
3. `answer_relevancy`: 질문에 맞는 응답인지
4. latency: 동일 점수대에서 더 빠른 조합인지

NQ는 짧은 답변에서 `answer_relevancy`가 낮게 나올 수 있으므로 샘플 검토를 병행한다. SciFact는 프롬프트 지시문이 응답으로 새는지 별도 패턴 검사를 둔다.

## 비목표

- C++ RAG 구현 변경
- 루트 `configs/` 직접 수정
- 전체 데이터셋 대규모 평가를 첫 단계에서 수행
- grid search 외 Bayesian optimization, random search 추가

## 구현 원칙

- 실험 파일은 모두 `experiment/pre-eval/` 아래에 생성한다.
- 파라미터 조합과 산출물 경로는 재현 가능해야 한다.
- 실패한 run도 `status`, `error`, `elapsed_ms`를 기록한다.
- 이미 완료된 run은 기본적으로 재사용하고, 명시적 `--force`일 때만 덮어쓴다.
- CSV/JSONL은 사람이 확인하기 쉬운 형태로 남긴다.
