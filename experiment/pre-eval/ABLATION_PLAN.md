# Pre-Eval Ablation Plan

이 문서는 pre-eval 단계의 ablation test 설계를 고정한다. 목적은 `chunk_size`와 `retrieval_top_k`가 RAG 품질과 실행 시간에 미치는 영향을 분리해서 관찰하는 것이다.

## 핵심 결정

```yaml
datasets:
  - scifact_full
  - nq_subset

grid_search_parameters:
  chunk_size: [128, 256, 512]
  retrieval_top_k: [3, 5, 10]

fixed_parameters:
  chunk_overlap: 32
  limit: 50
  ragas_provider: openai
  ragas_model: gpt-5-mini
  ragas_embedding_model: text-embedding-3-large
  ranking_score: none
```

`chunk_overlap=32`는 ablation 대상이 아니다. `chunk_overlap`은 모든 run에서 고정하고, run id와 index id에도 포함하지 않는다.

## 실험 질문

1. `chunk_size`를 작게 또는 크게 바꿀 때 RAGAS 품질 지표가 어떻게 변하는가?
2. `retrieval_top_k`를 늘릴 때 context recall은 개선되고 context precision 또는 latency는 악화되는가?
3. `chunk_size`와 `retrieval_top_k` 사이에 상호작용이 있는가?
4. SciFact claim 기반 query와 NQ 자연어 question 기반 query에서 같은 경향이 나타나는가?

## Grid Search 값

### chunk_size

```text
128
256
512
```

선정 이유:

```text
128: 짧은 chunk. 세밀한 검색 단위를 제공하지만 context 단절과 chunk 수 증가 가능성이 있다.
256: 현재 C++ 기본 설정이자 baseline. 중간 길이의 기준점으로 사용한다.
512: 긴 chunk. 더 많은 문맥을 한 번에 보존하지만 검색 정밀도와 prompt 길이 비용에 영향을 줄 수 있다.
```

### retrieval_top_k

```text
3
5
10
```

선정 이유:

```text
3: 현재 C++ 기본 설정이자 baseline. Raspberry Pi 환경에서 낮은 context 비용을 가진다.
5: 중간 검색 폭. recall 개선 여부를 확인하기 위한 완충 지점이다.
10: 넓은 검색 폭. recall 상한과 latency/context precision 악화 여부를 확인한다.
```

## Baseline

```yaml
chunk_size: 256
retrieval_top_k: 3
chunk_overlap: 32
```

각 조합의 결과는 baseline 대비 변화량도 함께 해석한다. 단, weighted ranking score는 만들지 않는다.

## 실행 규모

```text
datasets 2 * chunk_size 3 * retrieval_top_k 3 = 18 runs
18 runs * limit 50 = 900 prediction rows
```

Index build 단위는 `dataset_variant + chunk_size`이다.

```text
datasets 2 * chunk_size 3 = 6 index builds
```

`retrieval_top_k`는 query 단계의 값이므로 같은 dataset과 `chunk_size` 조합에서는 index를 재사용한다.

## 입력 데이터와 Query 정책

RAGAS로 질문을 생성하지 않는다. BEIR에서 제공하는 query를 그대로 RAG 입력으로 사용한다.

```text
BEIR queries.jsonl
  -> C++ rag_query 입력
  -> predictions.jsonl의 user_input
  -> RAGAS evaluation input
```

Dataset별 query 의미:

```text
SciFact: query는 과학 claim이다.
NQ: query는 자연어 question이다.
```

따라서 문서와 논문에서는 가능한 한 `question`보다 `BEIR query` 또는 `query/claim`이라고 쓴다.

Evaluation sample은 qrels의 positive query 순서를 기준으로 선택한다. `limit=50`이므로 각 dataset/run에서 최대 50개의 BEIR query를 평가한다.

## Reference 정책

RAGAS의 reference는 BEIR qrels positive 문서에서 만든다.

```text
qrels positive corpus-id
  -> corpus.jsonl에서 title/text 조회
  -> positive docs title + text concat
  -> predictions.jsonl reference
```

이 reference는 RAGAS 평가 입력으로만 사용한다. C++ RAG generation에는 reference를 넣지 않는다.

## Prompt 정책

### C++ RAG Prompt

C++ RAG prompt는 dataset별 prompt config를 사용한다.

```text
SciFact:
  configs/prompt_system_scifact.txt
  context_section: Evidence
  query_section: Claim
  output_section: Output

NQ:
  configs/prompt_system_nq.txt
  context_section: Passages
  query_section: Question
  output_section: Answer
```

현재 build 바이너리 호환을 위해 generated `model.yaml`에는 dataset별 `prompt_system_path`를 포함한다. generated `retrieval.yaml`에도 `prompt.system_prompt_path`를 기록한다.

### RAGAS Prompt

RAGAS는 질문 생성기가 아니라 평가기로만 사용한다.

```text
user_input = BEIR query
response = C++ RAG answer
retrieved_contexts = C++ retrieved contexts
reference = qrels positive docs 기반 reference
```

## 저장 산출물

각 run은 sample별 값과 평균 값을 모두 저장한다.

```text
runs/<dataset_variant>/<run_id>/
  predictions.jsonl
  predictions.jsonl.manifest.json
  ragas_scores.csv
  ragas_mean_score.csv
  manifest.json
  error.json
```

`ragas_scores.csv`는 sample별 개별 평가 값을 저장한다.

```text
sample_id
dataset
split
chunk_size
chunk_overlap
retrieval_top_k
faithfulness
answer_relevancy
context_precision
context_recall
retrieve_ms
generate_ms
total_ms
output_tokens
```

`ragas_mean_score.csv`는 run별 평균 값을 저장한다.

```text
mean_faithfulness
mean_answer_relevancy
mean_context_precision
mean_context_recall
retrieve_ms_mean
generate_ms_mean
total_ms_mean
output_tokens_mean
```

전체 요약은 `reports/summary.csv`와 `reports/best_by_dataset.csv`에 저장한다.

## 평가 지표

RAGAS 지표는 다음 4개만 사용한다.

```text
faithfulness
answer_relevancy
context_precision
context_recall
```

추가로 실행 시간과 출력 길이를 기록한다.

```text
retrieve_ms
generate_ms
total_ms
output_tokens
```

`hit_at_k`, `mrr`, weighted ranking score는 사용하지 않는다.

## 분석 방법

분석은 dataset별로 먼저 수행한다.

```text
1. 각 dataset의 9개 조합 결과를 비교한다.
2. chunk_size main effect를 본다.
3. retrieval_top_k main effect를 본다.
4. chunk_size x retrieval_top_k interaction을 본다.
5. baseline 대비 변화량을 확인한다.
```

단일 최고 조합을 강제로 선언하지 않는다. 필요하면 다음 관점별 후보를 따로 기록한다.

```text
best_context_recall
best_context_precision
best_faithfulness
best_answer_relevancy
lowest_total_latency
```

## 결론 범위

이 ablation test로 말할 수 있는 것:

```text
현재 C++ RAG 바이너리, 고정 overlap, 고정 prompt, 고정 generation setting, 지정 BEIR query subset에서
chunk_size와 retrieval_top_k가 RAGAS 지표 및 실행 시간에 미치는 영향
```

말하지 않는 것:

```text
chunk_overlap 최적성
전체 NQ에 대한 일반 결론
다른 LLM, embedding model, prompt에서의 일반 최적값
모든 RAG 시스템에 대한 보편적 최적 파라미터
```

## 실행 명령

계획 확인:

```bash
cd experiment/pre-eval
uv run python -m pre_eval.run_grid --grid configs/grids/default.yaml --dry-run
```

RAGAS 제외 smoke:

```bash
uv run python -m pre_eval.run_grid \
  --grid configs/grids/default.yaml \
  --dataset scifact_full \
  --chunk-size 256 \
  --retrieval-top-k 3 \
  --limit 1 \
  --skip-ragas
```

전체 grid 실행은 RAGAS 구현과 OpenAI API 비용 확인 후 수행한다.
