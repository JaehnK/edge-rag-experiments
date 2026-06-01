# Pre-Eval Fixed Parameters

이 문서는 `chunk_size`, retrieval `top_k`만 사전 실험 grid로 탐색하고, 나머지 조건은 문헌, 일반 구현 관행, 현재 C++ 바이너리 동작, Raspberry Pi 제약을 기준으로 고정하기 위한 결정 기록이다.

검색/정리 일자: 2026-05-27 KST

## Scope

Grid search 대상:

```yaml
chunk_size: [128, 256, 512]
retrieval_top_k: [3, 5, 10]
```

고정 대상:

```yaml
chunk_overlap: 32
limit: 50
datasets:
  - scifact_full
  - nq_subset
ragas_judge_model: gpt-5-mini
ragas_embedding_model: text-embedding-3-large
```

주의: 이 문서의 값은 보편적인 최적값이 아니라, 본 실험에서 탐색 축을 줄이기 위한 방어 가능한 고정값이다. 성능 최적값으로 주장하는 대상은 `chunk_size`, retrieval `top_k`뿐이다.

## 결정 요약

| 구분 | 파라미터 | 고정값 | 근거 |
|---|---:|---:|---|
| Dataset | SciFact | full test split | 데이터 규모가 작아 전체 평가 가능 |
| Dataset | NQ | deterministic subset | 비용/시간 제약 때문에 subset 사용 |
| Evaluation | `limit` | 50 | grid별 비용을 제한하면서 dataset별 비교 가능 |
| Chunking | `chunk_overlap` | 32 words | 경계 손실을 줄이되 chunk 중복과 index 크기 증가를 제한 |
| Embedding | model | `all-MiniLM-L6-v2` ONNX | 현재 C++ 바이너리와 기존 index가 사용하는 고정 embedding |
| Embedding | max input length | 256 wordpieces | 현재 `EmbeddingModel` 기본값 |
| Vector index | index type | FAISS `IndexFlatIP` | 현재 C++ 구현의 exact inner-product search |
| Generator | local LLM | `gemma-3-270m-it-Q4_K_S.gguf` | 현재 edge target의 고정 대상 모델 |
| Generator | `n_gpu_layers` | 0 | Raspberry Pi target CPU-only 기본값 |
| Generator | `n_threads` | 4 | Raspberry Pi 4 계열 quad-core 기준 |
| Generator | `n_ctx` | 2048 | memory/latency를 제한하는 edge-friendly context |
| Generator | `n_batch` | 512 | prefill 성능과 memory 사용량 사이의 보수적 기본값 |
| Generator | `max_new_tokens` | 128 | NQ short-answer와 SciFact two-line 출력에 충분한 상한 |
| Generator | `temperature` | 0.1 | factual QA 평가에서 낮은 변동성 유지 |
| Generator | generation `top_k` | 40 | llama sampling 기본 관행에 가까운 보수적 sampling cap |
| Generator | `top_p` | 0.95 | 지나친 tail sampling 억제 |
| Generator | `seed` | 42 | run 간 재현성 |
| Generator | `repetition_penalty` | 1.1 | 작은 instruction model의 반복/프롬프트 재생산 억제 |
| Generator | `repetition_penalty_last_n` | 64 | 짧은 응답에서 과도한 반복만 완화 |
| Prompt | prompt template | dataset별 고정 | SciFact와 NQ의 answer format 차이를 반영 |
| RAGAS | question generation | 사용하지 않음 | BEIR 원본 query를 사용하고 RAGAS는 평가만 수행 |
| RAGAS | judge model | OpenAI `gpt-5-mini` | 비용을 낮추되 같은 judge setting으로 전체 grid를 재평가 |
| RAGAS | embedding model | OpenAI `text-embedding-3-large` | 평가자 측 embedding 품질을 높이고, C++ 검색용 local embedding과 분리 |
| Reporting | weighted score | 사용하지 않음 | RAGAS 4개 지표와 실행 시간 메타데이터를 분리해서 해석 |

## Dataset 고정

### SciFact

SciFact는 현재 로컬 파일 기준으로 다음 규모다.

```text
queries.jsonl: 1109 rows
qrels/test.tsv: 340 rows
corpus.jsonl: 5183 rows
```

평가는 `qrels/test.tsv`의 positive query 순서를 따른다. 데이터셋 규모가 작으므로 별도 subset을 만들지 않고 `scifact_full`로 기록한다.

### NQ

NQ는 `scripts/setup_nq_data.sh` 기본 정책을 사용해 `nq_subset`으로 고정한다.

```text
1. BEIR nq.zip의 qrels/test.tsv를 원본 순서대로 읽는다.
2. relevance score > 0인 qrels만 사용한다.
3. 처음 등장하는 query-id 기준으로 최대 500개 query를 선택한다.
4. 선택 query의 positive qrels row를 모두 보존한다.
5. 선택 query의 positive corpus-id 문서를 모두 corpus에 포함한다.
6. 원본 corpus 순서에서 non-gold document 20000개를 distractor로 추가한다.
7. queries.jsonl은 선택된 query만 남긴다.
8. qrels/test.tsv는 선택된 query의 positive qrels만 남긴다.
```

스크립트 상수:

```bash
SUBSET_QUERY_LIMIT=500
SUBSET_DISTRACTOR_DOCS=20000
```

논문/보고서에서는 NQ 결과를 `BEIR NQ`가 아니라 `BEIR NQ deterministic subset`으로 표기한다. 질문 자체는 BEIR 원본 query이지만, qrels 순서 기반 subset이므로 full NQ benchmark 분포를 대표한다고 주장하지 않는다.

## Chunking 고정

`chunk_size`는 retrieval 성능과 context 구성에 직접적인 영향을 주므로 grid로 탐색한다. `chunk_overlap`은 탐색 축에서 제외하고 32 words로 고정한다.

```yaml
chunk_overlap: 32
```

근거:

- chunk overlap은 문서 경계에서 의미 단절을 줄이는 일반적인 RAG 구현 장치다. LangChain과 LlamaIndex 모두 chunk size와 overlap을 text splitting의 주요 설정값으로 다룬다.
- overlap을 크게 잡으면 유사한 chunk가 늘어나 index 크기, ingest 시간, retrieval 중복이 증가한다. Raspberry Pi target에서는 중복 chunk 증가가 latency와 storage를 직접 압박한다.
- 현재 C++ chunker는 whitespace word 단위로 자르고, `step = chunk_size - chunk_overlap`으로 이동한다. 따라서 overlap 32는 `chunk_size=128`에서 25%, `256`에서 12.5%, `512`에서 6.25%의 overlap이다.
- embedding tokenizer는 현재 구현상 max length 256 wordpieces로 잘린다. 따라서 지나치게 큰 overlap을 두는 것보다 `chunk_size` 자체의 효과를 보는 편이 낫다.

주의:

`chunk_size=512`는 generation context에는 긴 chunk를 제공하지만 embedding 단계에서는 256 wordpiece 이후가 잘릴 수 있다. 이 리스크 자체가 `chunk_size` grid를 수행하는 이유이며, overlap을 동시에 탐색하면 원인 분리가 어려워진다.

## Retrieval 고정/탐색 경계

탐색 대상 retrieval `top_k`:

```yaml
retrieval_top_k: [3, 5, 10]
```

고정:

```yaml
vector_index: faiss.IndexFlatIP
embedding_normalization: l2_normalize
similarity: cosine-equivalent inner product
```

현재 C++ 구현은 embedding을 L2 normalize한 뒤 FAISS `IndexFlatIP`로 검색한다. normalized vector의 inner product는 cosine similarity와 같은 순서를 만든다. index type은 현재 바이너리의 동작 범위에 속하므로 이번 pre-eval에서는 바꾸지 않는다.

## Generator 고정

현재 C++ 바이너리를 기준으로 다음 값을 고정한다.

```yaml
llama_model_path: models/gemma/gemma-3-270m-it-Q4_K_S.gguf
n_gpu_layers: 0
n_ctx: 2048
n_batch: 512
n_threads: 4
use_model_chat_template: false
max_new_tokens: 128
temperature: 0.1
generation_top_k: 40
top_p: 0.95
seed: 42
repetition_penalty: 1.1
repetition_penalty_last_n: 64
```

선정 이유:

- `n_gpu_layers=0`: Raspberry Pi target의 CPU-only 기본값이다.
- `n_threads=4`: Raspberry Pi 4 Model B는 quad-core CPU 구성이므로 4 thread가 자연스러운 상한이다.
- `n_ctx=2048`: RAG prompt, retrieved context, answer budget을 포함하면서 memory 사용량을 제한한다.
- `n_batch=512`: prefill 처리량을 확보하되 edge memory를 과도하게 쓰지 않는 보수적 값이다.
- `max_new_tokens=128`: NQ는 짧은 answer phrase, SciFact는 label과 one-sentence reason이 목표이므로 충분한 상한이다.
- `temperature=0.1`: factual QA와 evidence-grounded classification에서 변동성을 줄인다.
- `generation_top_k=40`, `top_p=0.95`: 낮은 temperature와 함께 sampling tail을 제한한다. 이번 실험에서는 generator sampling을 최적화하지 않고 모든 run에 동일하게 적용한다.
- `repetition_penalty=1.1`, `last_n=64`: 작은 quantized instruction model에서 반복 출력과 prompt 재생산을 억제하기 위한 guardrail이다.
- `use_model_chat_template=false`: 현재 config 주석과 smoke run 결과상 내장 chat template 사용은 빈 응답/EOG 위험이 있어 고정 비활성화한다.

현재 빌드된 `rag_query`는 최신 소스 계약과 달리 `model_config.prompt_system_path`를 기대할 수 있다. 따라서 pre-eval harness는 루트 config를 수정하지 않고, generated model config에 dataset별 prompt path를 주입한다.

## Prompt 고정

Prompt는 dataset별 task format에 맞춰 고정한다.

SciFact:

```yaml
system_prompt_path: configs/prompt_system_scifact.txt
context_section: Evidence
context_item_label: Evidence
query_section: Claim
output_section: Output
```

NQ:

```yaml
system_prompt_path: configs/prompt_system_nq.txt
context_section: Passages
context_item_label: Passage
query_section: Question
output_section: Answer
```

이 prompt는 dataset 성격을 맞추기 위한 조건이지 grid 탐색 대상이 아니다. Prompt를 grid에 넣으면 retrieval/chunking 효과와 prompt 효과가 섞이므로 이번 pre-eval 목적에서 제외한다.

## Batch Export 고정

```yaml
limit: 50
split: test
reference_policy: qrels_positive_docs_title_plus_text_concat
```

`limit=50`은 각 run에서 qrels 순서 기준 최대 50개 question을 처리한다. 현재 grid 정의에서는 다음 실행 규모가 된다.

```text
datasets 2 * chunk_size 3 * chunk_overlap 1 * retrieval_top_k 3 = 18 runs
18 runs * 50 questions = 900 C++ RAG generations
```

reference는 C++ `rag_query` batch export가 생성하는 qrels positive 문서의 `title + "\n" + text` 결합 결과를 사용한다. RAGAS는 이 `predictions.jsonl`을 입력으로 평가한다.

## RAGAS 고정

```yaml
ragas:
  question_generation: false
  provider: openai
  judge_model: gpt-5-mini
  embedding_model: text-embedding-3-large
  reasoning_effort: low
  metrics:
    - faithfulness
    - answer_relevancy
    - context_precision
    - context_recall
```

RAGAS synthetic question generation은 사용하지 않는다. 질문은 BEIR `queries.jsonl`에서 오고, RAGAS는 `predictions.jsonl`의 다음 필드를 평가한다.

```text
user_input
response
retrieved_contexts
reference
```

`reasoning_effort=low`는 grid search 비용과 latency를 제한하기 위한 기본값이다. 최종 후보 조합만 별도로 더 높은 reasoning effort로 재평가할 수 있지만, primary result에는 같은 judge setting을 사용한다.

구현 주의:

RAGAS 또는 OpenAI wrapper가 `reasoning_effort`를 직접 노출하지 않으면 조용히 무시하지 말고 manifest에 `reasoning_effort_requested`, `reasoning_effort_applied`를 나누어 기록한다.

## Reporting 고정

단일 weighted ranking score는 사용하지 않는다. 이번 pre-eval에서는 RAGAS 4개 지표와 실행 시간 메타데이터를 분리해 보고한다.

기본 report 정렬:

```text
1. dataset asc
2. chunk_size asc
3. retrieval_top_k asc
```

해석 우선순위:

```text
1. mean_context_recall
2. mean_context_precision
3. mean_faithfulness
4. mean_answer_relevancy
5. retrieve_ms_mean, generate_ms_mean, total_ms_mean
```

`best_by_dataset.csv`는 자동으로 하나의 최고 조합을 선언하지 않는다. 대신 dataset별로 각 RAGAS 지표의 최고 조합과 실행 시간 최소 조합을 별도 row로 기록한다.

## Manifest에 반드시 남길 값

각 run manifest/report에는 다음 provenance를 기록한다.

```yaml
dataset: scifact | nq
dataset_variant: full | subset
dataset_policy: string
queries_count: int
qrels_count: int
corpus_count: int
queries_sha256: string
qrels_sha256: string
corpus_sha256: string

rag_query_path: ../../build/rag_query
rag_query_sha256: string
rag_query_mtime: string
rag_ingest_path: ../../build/rag_ingest
rag_ingest_sha256: string
rag_ingest_mtime: string

model_config_path: string
retrieval_config_path: string
model_config_sha256: string
retrieval_config_sha256: string

ragas_version: string
openai_sdk_version: string
ragas_provider: openai
ragas_model: gpt-5-mini
ragas_embedding_model: text-embedding-3-large
ragas_reasoning_effort_requested: low
ragas_reasoning_effort_applied: string | null
```

## 논문용 문장

한국어:

> 검색 성능과 문맥 구성에 직접적인 영향을 주는 `chunk_size`와 retrieval `top_k`는 사전 grid search로 결정하였다. 그 외 조건은 실험 비용, Raspberry Pi 기반 edge 실행 제약, 현재 C++ RAG 바이너리의 구현 계약, 그리고 일반적인 RAG 평가 관행을 고려하여 고정하였다. SciFact는 전체 test split을 사용하고, NQ는 qrels 순서 기반 deterministic subset을 사용하였다. RAGAS는 질문 생성에 사용하지 않고, BEIR 원본 query에 대한 C++ RAG prediction을 평가하는 용도로만 사용하였다.

English:

> We tune only `chunk_size` and retrieval `top_k`, as these parameters directly affect retrieval quality and context construction. Other conditions are fixed based on execution cost, Raspberry Pi edge constraints, the current C++ RAG binary contract, and common RAG evaluation practice. We evaluate the full SciFact test split and a deterministic BEIR NQ subset. RAGAS is used only as an evaluator over C++ RAG predictions generated from original BEIR queries, not for synthetic question generation.

## References

- BEIR benchmark paper: https://arxiv.org/abs/2104.08663
- RAGAS paper: https://arxiv.org/abs/2309.15217
- RAGAS metrics documentation: https://docs.ragas.io/
- OpenAI model documentation: https://platform.openai.com/docs/models
- OpenAI API reference: https://platform.openai.com/docs/api-reference
- Raspberry Pi 4 Model B product page/specifications: https://www.raspberrypi.com/products/raspberry-pi-4-model-b/specifications/
- llama.cpp project documentation: https://github.com/ggml-org/llama.cpp
- FAISS documentation: https://faiss.ai/
- LangChain text splitter documentation: https://python.langchain.com/docs/concepts/text_splitters/
- LlamaIndex node parser/text splitter documentation: https://docs.llamaindex.ai/
- Sentence Transformers `all-MiniLM-L6-v2` model card: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
