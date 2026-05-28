# Pre-Eval UML

이 문서는 `README.md`와 `RUN_POLICY.md`에 정의된 Pre-Eval Grid Search 목표 구조와 실행 흐름을 UML 형태로 정리한다.

## Class Diagram

```mermaid
classDiagram
direction LR

class GridSpec {
  +datasets: list[str]
  +chunk_size: list[int]
  +retrieval_top_k: list[int]
  +chunk_overlap: int = 32
  +limit: int
  +validate()
}

class RunParams {
  +dataset_variant: str
  +chunk_size: int
  +retrieval_top_k: int
  +run_id(): str
  +index_id(): str
}

class RetrievalConfig {
  +data_dir: path
  +index_path: path
  +chunk_store_path: path
  +chunk_size: int
  +chunk_overlap: int = 32
  +top_k: int
  +prompt: str
}

class CppRagBinary {
  +rag_ingest
  +rag_query
}

class IndexArtifacts {
  +faiss.index
  +chunks.jsonl
  +manifest.json
  +chunk_count: int
}

class PredictionArtifacts {
  +predictions.jsonl
  +manifest.json
  +row_count: int
}

class RagasResult {
  +ragas_scores.csv
  +ragas_mean_score.csv
  +mean_faithfulness
  +mean_answer_relevancy
  +mean_context_precision
  +mean_context_recall
}

class Report {
  +summary.csv
  +best_by_dataset.csv
  +compare_metrics()
}

GridSpec "1" --> "*" RunParams : expands
RunParams --> RetrievalConfig : generates per run
RetrievalConfig --> CppRagBinary : invokes
CppRagBinary --> IndexArtifacts : ingest creates
CppRagBinary --> PredictionArtifacts : query creates
PredictionArtifacts --> RagasResult : evaluated by RAGAS
RagasResult --> Report : aggregated
IndexArtifacts --> PredictionArtifacts : reused per dataset/chunk_size
```

## 실행 플로우

```mermaid
flowchart TD
  A[Grid YAML 로드] --> B[파라미터 조합 검증]
  B --> C[전체 조합 수와 출력 경로 출력]
  C --> D[run별 model.yaml과 retrieval.yaml 생성]

  D --> E{dataset + chunk_size index가 있는가?}
  E -- 아니오 --> F[chunk_overlap=32로 rag_ingest 실행]
  F --> G[faiss.index, chunks.jsonl, index manifest 검증]
  E -- 예 --> H[index 재사용]
  G --> I[retrieval_top_k별 rag_query 실행]
  H --> I

  I --> J[predictions.jsonl row 수 검증]
  J --> K[RAGAS 평가 실행]
  K --> L[ragas_scores.csv와 ragas_mean_score.csv 생성]
  L --> M[summary.csv 집계]
  M --> N[데이터셋과 지표별 비교]
  N --> O[best_by_dataset.csv 생성]
```

## Key Assumptions

- 이 UML은 현재 구현 파일이 아니라 `README.md`와 `RUN_POLICY.md`에 적힌 목표 구조를 기준으로 한다.
- `chunk_overlap=32`는 ablation 없이 고정하며, run id와 index id에는 포함하지 않는다.
- `dataset_variant`, `chunk_size` 조합은 ingest/index 생성 단위다.
- `retrieval_top_k`는 query 시점 파라미터이며, generated `retrieval.yaml`에는 C++ config key인 `top_k`로 기록한다.
- 실패한 run도 이후 구현에서는 `status`, `error`, `elapsed_ms`를 기록하는 대상으로 본다.
