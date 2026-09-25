#!/usr/bin/env bash
# Phase 2 후속 — Re-ranking 을 fp32 원본 리랭커로 다시 잰다. 파이에서 실행한다.
#
#   nohup bash scripts/run_rerank_fp32_pi.sh > /tmp/rerank_fp32.log 2>&1 &
#
# 2026-09-24 에 돈 rerank 조건은 4비트 양자화 리랭커(onnx/model_q4.onnx)였다.
# 검색 층위(hit@3)는 fp32 와 결론이 같지만 상위 3개의 순서가 43~57% 질의에서
# 다르고, 이 연구에서 Re-ranking 의 효과는 바로 그 순서가 4B 의 답을 바꾸는
# 데서 나왔다(답변 +6.9%p). 그래서 답변 층위를 fp32 로 다시 잰다.
#
# Phase 2 본 run(HyDE) 이 끝나기를 기다렸다가 시작한다 — 같이 돌면 CPU 를
# 나눠 써서 HyDE 의 비용 측정(RQ3)이 흐트러진다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/activate_env.sh >/dev/null 2>&1 || true
OUT=reports/phase2-pi
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$OUT/STATUS.txt"; }

log "Phase 2 본 run 종료 대기"
until grep -q ALL_DONE "$OUT/STATUS.txt" 2>/dev/null; do sleep 600; done
log "본 run 종료 확인"

# 1. 파일 무결성 — 바꿔 넣은 fp32 모델 포함
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|MANIFEST|✗|통과|실패" || true

# 2. 속도 대조 (검색 전용, 20문항) — PC 에서는 fp32 가 3배 빨랐다. ARM 은 다를 수 있다.
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv; C=data/beir/scifact_corpus/corpus.jsonl
sed 's#models/bge-reranker-base-onnx/#models/bge-reranker-base-onnx-q4/#g' \
  configs/retrieval_scifact_bge_rerank.yaml > /tmp/retrieval_scifact_rerank_q4.yaml
for v in fp32 q4; do
  cfg=configs/retrieval_scifact_bge_rerank.yaml; [ "$v" = q4 ] && cfg=/tmp/retrieval_scifact_rerank_q4.yaml
  ./build/rag_query --model_config configs/model_qwen3_4b.yaml --retrieval_config "$cfg" \
    --dataset scifact --split test --questions $Q --qrels $R --corpus $C \
    --output_jsonl "$OUT/speed_rerank_${v}.jsonl" --advanced rerank --limit 20 --retrieval_only > /dev/null 2>&1
  log "속도 대조 $v: 리랭크 중앙 $(python3 -c "
import json,statistics as st
r=[json.loads(l)['trace']['latency_ms']['rerank'] for l in open('$OUT/speed_rerank_${v}.jsonl')]
print(f'{st.median(r)/1000:.1f}s')")"
done

# 3. 답변 층위 본 측정. 기존 q4 결과는 이름을 바꿔 남긴다 — 둘을 나란히 보고할 것이다.
for ext in jsonl log jsonl.manifest.json; do
  [ -f "$OUT/scifact_rerank.$ext" ] && mv "$OUT/scifact_rerank.$ext" "$OUT/scifact_rerank_q4.$ext"
done
log "[rerank fp32] 시작"
s=$(date +%s)
./build/rag_query --model_config configs/model_qwen3_4b.yaml \
  --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
  --dataset scifact --split test --questions $Q --qrels $R --corpus $C \
  --output_jsonl "$OUT/scifact_rerank.jsonl" --advanced rerank > "$OUT/scifact_rerank.log" 2>&1
log "[rerank fp32] exit=$? rows=$(wc -l < $OUT/scifact_rerank.jsonl 2>/dev/null) $((($(date +%s)-s)/60))분"
status "rerank_fp32 done $(date '+%m/%d %H:%M')"
status "FP32_DONE"
