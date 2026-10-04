#!/usr/bin/env bash
# 리랭커 건전성 점검 — 표준 BEIR 식 재정렬(후보 100)에서 nDCG@10. PC 에서 실행한다.
#
#   setsid nohup bash scripts/run_reranker_sanity_pc.sh > /tmp/reranker_sanity.log 2>&1 &
#
# 본 실험에서 리랭커가 FiQA 의 dense 검색을 못 이겼다(648문항 hit@3 +0.3%p). 구현은
# PyTorch 원본과 점수가 소수 셋째 자리까지 같지만, 크로스인코더가 넓은 후보에서
# 실제로 순위를 개선하는지는 따로 보인 적이 없다. 후보 100 을 재정렬해 dense 대비
# nDCG@10 이 오르는지, dense 자체가 공개값과 비슷한지를 본다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=reports/reranker-sanity-pc
mkdir -p "$OUT"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
for ds in scifact fiqa; do
  for mode in none rerank; do
    [ -s "$OUT/${ds}_$mode.jsonl" ] && { log "[$ds $mode] 이미 있음"; continue; }
    log "[$ds $mode] 시작"
    ./build/rag_query --model_config configs/model_qwen3_4b.pc.yaml \
      --retrieval_config "configs/retrieval_${ds}_beir_sanity.yaml" \
      --dataset "$ds" --split test --questions "data/beir/$ds/queries.jsonl" \
      --qrels "data/beir/$ds/qrels/test.tsv" --corpus "data/beir/${ds}_corpus/corpus.jsonl" \
      --output_jsonl "$OUT/${ds}_$mode.jsonl" --advanced "$mode" --retrieval_only > "$OUT/${ds}_$mode.log" 2>&1
    log "[$ds $mode] exit=$? rows=$(wc -l < "$OUT/${ds}_$mode.jsonl")"
  done
done
log "SANITY_DONE"
