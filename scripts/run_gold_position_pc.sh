#!/usr/bin/env bash
# 정답 위치 실험(experiment_design.md B1) PC 예행. 보고 값은 파이 run 이다.
#
#   bash scripts/run_gold_position_pc.sh
#
# activate_env.sh 는 거치지 않는다 — 옛 llama.cpp 경로를 LD_LIBRARY_PATH 앞에 넣어
# build-gemma4 가 옛 libllama 를 잡는다(2026-09-28). 두 바이너리 모두 rpath 로 제
# 라이브러리를 찾는다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
Q=data/beir/scifact/queries_goldpos.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
for spec in "qwen3-4b build configs/model_qwen3_4b.pc.yaml" "gemma4-e2b build-gemma4 configs/model_gemma4_e2b.pc.yaml"; do
  set -- $spec; name=$1; bin=$2; cfg=$3
  OUT=reports/goldpos-pc/$name; mkdir -p "$OUT"
  for cs in gold_first gold_last; do
    [ -s "$OUT/scifact_$cs.jsonl" ] && { log "[$name $cs] 이미 있음"; continue; }
    log "[$name $cs] 시작"
    ./$bin/rag_query --model_config "$cfg" --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
      --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
      --output_jsonl "$OUT/scifact_$cs.jsonl" --advanced none --context_source "$cs" > "$OUT/scifact_$cs.log" 2>&1
    log "[$name $cs] exit=$? rows=$(wc -l < "$OUT/scifact_$cs.jsonl")"
  done
done
log "GOLDPOS_PC_DONE"
