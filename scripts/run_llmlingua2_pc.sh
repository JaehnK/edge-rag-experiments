#!/usr/bin/env bash
# advanced=llmlingua2 PC 예행 (experiment_design.md B6). 보고 값은 파이 run 이다.
#
#   setsid nohup bash scripts/run_llmlingua2_pc.sh > /tmp/llmlingua2_pc.log 2>&1 &
#
# BUILD_QWEN 을 따로 줄 수 있다 — 리랭커 점검이 build/rag_query 를 쓰는 동안 build/ 를
# 다시 빌드하지 않으려고 개발 빌드(build-dev)를 쓴다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
BUILD_QWEN="${BUILD_QWEN:-build}"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
run() {  # name bin cfg dataset questions qrels out
  local name=$1 bin=$2 cfg=$3 ds=$4 q=$5 r=$6 out=$7
  mkdir -p "$out"
  [ -s "$out/${ds}_llmlingua2.jsonl" ] && { log "[$name $ds] 이미 있음"; return; }
  log "[$name $ds] 시작"
  ./$bin/rag_query --model_config "$cfg" --retrieval_config "configs/retrieval_${ds}_bge_rerank.yaml" \
    --dataset "$ds" --split test --questions "$q" --qrels "$r" --corpus "data/beir/${ds}_corpus/corpus.jsonl" \
    --output_jsonl "$out/${ds}_llmlingua2.jsonl" --advanced llmlingua2 > "$out/${ds}_llmlingua2.log" 2>&1
  log "[$name $ds] exit=$? rows=$(wc -l < "$out/${ds}_llmlingua2.jsonl")"
}
run qwen3-4b "$BUILD_QWEN" configs/model_qwen3_4b.pc.yaml scifact data/beir/scifact/queries.jsonl data/beir/scifact/qrels/test.tsv reports/phase2-pc
run gemma4-e2b build-gemma4 configs/model_gemma4_e2b.pc.yaml scifact data/beir/scifact/queries.jsonl data/beir/scifact/qrels/test.tsv reports/phase2-pc-gemma4-e2b
log "LLMLINGUA2_PC_DONE"
