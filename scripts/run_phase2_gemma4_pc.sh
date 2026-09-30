#!/usr/bin/env bash
# 두 번째 모델 계열 — Gemma 4 E2B 로 SciFact 7조건 × 300문항. PC(GPU)에서 실행한다.
#
#   nohup bash scripts/run_phase2_gemma4_pc.sh > /tmp/phase2_gemma4.log 2>&1 &
#
# "Qwen3-4B 만의 특성 아니냐"는 반론에 답하기 위한 run 이다. 모델만 바꾸고
# 나머지(검색 설정, 프롬프트, 샘플링, 후보 풀, fp32 리랭커)는 파이 본 run 과 같다.
# Gemma 4 는 새 llama.cpp(4da6337)가 필요해 build-gemma4/rag_query 로 돈다. 엔진
# 버전 효과는 따로 쟀다(reports/engine-check-pc, Qwen none 판정 297/300 동일).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# activate_env.sh 는 기본으로 옛 llama.cpp 의 라이브러리 경로를 LD_LIBRARY_PATH 앞에
# 넣는다. 그러면 build-gemma4/rag_query 가 옛 libllama 를 잡아 gemma4 를 못 연다
# (2026-09-28 첫 시도가 이렇게 죽었다). 새 빌드를 가리키게 하고, 그 스크립트가
# 켜는 set -e 도 끈다 — 한 조건이 실패하면 나머지 조건까지 멈추지 않게.
export LLAMA_CPP_ROOT="$PWD/third_party/llama.cpp-gemma4"
source scripts/activate_env.sh >/dev/null 2>&1 || true
set +e

OUT=reports/phase2-pc-gemma4-e2b
mkdir -p "$OUT"
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

run() {  # mode outname [extra args]
  local mode="$1" name="$2"; shift 2
  if [ -s "$OUT/scifact_$name.jsonl" ]; then log "[$name] 이미 있음, 건너뜀"; return; fi
  log "[$name] 시작"
  local s=$(date +%s)
  ./build-gemma4/rag_query --model_config configs/model_gemma4_e2b.pc.yaml \
    --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
    --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/scifact_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/scifact_$name.log" 2>&1
  log "[$name] exit=$? rows=$(wc -l < "$OUT/scifact_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
}

run none                   none
run none                   oracle_noisy --context_source oracle_noisy
run mmr                    mmr
run query_rewrite          query_rewrite
run rerank                 rerank
run contextual_compression contextual_compression
run hyde                   hyde
log "GEMMA4_PC_DONE"
