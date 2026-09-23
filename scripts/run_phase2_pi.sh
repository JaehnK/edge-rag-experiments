#!/usr/bin/env bash
# Phase 2 본 run — SciFact 7조건 × 300문항, 4B, 답변 생성 포함. 파이에서 실행한다.
#
#   nohup bash scripts/run_phase2_pi.sh > /tmp/phase2.log 2>&1 &
#
# 약 95시간이고 HyDE 가 그 70% 다. 순서는 싼 것부터 — 중간에 무슨 일이 나도
# 비싼 조건 하나만 잃도록.
#
# 결과를 주기적으로 PC 로 회수한다. 2026-09-17 에 SD 카드가 죽으면서 파이에만
# 있던 측정을 잃었다. 등급이 높은 카드로 바꿨어도 95시간 연속 기록을 한 번에
# 가져오는 구조면 마지막에 전부 잃는다 (계획서 §10.1).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/activate_env.sh >/dev/null 2>&1 || true

OUT=reports/phase2-pi
PC="${PC:-jaehun@192.168.0.2}"          # 회수 대상. 안 되면 건너뛰고 계속 간다
PC_DIR="${PC_DIR:-playground/edge_rag/edge-rag-experiments/reports/phase2-pi}"
mkdir -p "$OUT"
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

pull() {  # 결과를 PC 로 밀어 둔다. 실패해도 run 은 계속한다.
  rsync -az --timeout=60 "$OUT/" "${PC}:${PC_DIR}/" 2>/dev/null \
    && log "  회수 완료" || log "  회수 실패 (PC 꺼짐?) — run 은 계속"
}

run() {  # mode outname [extra args]
  local mode="$1" name="$2"; shift 2
  if [ -s "$OUT/scifact_$name.jsonl" ]; then log "[$name] 이미 있음, 건너뜀"; return; fi
  log "[$name] 시작"
  local s=$(date +%s)
  ./build/rag_query --model_config configs/model_qwen3_4b.yaml \
    --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
    --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/scifact_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/scifact_$name.log" 2>&1
  log "[$name] exit=$? rows=$(wc -l < "$OUT/scifact_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
  pull
}

# 실행 전 파일 무결성부터. 손상된 GGUF 는 조용히 틀린 답을 낸다.
log "해시 대조"
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|✗" || true

run none                   none
run none                   oracle_noisy --context_source oracle_noisy
run mmr                    mmr
run query_rewrite          query_rewrite
run rerank                 rerank
run contextual_compression contextual_compression
run hyde                   hyde          # 마지막. 혼자 ~69시간

log "PHASE2_PI_DONE"
pull
