#!/usr/bin/env bash
# FiQA 답변 층위 — Gemma 4 E2B, 7조건 × 100문항. 파이에서 실행한다.
#
#   nohup bash scripts/run_fiqa_answer_gemma4_pi.sh > /tmp/fiqa_gemma4.log 2>&1 &
#
# Qwen3-4B 의 FiQA 결과(다섯 기법 모두 검출 한계 이하)가 모델 계열과 무관한지
# 본다. 질의 표본·설정·채점은 Qwen run(run_fiqa_answer_pi.sh)과 같고, 바뀐 것은
# 모델과 빌드(build-gemma4, llama.cpp 4da6337)뿐이다. stop 문자열 버그는 이미
# 고친 코드라 빠진 행 채우기가 필요 없다.
#
# Gemma SciFact run 이 끝나기를 기다렸다가 시작한다 — 같이 돌면 CPU 를 나눠
# 써서 두 run 의 비용 측정이 모두 흐트러진다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export LLAMA_CPP_ROOT="$PWD/third_party/llama.cpp-gemma4"
source scripts/activate_env.sh >/dev/null 2>&1 || true
set +e

OUT=reports/fiqa-answer-pi-gemma4-e2b
mkdir -p "$OUT"
Q=data/beir/fiqa/queries_answer100.jsonl; R=data/beir/fiqa/qrels/test_answer100.tsv
C=data/beir/fiqa_corpus/corpus.jsonl
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$OUT/STATUS.txt"; }

run() {  # mode outname [extra args]
  local mode="$1" name="$2"; shift 2
  if [ -s "$OUT/fiqa_$name.jsonl" ]; then log "[$name] 이미 있음, 건너뜀"; return; fi
  log "[$name] 시작"
  local s=$(date +%s)
  ./build-gemma4/rag_query --model_config configs/model_gemma4_e2b.yaml \
    --retrieval_config configs/retrieval_fiqa_bge_rerank.yaml \
    --dataset fiqa --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/fiqa_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/fiqa_$name.log" 2>&1
  log "[$name] exit=$? rows=$(wc -l < "$OUT/fiqa_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
  status "$name done $(date +%m/%d\ %H:%M)"
}

log "Gemma SciFact run 종료 대기"
until grep -q ALL_DONE reports/phase2-pi-gemma4-e2b/STATUS.txt 2>/dev/null; do sleep 600; done
ldd build-gemma4/rag_query | grep -q "llama.cpp-gemma4" || { log "libllama 경로가 새 빌드가 아니다"; exit 1; }
log "해시 대조"
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|✗|통과" || true

# 싼 것부터 — 중간에 멈춰도 비싼 조건 하나만 잃도록.
run none                   none
run none                   oracle_noisy --context_source oracle_noisy
run mmr                    mmr
run query_rewrite          query_rewrite
run rerank                 rerank
run contextual_compression contextual_compression
run hyde                   hyde

log "FIQA_GEMMA4_DONE"
status "ALL_DONE $(date +%m/%d\ %H:%M)"
