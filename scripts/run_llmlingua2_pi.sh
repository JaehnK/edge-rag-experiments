#!/usr/bin/env bash
# advanced=llmlingua2 파이 본 측정 (experiment_design.md B6). 파이에서 실행한다.
#
#   setsid nohup bash scripts/run_llmlingua2_pi.sh > /tmp/llmlingua2.log 2>&1 &
#
# 네 조합: Qwen3-4B SciFact 300 → FiQA 100 → Gemma 4 E2B SciFact 300 → FiQA 100.
# 결과는 각 조합의 본 실험 디렉터리에 *_llmlingua2.jsonl 로 둔다 — none 과 같은 자리에
# 있어야 집계 스크립트가 같은 문항으로 짝짓는다. 진행은 reports/llmlingua2-pi-STATUS.txt.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
ST=reports/llmlingua2-pi-STATUS.txt
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$ST"; }

log "빌드"
cmake --build build -j3 --target rag_query > /tmp/llmlingua2_build_qwen.log 2>&1 || { log "build 실패"; exit 1; }
cmake --build build-gemma4 -j3 --target rag_query > /tmp/llmlingua2_build_gemma4.log 2>&1 || { log "build-gemma4 실패"; exit 1; }
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|✗|통과|실패" || true

run() {  # name bin cfg llama_root ds questions qrels outdir
  local name=$1 bin=$2 cfg=$3 lroot=$4 ds=$5 q=$6 r=$7 out=$8
  local f="$out/${ds}_llmlingua2.jsonl"
  [ -s "$f" ] && { log "[$name $ds] 이미 있음"; return; }
  (
    export LLAMA_CPP_ROOT="$ROOT/$lroot"
    source scripts/activate_env.sh >/dev/null 2>&1 || true
    set +e
    log "[$name $ds] 시작"; s=$(date +%s)
    ./$bin/rag_query --model_config "$cfg" --retrieval_config "configs/retrieval_${ds}_bge_rerank.yaml" \
      --dataset "$ds" --split test --questions "$q" --qrels "$r" --corpus "data/beir/${ds}_corpus/corpus.jsonl" \
      --output_jsonl "$f" --advanced llmlingua2 > "$out/${ds}_llmlingua2.log" 2>&1
    log "[$name $ds] exit=$? rows=$(wc -l < "$f" 2>/dev/null) $((($(date +%s)-s)/60))분"
  )
  status "$name $ds done $(date '+%m/%d %H:%M')"
}
SQ=data/beir/scifact/queries.jsonl; SR=data/beir/scifact/qrels/test.tsv
FQ=data/beir/fiqa/queries_answer100.jsonl; FR=data/beir/fiqa/qrels/test_answer100.tsv
run qwen3-4b   build        configs/model_qwen3_4b.yaml   third_party/llama.cpp        scifact $SQ $SR reports/phase2-pi
run qwen3-4b   build        configs/model_qwen3_4b.yaml   third_party/llama.cpp        fiqa    $FQ $FR reports/fiqa-answer-pi
run gemma4-e2b build-gemma4 configs/model_gemma4_e2b.yaml third_party/llama.cpp-gemma4 scifact $SQ $SR reports/phase2-pi-gemma4-e2b
run gemma4-e2b build-gemma4 configs/model_gemma4_e2b.yaml third_party/llama.cpp-gemma4 fiqa    $FQ $FR reports/fiqa-answer-pi-gemma4-e2b
log "LLMLINGUA2_PI_DONE"
status "ALL_DONE $(date '+%m/%d %H:%M')"
