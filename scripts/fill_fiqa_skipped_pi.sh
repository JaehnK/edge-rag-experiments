#!/usr/bin/env bash
# FiQA 답변 run 의 빠진 행을 채운다. 파이에서 실행한다.
#
#   nohup bash scripts/fill_fiqa_skipped_pi.sh > /tmp/fiqa_fill.log 2>&1 &
#
# 왜: 09/28 run 에서 조건마다 100문항 중 7~12문항이 "empty generated response"
# 로 빠졌다. Qwen3 가 /no_think 로 쓰는 "<think>\n\n</think>\n\n" 뒤에 답이
# "Passage 2 explains ..." 로 시작하면, 답 첫 글자 앞의 줄바꿈이 stop 문자열
# "\nPassage " 에 걸려 답 전체가 지워졌다(generator.cpp trimAtStopString). 지워진
# 것은 지문을 인용하는 정상 답변이었다. 빠진 행이 조건마다 달라서 그대로 두면
# 비교가 기울어진다.
#
# 고친 코드는 stop 문자열을 답 첫 글자부터만 찾는다. 빠지지 않은 행은 그
# 경계에서 걸린 적이 없으므로 결과가 같다(PC 에서 SciFact 60문항 글자 단위
# 동일 확인). 그래서 전체를 다시 돌리지 않고 빠진 행만 고친 빌드로 채운다.
# 원본은 prefill/ 에 남긴다.
#
# FiQA run 이 끝나기를 기다렸다가 시작하고, 끝나면 Gemma run 이 기다리는
# FILL_DONE 을 STATUS 에 쓴다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/activate_env.sh >/dev/null 2>&1 || true
set +e
OUT=reports/fiqa-answer-pi
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }

log "FiQA run 종료 대기"
until grep -q ALL_DONE "$OUT/STATUS.txt" 2>/dev/null; do sleep 600; done
log "FiQA 종료 확인 — 고친 코드로 rag_query 재빌드"
cmake --build build -j3 --target rag_query > "$OUT/fill_build.log" 2>&1 || { log "빌드 실패"; exit 1; }

mkdir -p "$OUT/prefill"
Q=data/beir/fiqa/queries_answer100.jsonl; R=data/beir/fiqa/qrels/test_answer100.tsv
C=data/beir/fiqa_corpus/corpus.jsonl
for spec in "none none" "oracle_noisy none --context_source oracle_noisy" "mmr mmr" \
            "query_rewrite query_rewrite" "rerank rerank" \
            "contextual_compression contextual_compression" "hyde hyde"; do
  set -- $spec; name="$1"; mode="$2"; shift 2
  f="$OUT/fiqa_$name.jsonl"
  [ -f "$OUT/prefill/fiqa_$name.jsonl" ] && { log "[$name] 이미 채움, 건너뜀"; continue; }
  sub="$OUT/prefill/q_$name.jsonl"
  python3 - "$f" "$Q" "$sub" <<'PY'
import json, sys
f, q, sub = sys.argv[1:]
have = {json.loads(l)["sample_id"] for l in open(f) if l.strip()}
with open(sub, "w") as out:
    for l in open(q):
        if json.loads(l)["_id"] not in have:
            out.write(l)
PY
  n=$(wc -l < "$sub")
  log "[$name] 빠진 행 $n 개 채움 시작"
  cp "$f" "$OUT/prefill/fiqa_$name.jsonl"
  cp "$f.manifest.json" "$OUT/prefill/fiqa_$name.jsonl.manifest.json" 2>/dev/null
  [ "$n" -eq 0 ] && continue
  s=$(date +%s)
  ./build/rag_query --model_config configs/model_qwen3_4b.yaml \
    --retrieval_config configs/retrieval_fiqa_bge_rerank.yaml \
    --dataset fiqa --split test --questions "$sub" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/prefill/fill_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/prefill/fill_$name.log" 2>&1
  rc=$?
  cat "$OUT/prefill/fill_$name.jsonl" >> "$f"
  log "[$name] exit=$rc 채운 행 $(wc -l < "$OUT/prefill/fill_$name.jsonl") → 합계 $(wc -l < "$f") $((($(date +%s)-s)/60))분"
done
echo "FILL_DONE $(date '+%m/%d %H:%M')" >> "$OUT/STATUS.txt"
log "FILL_DONE"
