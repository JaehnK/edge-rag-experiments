#!/usr/bin/env bash
# FiQA 답변 층위 — 7조건 × 100문항, 4B, 답변 생성 포함. 파이에서 실행한다.
#
#   nohup bash scripts/run_fiqa_answer_pi.sh > /tmp/fiqa_answer.log 2>&1 &
#
# 왜 이 run 이 있는가. SciFact 하나로 낸 답변 층위 결과(Re-ranking·HyDE 효과,
# CC 역효과)가 과제 유형이 다른 데이터셋에서도 나오는지 본다. SciFact 는 주장
# 판정, FiQA 는 서술형 금융 질의응답이다. NFCorpus 는 정답 답변이 없고 질의당
# 관련 문서가 수십 개라 답변 채점 기준을 세울 수 없어 검색 층위에만 둔다.
#
# 100문항은 test 648 중 seed 42 무작위 표본(data/beir/fiqa/queries_answer100.jsonl).
# 전량은 HyDE 만 5일이 넘는다. 채점(정답 문서 기준 RAGAS faithfulness)은 PC 에서.
#
# 설정은 SciFact 본 run 과 같다 — 같은 4B, 같은 max_new_tokens(128), fp32 리랭커,
# 후보 풀 9, HyDE 원문 기본값. 서술형 답이 128토큰에서 잘리는 경우가 있지만
# (스모크 3문항 중 1건) 조건 간 비교에는 같은 조건이라 영향이 없다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source scripts/activate_env.sh >/dev/null 2>&1 || true

OUT=reports/fiqa-answer-pi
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
  ./build/rag_query --model_config configs/model_qwen3_4b.yaml \
    --retrieval_config configs/retrieval_fiqa_bge_rerank.yaml \
    --dataset fiqa --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/fiqa_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/fiqa_$name.log" 2>&1
  log "[$name] exit=$? rows=$(wc -l < "$OUT/fiqa_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
  status "$name done $(date +%m/%d\ %H:%M)"
}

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

log "FIQA_ANSWER_DONE"
status "ALL_DONE $(date +%m/%d\ %H:%M)"
