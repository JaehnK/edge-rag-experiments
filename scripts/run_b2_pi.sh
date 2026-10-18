#!/usr/bin/env bash
# B2 검색기 교체 — bge-small 임베더로 SciFact 답변 층위. 파이에서 실행한다.
#
#   setsid nohup bash scripts/run_b2_pi.sh > /tmp/b2.log 2>&1 &
#
# 등록 문서 docs/paper/b2_preregistration.md, 예측 docs/paper/b2_predictions.md(커밋 fd39f01).
# 조건은 등록 순서대로 none → Re-ranking → 오라클+잡음이고, 앞 결과와 무관하게 셋 다 돈다.
# 약 16시간.
#
# 임베더 플러밍을 바꾼 빌드라, 기준 행(MiniLM none, reports/phase2-pi)을 그대로 쓰려면 이 빌드의
# MiniLM 경로가 같은 답을 내는지부터 본다(B1·B7 과 같은 10문항 규칙). 어긋나면 MiniLM none 300 을
# 새로 돌려 기준으로 쓴다 — 기준과 처치가 같은 빌드에서 나와야 짝지은 비교가 된다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
OUT=reports/b2-pi/qwen3-4b
mkdir -p "$OUT"
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
CFG=configs/retrieval_scifact_bge_rerank_title_bgesmall.yaml
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$OUT/STATUS.txt"; }

log "빌드"
cmake --build build -j3 --target rag_query > "$OUT/build.log" 2>&1 || { log "build 실패"; status "BUILD_FAILED"; exit 1; }
source scripts/activate_env.sh >/dev/null 2>&1 || true
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|✗|통과" || true
for f in model.onnx tokenizer.json; do
  want=$(awk -v f="bge-small-en-v1.5-onnx/$f" '$3==f{print $4}' models/RETRIEVAL_MANIFEST.txt)
  got=$(sha256sum "models/bge-small-en-v1.5-onnx/$f" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$got" ] || { log "bge $f 해시 불일치"; status "HASH_MISMATCH $f"; exit 1; }
done
log "bge 해시 일치"

q() {  # out_name model_cfg retrieval_cfg advanced [extra]
  local name=$1 mcfg=$2 rcfg=$3 mode=$4; shift 4
  ./build/rag_query --model_config "$mcfg" --retrieval_config "$rcfg" \
    --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/$name.jsonl" --advanced "$mode" "$@" > "$OUT/$name.log" 2>&1
}

if [ ! -s "$OUT/check_minilm_none10.jsonl" ]; then
  log "MiniLM none 10문항 재현 확인"
  q check_minilm_none10 configs/model_qwen3_4b.yaml configs/retrieval_scifact_bge_rerank.yaml none --limit 10
fi
same=$(python3 - "$OUT/check_minilm_none10.jsonl" reports/phase2-pi/scifact_none.jsonl <<'PY'
import json, sys
new = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
old = {json.loads(l)["sample_id"]: json.loads(l)["response"] for l in open(sys.argv[2]) if l.strip()}
print(sum(1 for r in new if old.get(r["sample_id"]) == r["response"]), len(new))
PY
)
log "MiniLM none 재현 $same (같음/전체)"
if [ "$same" = "10 10" ]; then
  status "minilm_none_reuse ok ($same)"
else
  status "minilm_none_reuse MISMATCH ($same) — MiniLM none 300 새로 돈다"
  [ -s "$OUT/scifact_minilm_none.jsonl" ] || q scifact_minilm_none configs/model_qwen3_4b.yaml configs/retrieval_scifact_bge_rerank.yaml none
fi

run() {  # out_name advanced [extra]
  local name=$1 mode=$2; shift 2
  if [ -s "$OUT/scifact_$name.jsonl" ]; then log "[$name] 이미 있음, 건너뜀"; return; fi
  log "[$name] 시작"; local s=$(date +%s)
  q "scifact_$name" configs/model_qwen3_4b_bgesmall.yaml "$CFG" "$mode" "$@"
  log "[$name] exit=$? rows=$(wc -l < "$OUT/scifact_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
  status "$name done $(date '+%m/%d %H:%M')"
}

run none         none
run rerank       rerank
run oracle_noisy none --context_source oracle_noisy

log "B2_PI_DONE"
status "ALL_DONE $(date '+%m/%d %H:%M')"
