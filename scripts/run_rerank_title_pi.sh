#!/usr/bin/env bash
# B7 — SciFact Re-ranking 재측정, 리랭커 입력에 문서 제목. 파이에서 실행한다.
#
#   setsid nohup bash scripts/run_rerank_title_pi.sh > /tmp/rerank_title.log 2>&1 &
#
# 본 실험 Re-ranking 은 리랭커에 제목 없는 청크를 넣었다. B5 진단에서 그것이 SciFact
# 재정렬 품질을 떨어뜨린 것으로 확인돼(nDCG@10 0.665 대 표준 입력 0.709), 표준 입력으로
# 다시 잰다. 제목은 리랭커 점수에만 쓰이고 프롬프트 본문은 그대로다. Qwen 다음 Gemma.
# none 은 본 실험 결과를 재사용한다 — 빌드가 바뀌었으므로 10문항 재현을 먼저 확인한다
# (B1 과 같은 규칙).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
BASE=reports/rerank-title-pi
mkdir -p "$BASE"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$BASE/STATUS.txt"; }
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
CFG=configs/retrieval_scifact_bge_rerank_title.yaml

log "빌드"
cmake --build build -j3 --target rag_query > "$BASE/build_qwen.log" 2>&1 || { log "build 실패"; exit 1; }
cmake --build build-gemma4 -j3 --target rag_query > "$BASE/build_gemma4.log" 2>&1 || { log "build-gemma4 실패"; exit 1; }
bash scripts/verify_pi.sh 2>&1 | grep -E "해시|✗|통과" || true
want=$(awk '$1=="E2B"{print $5}' models/gemma4/MANIFEST.txt)
got=$(sha256sum models/gemma4/gemma-4-E2B-it-Q4_K_M.gguf | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "Gemma 해시 불일치"; exit 1; }

run_model() {  # name bin cfg main_none llama_root
  local name=$1 bin=$2 cfg=$3 main_none=$4 lroot=$5
  local OUT="$BASE/$name"; mkdir -p "$OUT"
  (
    export LLAMA_CPP_ROOT="$ROOT/$lroot"
    source scripts/activate_env.sh >/dev/null 2>&1 || true
    set +e
    q() {  # out_name advanced retrieval_cfg [extra]
      ./$bin/rag_query --model_config "$cfg" --retrieval_config "$3" \
        --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
        --output_jsonl "$OUT/$1.jsonl" --advanced "$2" "${@:4}" > "$OUT/$1.log" 2>&1
    }
    if [ ! -s "$OUT/check_none10.jsonl" ]; then
      log "[$name] none 10문항 재현 확인"
      q check_none10 none configs/retrieval_scifact_bge_rerank.yaml --limit 10
    fi
    same=$(python3 - "$OUT/check_none10.jsonl" "$main_none" <<'PY'
import json, sys
new = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
old = {json.loads(l)["sample_id"]: json.loads(l)["response"] for l in open(sys.argv[2]) if l.strip()}
print(sum(1 for r in new if old.get(r["sample_id"]) == r["response"]), len(new))
PY
)
    log "[$name] none 재현 $same (같음/전체)"
    if [ "$same" = "10 10" ]; then
      status "$name none_reuse ok ($same)"
    else
      status "$name none_reuse MISMATCH ($same) — none 300 새로 돈다"
      [ -s "$OUT/scifact_none.jsonl" ] || { log "[$name] none 300 시작"; q scifact_none none configs/retrieval_scifact_bge_rerank.yaml; }
    fi
    if [ ! -s "$OUT/scifact_rerank.jsonl" ]; then
      log "[$name rerank+title] 시작"; s=$(date +%s)
      q scifact_rerank rerank "$CFG"
      log "[$name rerank+title] exit=$? rows=$(wc -l < "$OUT/scifact_rerank.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
      status "$name rerank_title done $(date '+%m/%d %H:%M')"
    fi
  )
}

run_model qwen3-4b   build        configs/model_qwen3_4b.yaml   reports/phase2-pi/scifact_none.jsonl              third_party/llama.cpp
run_model gemma4-e2b build-gemma4 configs/model_gemma4_e2b.yaml reports/phase2-pi-gemma4-e2b/scifact_none.jsonl   third_party/llama.cpp-gemma4
log "RERANK_TITLE_DONE"
status "ALL_DONE $(date '+%m/%d %H:%M')"
