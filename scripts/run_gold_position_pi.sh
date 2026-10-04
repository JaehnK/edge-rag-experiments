#!/usr/bin/env bash
# 정답 위치 실험(experiment_design.md B1) — 파이 본 측정. 파이에서 실행한다.
#
#   nohup bash scripts/run_gold_position_pi.sh > /tmp/goldpos.log 2>&1 &
#
# SciFact 판정가능 중 none 에 정답이 든 157문항(data/beir/scifact/queries_goldpos.jsonl)을
# 같은 3개 청크, 정답을 앞으로(gold_first) / 뒤로(gold_last) 두 순서로 돌린다.
# Qwen3-4B 를 먼저, Gemma 4 E2B 를 다음에 돈다.
#
# 원래 순서(none)는 본 실험 결과를 재사용한다. 그 run 뒤에 빌드가 바뀌었으므로
# (stop 문자열 수정, 이번 B1 코드) 먼저 10문항을 다시 돌려 응답이 글자 단위로 같은지
# 확인하고, 하나라도 다르면 157문항 none 을 새로 돈다 — 설계에 적은 규칙 그대로.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
BASE=reports/goldpos-pi
mkdir -p "$BASE"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$BASE/STATUS.txt"; }
Q=data/beir/scifact/queries_goldpos.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl

# 1. 빌드 — 두 바이너리 모두 B1 코드로. 각자 제 llama.cpp 를 쓴다.
log "빌드"
cmake --build build -j3 --target rag_query > "$BASE/build_qwen.log" 2>&1 || { log "build 실패"; exit 1; }
cmake --build build-gemma4 -j3 --target rag_query > "$BASE/build_gemma4.log" 2>&1 || { log "build-gemma4 실패"; exit 1; }

# 2. 해시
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
    q() {  # out_name context_source questions [extra]
      ./$bin/rag_query --model_config "$cfg" --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
        --dataset scifact --split test --questions "$3" --qrels "$R" --corpus "$C" \
        --output_jsonl "$OUT/$1.jsonl" --advanced none --context_source "$2" "${@:4}" > "$OUT/$1.log" 2>&1
    }

    # 원래 순서 재사용 확인
    if [ ! -s "$OUT/check_none10.jsonl" ]; then
      log "[$name] none 10문항 재현 확인"
      q check_none10 retrieved "$Q" --limit 10
    fi
    same=$(python3 - "$OUT/check_none10.jsonl" "$main_none" <<'PY'
import json, sys
new = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
old = {json.loads(l)["sample_id"]: json.loads(l)["response"] for l in open(sys.argv[2]) if l.strip()}
print(sum(1 for r in new if old.get(r["sample_id"]) == r["response"]), len(new))
PY
)
    log "[$name] none 재현 $same (같음/전체)"
    if [ "${same% *}" = "${same#* }" ] && [ "${same#* }" = "10" ]; then
      status "$name none_reuse ok ($same)"
    else
      status "$name none_reuse MISMATCH ($same) — none 157 새로 돈다"
      [ -s "$OUT/scifact_none.jsonl" ] || { log "[$name] none 157 시작"; q scifact_none retrieved "$Q"; }
    fi

    for cs in gold_first gold_last; do
      [ -s "$OUT/scifact_$cs.jsonl" ] && { log "[$name $cs] 이미 있음"; continue; }
      log "[$name $cs] 시작"; s=$(date +%s)
      q "scifact_$cs" "$cs" "$Q"
      log "[$name $cs] exit=$? rows=$(wc -l < "$OUT/scifact_$cs.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
      status "$name $cs done $(date '+%m/%d %H:%M')"
    done
  )
}

run_model qwen3-4b   build        configs/model_qwen3_4b.yaml   reports/phase2-pi/scifact_none.jsonl              third_party/llama.cpp
run_model gemma4-e2b build-gemma4 configs/model_gemma4_e2b.yaml reports/phase2-pi-gemma4-e2b/scifact_none.jsonl   third_party/llama.cpp-gemma4
log "GOLDPOS_PI_DONE"
status "ALL_DONE $(date '+%m/%d %H:%M')"
