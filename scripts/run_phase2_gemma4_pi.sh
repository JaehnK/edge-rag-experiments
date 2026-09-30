#!/usr/bin/env bash
# 두 번째 모델 계열 본 run — Gemma 4 E2B, SciFact 7조건 × 300문항. 파이에서 실행한다.
#
#   nohup bash scripts/run_phase2_gemma4_pi.sh > /tmp/phase2_gemma4.log 2>&1 &
#
# PC run(scripts/run_phase2_gemma4_pc.sh)은 예행이고 보고 값은 이 run 이다 — Qwen
# 때와 같은 이유(온디바이스 비용은 파이에서만 의미가 있다).
#
# FiQA 답변 층위 run 이 끝나기를 기다렸다가 시작한다. 같이 돌면 CPU 를 나눠 써서
# FiQA 의 비용 측정이 흐트러진다. 대기 뒤에:
#   1. llama.cpp 4da6337 을 third_party/llama.cpp-gemma4 에 따로 빌드한다
#      (Qwen 결과를 낸 third_party/llama.cpp 는 건드리지 않는다)
#   2. rag_query 를 build-gemma4/ 에 따로 빌드한다
#   3. 모델 해시를 대조한다
#   4. 7조건을 싼 것부터 돈다
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
OUT=reports/phase2-pi-gemma4-e2b
mkdir -p "$OUT"
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
status() { echo "$*" >> "$OUT/STATUS.txt"; }
LLAMA_REF=4da6337767f973e2b4d0797e5b323d77d8565e4a
LDIR="$ROOT/third_party/llama.cpp-gemma4"

log "FiQA 답변 run 과 빠진 행 채우기(fill_fiqa_skipped_pi.sh) 종료 대기"
until grep -q FILL_DONE reports/fiqa-answer-pi/STATUS.txt 2>/dev/null; do sleep 600; done
log "FiQA 종료 확인"

# 1. llama.cpp (새 버전, 별도 디렉터리)
if [ ! -f "$LDIR/build/bin/libllama.so" ]; then
  [ -d "$LDIR/.git" ] || git clone -q https://github.com/ggml-org/llama.cpp.git "$LDIR"
  git -C "$LDIR" fetch -q origin && git -C "$LDIR" checkout -q "$LLAMA_REF" || { log "llama.cpp checkout 실패"; exit 1; }
  # 4코어에서 -j4 는 메모리 압박으로 느려진다(provision_pi.sh 와 같은 이유)
  cmake -S "$LDIR" -B "$LDIR/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF > "$OUT/llama_build.log" 2>&1 \
    && cmake --build "$LDIR/build" -j3 --target llama >> "$OUT/llama_build.log" 2>&1 || { log "llama.cpp 빌드 실패"; exit 1; }
  # --target llama: 라이브러리만. 전체 빌드는 4da6337 의 통합 CLI(bin/llama)가
  # 서버 구현을 링크하려다 실패한다(LLAMA_BUILD_SERVER=OFF 라서). 우리는 libllama 만 쓴다.
fi
log "llama.cpp $(git -C "$LDIR" rev-parse --short HEAD) 준비"

# 2. rag_query (별도 빌드 디렉터리)
cmake -S "$ROOT" -B "$ROOT/build-gemma4" -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="$ROOT/third_party/onnxruntime-linux-aarch64-1.24.3" \
  -DLLAMA_CPP_ROOT="$LDIR" > "$OUT/rag_build.log" 2>&1 \
  && cmake --build "$ROOT/build-gemma4" -j3 --target rag_query >> "$OUT/rag_build.log" 2>&1 || { log "rag_query 빌드 실패"; exit 1; }

# activate_env.sh 는 기본으로 옛 llama.cpp 경로를 잡는다. 새 빌드를 가리키게 하고
# 그 스크립트가 켜는 set -e 는 끈다(한 조건 실패로 전체가 멈추지 않게).
export LLAMA_CPP_ROOT="$LDIR"
source scripts/activate_env.sh >/dev/null 2>&1 || true
set +e
ldd build-gemma4/rag_query | grep -q "llama.cpp-gemma4" || { log "libllama 경로가 새 빌드가 아니다"; exit 1; }

# 3. 모델 해시
want=$(awk '$1=="E2B"{print $5}' models/gemma4/MANIFEST.txt)
got=$(sha256sum models/gemma4/gemma-4-E2B-it-Q4_K_M.gguf | cut -d' ' -f1)
[ "$want" = "$got" ] || { log "모델 해시 불일치: $got"; exit 1; }
log "모델 해시 일치"

# 4. 본 측정
Q=data/beir/scifact/queries.jsonl; R=data/beir/scifact/qrels/test.tsv
C=data/beir/scifact_corpus/corpus.jsonl
run() {  # mode outname [extra args]
  local mode="$1" name="$2"; shift 2
  if [ -s "$OUT/scifact_$name.jsonl" ]; then log "[$name] 이미 있음, 건너뜀"; return; fi
  log "[$name] 시작"
  local s=$(date +%s)
  ./build-gemma4/rag_query --model_config configs/model_gemma4_e2b.yaml \
    --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
    --dataset scifact --split test --questions "$Q" --qrels "$R" --corpus "$C" \
    --output_jsonl "$OUT/scifact_$name.jsonl" --advanced "$mode" "$@" \
    > "$OUT/scifact_$name.log" 2>&1
  log "[$name] exit=$? rows=$(wc -l < "$OUT/scifact_$name.jsonl" 2>/dev/null) $((($(date +%s)-s)/60))분"
  status "$name done $(date +%m/%d\ %H:%M)"
}
run none                   none
run none                   oracle_noisy --context_source oracle_noisy
run mmr                    mmr
run query_rewrite          query_rewrite
run rerank                 rerank
run contextual_compression contextual_compression
run hyde                   hyde
log "GEMMA4_PI_DONE"
status "ALL_DONE $(date +%m/%d\ %H:%M)"
