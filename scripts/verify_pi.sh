#!/usr/bin/env bash
# 파이 환경이 실험을 돌릴 수 있는 상태인지 확인한다. 파이에서 실행한다.
#
# 해시 대조가 스모크 테스트보다 먼저다. 손상된 GGUF 는 정상적으로 로드되고
# 그럴듯한 답까지 내므로(계획서 §10.1), 답이 나온다고 파일이 멀쩡한 것이
# 아니다. 2026-09-14 의 비트-3 손상이 그렇게 몇 주를 숨어 있었다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
fail=0
ok()   { printf '  \033[32m✓\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m✗\033[0m %s\n' "$*"; fail=1; }

echo "== 1. 바이너리"
[ -x build/rag_query ] && ok "rag_query $(stat -c %y build/rag_query | cut -d. -f1)" || bad "build/rag_query 없음"
source scripts/activate_env.sh >/dev/null 2>&1 || true
./build/rag_query --help >/dev/null 2>&1 && ok "실행 가능" || bad "실행 실패 (LD_LIBRARY_PATH 확인)"
./build/rag_query --help 2>&1 | grep -q retrieval_only && ok "--retrieval_only 있음" || bad "구버전 바이너리"

echo "== 2. 모델 해시 (계획서 §10.1)"
# 두 매니페스트의 열 수가 다르다.
#   models/qwen3/MANIFEST.txt   size repo revision file sha256 bytes   (6열)
#   models/RETRIEVAL_MANIFEST   role repo file sha256 bytes            (5열)
# 같은 방식으로 읽으면 revision 을 파일명으로 착각해 "파일 없음"이 뜨는데,
# 그 메시지가 전송 실패처럼 읽힌다 (2026-09-23 에 실제로 그렇게 읽었다).
check_manifest() {  # 매니페스트 경로, 파일명 열 번호, 해시 열 번호, 기준 디렉터리
  local m="$1" fcol="$2" hcol="$3" base="$4"
  [ -f "$m" ] || { bad "$m 없음"; return; }
  local n=0 badn=0 f want got p
  while read -r line; do
    case "$line" in ''|\#*) continue ;; esac
    f=$(echo "$line" | awk -v c="$fcol" '{print $c}')
    want=$(echo "$line" | awk -v c="$hcol" '{print $c}')
    # 8B 는 파이에 보내지 않는다 (계획서 §4.1 — 속도가 실용 범위 밖).
    case "$f" in *8B*) continue ;; esac
    p="$base/$f"
    [ -f "$p" ] || { bad "$f 파일 없음"; badn=$((badn+1)); continue; }
    got=$(sha256sum "$p" | cut -d' ' -f1)
    n=$((n+1)); [ "$got" = "$want" ] || { bad "$f 해시 불일치"; badn=$((badn+1)); }
  done < "$m"
  [ "$badn" = 0 ] && ok "$(basename $m): $n 파일 일치"
}
check_manifest models/qwen3/MANIFEST.txt   4 5 models/qwen3
check_manifest models/RETRIEVAL_MANIFEST.txt 3 4 models

echo "== 3. 인덱스"
for ds in scifact fiqa nfcorpus; do
  i="data/indexes/$ds/faiss.index"; c="data/indexes/$ds/chunks.jsonl"
  [ -f "$i" ] && [ -f "$c" ] && ok "$ds ($(wc -l < $c) 청크)" || bad "$ds 인덱스 없음"
done

echo "== 4. 스모크 (SciFact 2문항, 검색 전용)"
out=$(mktemp); ./build/rag_query --model_config configs/model_qwen3_4b.yaml \
  --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
  --dataset scifact --split test --questions data/beir/scifact/queries.jsonl \
  --qrels data/beir/scifact/qrels/test.tsv --corpus data/beir/scifact_corpus/corpus.jsonl \
  --output_jsonl "$out" --advanced rerank --limit 2 --retrieval_only >/dev/null 2>&1
[ "$(wc -l < "$out" 2>/dev/null)" = 2 ] && ok "rerank 2행" || bad "rerank 스모크 실패"
rm -f "$out" "$out".*

echo "== 5. 검색 결과가 PC 와 같은가"
# PC 의 none run 첫 3문항과 대조. 다르면 인덱스나 임베더가 다른 것이다.
out=$(mktemp); ./build/rag_query --model_config configs/model_qwen3_4b.yaml \
  --retrieval_config configs/retrieval_scifact_bge_rerank.yaml \
  --dataset scifact --split test --questions data/beir/scifact/queries.jsonl \
  --qrels data/beir/scifact/qrels/test.tsv --corpus data/beir/scifact_corpus/corpus.jsonl \
  --output_jsonl "$out" --advanced none --limit 3 --retrieval_only >/dev/null 2>&1
if [ -f reports/retrieval-pc/scifact_none.jsonl ]; then
  python3 - "$out" <<'PY'
import json, sys
pi = {json.loads(l)["sample_id"]: json.loads(l)["retrieved_doc_ids"] for l in open(sys.argv[1])}
pc = {json.loads(l)["sample_id"]: json.loads(l)["retrieved_doc_ids"] for l in open("reports/retrieval-pc/scifact_none.jsonl")}
same = sum(1 for k in pi if pc.get(k) == pi[k])
print(("  \033[32m✓\033[0m " if same == len(pi) else "  \033[31m✗\033[0m ") + f"PC 와 상위 3개 문서 일치 {same}/{len(pi)}")
sys.exit(0 if same == len(pi) else 1)
PY
  [ $? = 0 ] || fail=1
else
  echo "  - PC 기준 파일 없음 — provision_pi.sh 의 assets 단계가 보낸다. 건너뜀"
fi
rm -f "$out" "$out".*

echo "== 6. 저장장치"
df -h / | tail -1 | awk '{print "  여유 " $4 " / " $2}'
t=$(cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null); [ -n "$t" ] && echo "  온도 $((t/1000))°C"
thr=$(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)
[ "$thr" = "0x0" ] && ok "전원 정상 ($thr)" || bad "전압/발열 스로틀 ($thr) — SD 손상 원인이 된다"

echo
[ "$fail" = 0 ] && echo -e "\033[32m전부 통과\033[0m" || { echo -e "\033[31m실패 있음 — 위 ✗ 확인\033[0m"; exit 1; }
