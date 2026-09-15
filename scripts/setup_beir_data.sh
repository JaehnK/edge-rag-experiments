#!/usr/bin/env bash
# BEIR 데이터셋을 내려받아 이 저장소의 경로 규칙에 맞춰 푼다.
#
#   data/beir/<dataset>_corpus/corpus.jsonl    ← ingest 대상
#   data/beir/<dataset>/queries.jsonl
#   data/beir/<dataset>/qrels/test.tsv
#
# 코퍼스를 별도 디렉터리로 빼는 이유는 ingest 가 디렉터리를 통째로 읽기
# 때문이다. BEIR 루트를 그대로 가리키면 queries.jsonl 까지 문서로 색인된다
# (docs/SETUP.md 의 경로 정책).
#
# 사용:
#   scripts/setup_beir_data.sh fiqa
#   scripts/setup_beir_data.sh scifact --force
#   DATASET_URL=/path/to/local.zip scripts/setup_beir_data.sh fiqa
#
# setup_scifact_data.sh / setup_nq_data.sh 와 같은 일을 하며, 그 둘은
# 데이터셋 이름만 다른 복사본이다. 새 데이터셋은 이 스크립트를 쓴다.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BEIR_BASE="https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
FORCE=0
DATASET=""

usage() {
  cat <<'USAGE'
Usage: scripts/setup_beir_data.sh <dataset> [--force]

  <dataset>   BEIR 데이터셋 이름 (fiqa, scifact, nfcorpus, trec-covid, ...)
  --force     이미 있어도 다시 내려받는다

환경 변수:
  DATASET_URL   기본 BEIR URL 대신 쓸 주소 또는 로컬 zip 경로
USAGE
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "[fail] unknown argument: $1" >&2; usage; exit 1 ;;
    *)
      if [ -n "${DATASET}" ]; then
        echo "[fail] dataset given twice: ${DATASET}, $1" >&2
        exit 1
      fi
      DATASET="$1"; shift ;;
  esac
done

if [ -z "${DATASET}" ]; then
  echo "[fail] dataset name required" >&2
  usage
  exit 1
fi

for cmd in curl python3 mktemp; do
  command -v "${cmd}" >/dev/null 2>&1 || { echo "[fail] missing command: ${cmd}" >&2; exit 1; }
done

DATASET_URL="${DATASET_URL:-${BEIR_BASE}/${DATASET}.zip}"
CORPUS_OUT="${ROOT_DIR}/data/beir/${DATASET}_corpus/corpus.jsonl"
QUERIES_OUT="${ROOT_DIR}/data/beir/${DATASET}/queries.jsonl"
QRELS_OUT="${ROOT_DIR}/data/beir/${DATASET}/qrels/test.tsv"

if [ -f "${CORPUS_OUT}" ] && [ -f "${QUERIES_OUT}" ] && [ -f "${QRELS_OUT}" ] && [ "${FORCE}" -ne 1 ]; then
  echo "[skip] ${DATASET} 이미 준비됨 (--force 로 갱신)"
  exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT
ARCHIVE_PATH="${TMP_DIR}/${DATASET}.zip"

if [ -f "${DATASET_URL}" ]; then
  echo "[copy] ${DATASET_URL}"
  cp "${DATASET_URL}" "${ARCHIVE_PATH}"
else
  echo "[download] ${DATASET_URL}"
  curl -fL --progress-bar "${DATASET_URL}" -o "${ARCHIVE_PATH}"
fi

python3 - "${ARCHIVE_PATH}" "${CORPUS_OUT}" "${QUERIES_OUT}" "${QRELS_OUT}" <<'PY'
import json
import pathlib
import shutil
import sys
import zipfile

archive_path, corpus_out, queries_out, qrels_out = sys.argv[1:5]
corpus_out, queries_out, qrels_out = map(pathlib.Path, (corpus_out, queries_out, qrels_out))


def pick(names, suffixes):
    """같은 이름이 여러 깊이에 있으면 가장 얕은 것을 고른다."""
    hits = [n for n in names if any(n.endswith(s) for s in suffixes)]
    return sorted(hits, key=len)[0] if hits else None


with zipfile.ZipFile(archive_path) as zf:
    names = zf.namelist()
    members = {
        "corpus": pick(names, ["/corpus.jsonl", "corpus.jsonl"]),
        "queries": pick(names, ["/queries.jsonl", "queries.jsonl"]),
        "qrels": pick(names, ["/qrels/test.tsv", "qrels/test.tsv", "/qrels.tsv", "qrels.tsv"]),
    }
    missing = [k for k, v in members.items() if v is None]
    if missing:
        raise SystemExit(f"[fail] 아카이브에 없음: {', '.join(missing)}")

    for key, out in (("corpus", corpus_out), ("queries", queries_out), ("qrels", qrels_out)):
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(members[key]) as src, out.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        print(f"[ok] {members[key]} -> {out}")

# 규모를 바로 찍어 둔다. 인덱스 생성 시간이 코퍼스 크기에 그대로 비례하고,
# qrels 의 등급(score) 분포는 nDCG 계산 방식에 영향을 준다 — BeirEvaluator 는
# 이진 관련도를 가정하므로 등급이 있는 데이터셋에서는 공식 값과 달라진다.
n_corpus = sum(1 for _ in corpus_out.open(encoding="utf-8"))
n_queries = sum(1 for _ in queries_out.open(encoding="utf-8"))
scores, q_ids = {}, set()
with qrels_out.open(encoding="utf-8") as fh:
    next(fh, None)
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            q_ids.add(parts[0])
            scores[parts[2]] = scores.get(parts[2], 0) + 1
print(f"[규모] 코퍼스 {n_corpus:,}  ·  queries.jsonl {n_queries:,}  ·  test 질의 {len(q_ids):,}")
print(f"[qrels] score 분포 {scores}")
PY

echo "[done] ${DATASET}"
echo "  ingest 는 data/beir/${DATASET}_corpus 를 가리킬 것 (BEIR 루트 아님)"
