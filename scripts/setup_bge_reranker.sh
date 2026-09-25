#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${BGE_RERANKER_DIR:-${ROOT_DIR}/models/bge-reranker-base-onnx}"
MODEL_REPO="${BGE_RERANKER_ONNX_REPO:-onnx-community/bge-reranker-base-ONNX}"
TOKENIZER_REPO="${BGE_RERANKER_TOKENIZER_REPO:-BAAI/bge-reranker-base}"
# fp32 원본이다. 2026-09-25 까지 기본값이 onnx/model_q4.onnx(트랜스포머 선형층
# 72개가 4비트)였고 문서에는 fp32 로 적혀 있었다. q4 는 파이토치 원본과 점수가
# 최대 0.9 어긋나 상위 3개의 순서를 절반 가까이 바꾼다 — 순서가 4B 의 답을
# 바꾸는 이 연구에서는 측정 대상 자체가 달라진다. PC 에서는 fp32 가 오히려
# 3배 빠르다(4비트 역양자화 비용). 양자화본을 쓰려면 값을 명시해서 넘길 것.
MODEL_FILE="${BGE_RERANKER_ONNX_FILE:-onnx/model.onnx}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[fail] missing command: $1"
    exit 1
  fi
}

download_if_missing() {
  local url="$1"
  local path="$2"
  if [ -s "${path}" ]; then
    echo "[skip] ${path}"
    return
  fi
  echo "[download] ${url}"
  curl -fL "${url}" -o "${path}"
}

need_cmd curl
mkdir -p "${OUT_DIR}"

download_if_missing \
  "https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}" \
  "${OUT_DIR}/model.onnx"

download_if_missing \
  "https://huggingface.co/${TOKENIZER_REPO}/resolve/main/sentencepiece.bpe.model" \
  "${OUT_DIR}/sentencepiece.bpe.model"

download_if_missing \
  "https://huggingface.co/${MODEL_REPO}/resolve/main/config.json" \
  "${OUT_DIR}/config.json"

echo "[done] BGE reranker artifacts: ${OUT_DIR}"
echo "[config] model_path: ${OUT_DIR}/model.onnx"
echo "[config] sentencepiece_model_path: ${OUT_DIR}/sentencepiece.bpe.model"
