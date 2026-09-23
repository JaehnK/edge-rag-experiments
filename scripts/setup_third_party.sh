#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRD_PARTY_DIR="${ROOT_DIR}/third_party"
LLAMA_DIR="${THIRD_PARTY_DIR}/llama.cpp"
LLAMA_REF="${LLAMA_REF:-f5ddcd1696ec}"
SENTENCEPIECE_DIR="${THIRD_PARTY_DIR}/sentencepiece"
SENTENCEPIECE_INSTALL_DIR="${THIRD_PARTY_DIR}/sentencepiece-install"
SENTENCEPIECE_REF="${SENTENCEPIECE_REF:-v0.2.0}"
# 파이(Debian 13)는 apt 의 libsentencepiece-dev 를 쓴다. 소스 빌드가 20분 넘게
# 걸리는데 같은 라이브러리를 얻을 뿐이다.
SKIP_SENTENCEPIECE="${SKIP_SENTENCEPIECE:-0}"

ORT_VERSION="${ORT_VERSION:-1.24.3}"
# 아키텍처마다 다른 아카이브가 다른 디렉터리 이름으로 풀린다. 파이(aarch64)에서
# x64 를 받아 두면 빌드가 "의존성 없음"처럼 실패한다.
case "$(uname -m)" in
  aarch64|arm64) ORT_ARCH="aarch64" ;;
  *)             ORT_ARCH="x64" ;;
esac
ORT_ARCHIVE="onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}.tgz"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_ARCHIVE}"
ORT_DIR="${THIRD_PARTY_DIR}/onnxruntime-linux-${ORT_ARCH}-${ORT_VERSION}"
ORT_SHA256="${ORT_SHA256:-}"

need_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "[fail] missing command: $1"
    exit 1
  fi
}

need_cmd git
need_cmd curl
need_cmd tar
need_cmd cmake

mkdir -p "${THIRD_PARTY_DIR}"

echo "[setup] third_party=${THIRD_PARTY_DIR}"

echo "[setup] llama.cpp"
if [ ! -d "${LLAMA_DIR}/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp.git "${LLAMA_DIR}"
else
  git -C "${LLAMA_DIR}" fetch --tags origin
fi

git -C "${LLAMA_DIR}" checkout "${LLAMA_REF}"

echo "[setup] onnxruntime ${ORT_VERSION}"
if [ ! -d "${ORT_DIR}" ]; then
  TMP_DIR="$(mktemp -d)"
  ORT_ARCHIVE_PATH="${TMP_DIR}/${ORT_ARCHIVE}"
  curl -fL "${ORT_URL}" -o "${ORT_ARCHIVE_PATH}"
  if [ -n "${ORT_SHA256}" ]; then
    need_cmd sha256sum
    echo "${ORT_SHA256}  ${ORT_ARCHIVE_PATH}" | sha256sum -c -
    echo "[ok] checksum verified: ${ORT_ARCHIVE}"
  else
    echo "[warn] ORT_SHA256 is empty; checksum verification skipped"
  fi
  tar -xzf "${TMP_DIR}/${ORT_ARCHIVE}" -C "${THIRD_PARTY_DIR}"
  rm -rf "${TMP_DIR}"
else
  echo "[skip] ${ORT_DIR} already exists"
fi

if [ ! -e "${ORT_DIR}/lib64" ]; then
  ln -s lib "${ORT_DIR}/lib64"
  echo "[ok] created ${ORT_DIR}/lib64 -> lib"
fi
if [ ! -e "${ORT_DIR}/include/onnxruntime" ]; then
  ln -s . "${ORT_DIR}/include/onnxruntime"
  echo "[ok] created ${ORT_DIR}/include/onnxruntime -> ."
fi

if [ "${SKIP_SENTENCEPIECE}" = 1 ]; then
  echo "[skip] sentencepiece — SKIP_SENTENCEPIECE=1 (시스템 패키지를 쓴다)"
  echo "[done] third_party setup complete"
  exit 0
fi

echo "[setup] sentencepiece ${SENTENCEPIECE_REF}"
if [ ! -d "${SENTENCEPIECE_DIR}/.git" ]; then
  git clone https://github.com/google/sentencepiece.git "${SENTENCEPIECE_DIR}"
else
  git -C "${SENTENCEPIECE_DIR}" fetch --tags origin
fi

git -C "${SENTENCEPIECE_DIR}" checkout "${SENTENCEPIECE_REF}"
cmake -S "${SENTENCEPIECE_DIR}" -B "${SENTENCEPIECE_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${SENTENCEPIECE_INSTALL_DIR}" \
  -DSPM_ENABLE_SHARED=ON \
  -DSPM_BUILD_TEST=OFF
cmake --build "${SENTENCEPIECE_DIR}/build" -j
cmake --install "${SENTENCEPIECE_DIR}/build"

echo "[done] third_party setup complete"
echo "[next] run: scripts/rebuild_llama.sh"
