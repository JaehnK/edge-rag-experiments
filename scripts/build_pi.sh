#!/usr/bin/env bash
# 라즈베리파이(aarch64) 빌드. 파이에서 실행한다.
#
# 의존성은 전부 시스템 패키지다 — Debian 13(trixie) apt 에 faiss·yaml-cpp·
# sentencepiece·cmake 가 있다. scripts/provision_pi.sh 가 깔아 준다.
#
# 2026-09-22 이전에는 .deb 를 손으로 풀어 만든 sysroot 를 썼고, 그 때문에
# 빌드가 네 번 실패했다(cmake 가 PATH 에 없음, clang 에서 OpenMP 못 찾음,
# CMAKE_PREFIX_PATH 에 sysroot cmake 경로 필요, Release 없이 빌드하면 faiss
# 링크 깨짐). SD 카드가 죽어 환경을 다시 세우면서 시스템 패키지로 옮겼고,
# 그 네 가지 중 셋이 사라졌다. 남은 하나가 아래 Release 다.
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
JOBS="${JOBS:-3}"   # 4 코어에서 4 를 주면 메모리 압박으로 느려진다

ONNX_ROOT="${ROOT_DIR}/third_party/onnxruntime-linux-aarch64-1.24.3"
[ -d "$ONNX_ROOT" ] || { echo "[build_pi] onnxruntime(aarch64) 없음: $ONNX_ROOT" >&2
                         echo "           scripts/setup_third_party.sh 를 먼저 돌릴 것" >&2; exit 1; }
[ -f "${ROOT_DIR}/third_party/llama.cpp/build/bin/libllama.so" ] || \
[ -f "${ROOT_DIR}/third_party/llama.cpp/build/src/libllama.so" ] || {
  echo "[build_pi] llama.cpp 빌드 없음 — scripts/setup_third_party.sh 를 먼저 돌릴 것" >&2; exit 1; }

echo "[build_pi] ONNX_ROOT=${ONNX_ROOT}"
echo "[build_pi] jobs=${JOBS}"

# CMAKE_BUILD_TYPE 은 반드시 준다. 최적화 없이 빌드하면 libfaiss.a 의 아카이브
# 멤버끼리 심볼을 못 찾아 링크가 깨진다.
cmake -S "${ROOT_DIR}" -B "${ROOT_DIR}/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DONNXRUNTIME_ROOT="${ONNX_ROOT}" \
  -DBUILD_RAG_TESTS=ON

cmake --build "${ROOT_DIR}/build" -j"${JOBS}"

echo "[build_pi] 완료: ${ROOT_DIR}/build/rag_query"
echo "[build_pi] 실행 전 'source scripts/activate_env.sh' 로 LD_LIBRARY_PATH 를 잡을 것"
echo "[build_pi] 확인: bash scripts/verify_pi.sh"
