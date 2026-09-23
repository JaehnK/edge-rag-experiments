#!/usr/bin/env bash
# 라즈베리파이를 맨 OS 에서 실험 가능한 상태까지 세운다. PC 에서 실행한다.
#
#   scripts/provision_pi.sh              # 전부
#   STEP=deps scripts/provision_pi.sh    # 한 단계만 (deps|src|third_party|assets|build|verify)
#   PI=edge scripts/provision_pi.sh      # ssh 대상 (기본 edge)
#
# 왜 이 스크립트가 있는가. 2026-09-17 에 SD 카드가 죽으면서 환경이 통째로
# 사라졌는데, 그때까지 파이 구축 절차가 어디에도 적혀 있지 않았다. build_pi.sh
# 는 sysroot 가 이미 있다고 가정하고, 그 sysroot 를 어떻게 만들었는지는 아무도
# 몰랐다. 계획서 §10.1 이 저장장치 손상을 구조적 위험이라고 적어 두었으니
# 복구 절차도 코드로 있어야 한다.
#
# 지난번과 달라진 점: Debian 13(trixie) apt 에 faiss·yaml-cpp·sentencepiece·
# cmake 가 전부 있다. 손으로 .deb 를 풀어 만든 sysroot 가 필요 없고, 그 sysroot
# 때문에 났던 빌드 실패 네 건도 함께 사라진다.
set -euo pipefail

PI="${PI:-edge}"
STEP="${STEP:-all}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE_DIR="${REMOTE_DIR:-edge-rag-experiments}"

say() { printf '\n\033[1m[%s] %s\033[0m\n' "$(date +%H:%M)" "$*"; }
on_pi() { ssh -o ConnectTimeout=10 "${PI}" "$@"; }
want() { [ "${STEP}" = all ] || [ "${STEP}" = "$1" ]; }

on_pi 'echo "[ok] 접속: $(uname -srm), $(sed -n "s/^PRETTY_NAME=//p" /etc/os-release)"'

# ── 1. 시스템 패키지 ──────────────────────────────────────────────
# libfaiss-dev 가 cmake 설정 파일을 깔아 주므로 find_package(faiss CONFIG) 가
# 그대로 통한다. OpenMP 는 GCC 에 딸려 오지만 libgomp1-dev 가 없으면 링크에서
# 터지므로 명시한다 (지난번 clang 에서 OpenMP 를 못 찾은 실패의 재발 방지).
if want deps; then
  say "1/6 시스템 패키지"
  on_pi 'sudo apt-get update -qq && sudo apt-get install -y -qq \
    build-essential cmake pkg-config git curl rsync unzip \
    libfaiss-dev libyaml-cpp-dev libopenblas-dev libsentencepiece-dev \
    nlohmann-json3-dev python3-venv python3-pip \
    && echo "[ok] 설치 완료" && cmake --version | head -1'
fi

# ── 2. 소스 ───────────────────────────────────────────────────────
# 빌드 산출물·모델·데이터는 빼고 소스만. 모델과 데이터는 4단계에서 해시와 함께
# 따로 보낸다 — 크고, 손상 여부를 대조해야 하는 것들이라서.
if want src; then
  say "2/6 소스 동기화"
  on_pi "mkdir -p ~/${REMOTE_DIR}"
  rsync -az --delete \
    --exclude build --exclude 'build.*' --exclude .cache --exclude .git \
    --exclude data --exclude models --exclude third_party --exclude reports \
    --exclude experiment --exclude Prompt --exclude '*.jsonl' \
    "${ROOT_DIR}/" "${PI}:~/${REMOTE_DIR}/"
  on_pi "cd ~/${REMOTE_DIR} && echo '[ok] 소스 $(find . -name '*.cpp' | wc -l) 파일'"
fi

# ── 3. third_party (llama.cpp, onnxruntime) ───────────────────────
# setup_third_party.sh 가 uname -m 으로 아키텍처를 고르므로 파이에서 그대로
# 돌리면 aarch64 아카이브를 받는다. sentencepiece 는 apt 것을 쓰므로 그 단계는
# 건너뛴다 — 소스 빌드가 파이에서 20분 넘게 걸린다.
if want third_party; then
  say "3/6 third_party (llama.cpp 빌드 포함, 10~20분)"
  on_pi "cd ~/${REMOTE_DIR} && SKIP_SENTENCEPIECE=1 bash scripts/setup_third_party.sh 2>&1 | tail -3"
  # setup_third_party.sh 는 llama.cpp 를 클론만 한다. 빌드는 별도 스크립트이고,
  # 그걸 안 돌리면 libllama.so 가 없어 다음 단계가 "의존성 없음"으로 죽는다.
  # 파이 4코어에서 -j4 는 메모리 압박으로 오히려 느려지므로 JOBS 를 3 으로.
  on_pi "cd ~/${REMOTE_DIR} && nproc_override=3 bash -c 'nproc() { echo 3; }; export -f nproc; bash scripts/rebuild_llama.sh' 2>&1 | tail -3"
fi

# ── 4. 모델·데이터·인덱스 ─────────────────────────────────────────
# 인덱스는 파이에서 다시 만들면 SciFact 만 3~4시간이고, PC 인덱스로 검색한
# 결과가 파이와 300/300 같다는 것이 실측돼 있다(계획서 §9.5). 그래서 PC 것을
# 보내고 해시로 대조한다.
if want assets; then
  say "4/6 모델·데이터·인덱스 (약 5GB, 10~20분)"
  # rsync 는 목적지의 마지막 한 단계만 만든다. data/beir 처럼 두 단계가 비어
  # 있으면 "error in file IO (code 11)" 로 죽는데, 그 메시지는 디스크 오류처럼
  # 읽힌다. 먼저 만들어 둔다.
  on_pi "mkdir -p ~/${REMOTE_DIR}/data/beir ~/${REMOTE_DIR}/data/indexes ~/${REMOTE_DIR}/reports"
  # 8B 는 파이에서 속도가 실용 범위 밖이라 안 보낸다(계획서 §4.1). 5GB 를
  # 아끼고, 파이에 없는 모델을 매니페스트가 찾지 않게 MANIFEST 도 거른다.
  rsync -az --info=progress2 --exclude 'Qwen3-8B-*' --exclude gemma \
    "${ROOT_DIR}/models/" "${PI}:~/${REMOTE_DIR}/models/" 2>&1 | tail -1
  for d in data/beir data/indexes; do
    rsync -az --info=stats1 "${ROOT_DIR}/${d}/" "${PI}:~/${REMOTE_DIR}/${d}/" 2>&1 | grep -E "transferred|speedup"
  done
  # verify_pi.sh 5단계가 파이 검색 결과를 PC 기준과 대조한다. 그 기준 파일
  # 하나만 보낸다 — reports/ 전체는 수십 MB 이고 파이에서 쓸 일이 없다.
  if [ -f "${ROOT_DIR}/reports/retrieval-pc/scifact_none.jsonl" ]; then
    on_pi "mkdir -p ~/${REMOTE_DIR}/reports/retrieval-pc"
    rsync -az "${ROOT_DIR}/reports/retrieval-pc/scifact_none.jsonl" \
      "${PI}:~/${REMOTE_DIR}/reports/retrieval-pc/"
  fi
fi

# ── 5. 빌드 ───────────────────────────────────────────────────────
# CMAKE_BUILD_TYPE=Release 는 필수다. 없이 빌드하면 libfaiss.a 의 아카이브
# 멤버끼리 심볼을 못 찾는다 (2026-09-14 실패 4번).
if want build; then
  say "5/6 빌드 (10~15분)"
  on_pi "cd ~/${REMOTE_DIR} && bash scripts/build_pi.sh 2>&1 | tail -8"
fi

# ── 6. 검증 ───────────────────────────────────────────────────────
# 해시 대조가 먼저다. 손상된 GGUF 는 정상적으로 로드되고 그럴듯한 답도 내므로
# (§10.1), 스모크 테스트가 통과해도 파일이 멀쩡하다는 뜻이 아니다.
if want verify; then
  say "6/6 검증"
  on_pi "cd ~/${REMOTE_DIR} && bash scripts/verify_pi.sh"
fi

say "완료. 다음: ssh ${PI} 'cd ~/${REMOTE_DIR} && bash scripts/run_phase2_pi.sh'"
