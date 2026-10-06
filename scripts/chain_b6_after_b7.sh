#!/usr/bin/env bash
# PC 에서 실행 — 파이의 B7(리랭커 제목 재측정)이 끝나면 B6(LLMLingua-2) 를 이어서 건다.
#
#   setsid nohup bash scripts/chain_b6_after_b7.sh > /tmp/chain_b6.log 2>&1 &
#
# 파이는 PC 로 접근하지 못하므로(당겨오기 구조) 모델 전송과 실행을 PC 가 맡는다. B7 이 도는
# 동안 700MB 를 보내면 파이 CPU 를 나눠 써서 B7 의 비용 측정이 흔들리므로 끝난 뒤에 보낸다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PI=edge
R=edge-rag-experiments
log() { echo "[$(date '+%m/%d %H:%M')] $*"; }
on_pi() { ssh -o ConnectTimeout=10 -n "$PI" "$@"; }

log "B7 종료 대기"
until on_pi "grep -q ALL_DONE ~/$R/reports/rerank-title-pi/STATUS.txt" 2>/dev/null; do sleep 600; done
log "B7 종료 확인 — 결과 회수"
mkdir -p reports/rerank-title-pi
rsync -a "$PI:$R/reports/rerank-title-pi/" reports/rerank-title-pi/ && log "B7 결과 회수 완료"

log "B6 준비 — 압축기 모델·설정·스크립트 전송"
M=models/llmlingua-2-bert-base-multilingual-cased-meetingbank
on_pi "mkdir -p ~/$R/$M"
rsync -a "$M/model.onnx" "$M/tokenizer.json" "$M/cl100k_base.tiktoken" "$M/config.json" "$PI:$R/$M/" || { log "모델 전송 실패"; exit 1; }
rsync -a models/RETRIEVAL_MANIFEST.txt "$PI:$R/models/"
rsync -a configs/retrieval_scifact_bge_rerank.yaml configs/retrieval_fiqa_bge_rerank.yaml "$PI:$R/configs/"
rsync -a scripts/run_llmlingua2_pi.sh "$PI:$R/scripts/"
bad=$(on_pi "cd ~/$R && bash scripts/verify_pi.sh 2>&1 | grep -c '✗'")
log "파이 해시 대조 실패 항목: $bad"
[ "$bad" = "0" ] || { log "해시 불일치 — B6 를 걸지 않는다"; exit 1; }

on_pi "cd ~/$R && setsid nohup bash scripts/run_llmlingua2_pi.sh > /tmp/llmlingua2.log 2>&1 < /dev/null & disown; exit 0"
sleep 5
log "B6 시작: $(on_pi 'tail -n 1 /tmp/llmlingua2.log')"
