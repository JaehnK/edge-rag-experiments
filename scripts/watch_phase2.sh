#!/usr/bin/env bash
# 파이의 Phase 2 결과를 주기적으로 당겨오고 진행 보고서를 갱신한다. PC 에서 실행.
#
#   nohup bash scripts/watch_phase2.sh > /tmp/watch.log 2>&1 &
#
# 파이에서 PC 로 밀지 않고 PC 가 당긴다. 파이에 PC 접근 권한을 주면 손상된
# 파이가 PC 결과까지 건드릴 수 있고, 2026-09 에 그 파이가 두 번 죽었다.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PI="${PI:-edge}"
OUT=reports/phase2-pi
DOC=docs/archive/phase2_progress.md
GATE=reports/gate-pc/qwen3-0.6b.closed_book.jsonl
INTERVAL="${INTERVAL:-600}"
mkdir -p "$OUT"

while true; do
  rsync -az --timeout=120 "${PI}:~/edge-rag-experiments/${OUT}/" "${OUT}/" 2>/dev/null || true
  done_n=$(ls "$OUT"/scifact_*.jsonl 2>/dev/null | wc -l)

  {
    echo "# Phase 2 진행 (파이, SciFact 7조건 × 300)"
    echo
    echo "갱신 $(date '+%m/%d %H:%M') · 완료 ${done_n}/7 · 원본 \`${OUT}/\`"
    echo
    echo '```'
    ssh -o ConnectTimeout=10 "$PI" "cat ~/edge-rag-experiments/${OUT}/STATUS.txt 2>/dev/null" 2>/dev/null || echo "(상태 파일 없음)"
    echo '```'
    echo
    if [ "$done_n" -ge 2 ]; then
      echo "## 현재까지 (판정가능 188)"
      echo '```'
      python3 scripts/phase2_report.py --dir "$OUT" --gate "$GATE" \
        --gate-summary-dir reports/gate-pc --decidable 2>&1 || echo "(집계 실패 — 조건이 더 필요)"
      echo '```'
      echo
      echo "## 전체 300"
      echo '```'
      python3 scripts/phase2_report.py --dir "$OUT" --gate "$GATE" \
        --gate-summary-dir reports/gate-pc 2>&1 || true
      echo '```'
    else
      echo "조건 2개 이상 끝나야 비교표가 나온다."
    fi
    echo
    echo "## 파이 상태"
    echo '```'
    ssh -o ConnectTimeout=10 "$PI" 'uptime | sed "s/.*load/load/"; echo "온도 $(( $(cat /sys/class/thermal/thermal_zone0/temp) / 1000 ))°C"; echo "스로틀 $(vcgencmd get_throttled 2>/dev/null | cut -d= -f2)"; df -h / | tail -1 | awk "{print \"디스크 여유 \" \$4}"' 2>/dev/null || echo "(파이 응답 없음)"
    echo '```'
  } > "$DOC"

  if [ "$done_n" -ge 7 ]; then echo "[watch] 7조건 완료 — 감시 종료"; break; fi
  sleep "$INTERVAL"
done
