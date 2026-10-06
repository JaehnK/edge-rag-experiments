# 보관 문서

논문 본문에는 직접 쓰지 않는 문서다. 지난 판단의 기록, PC 예행, 대체된 측정, 구현 계획을 남겨 둔다.
논문용 문서는 `../paper/`, 저장소 사용법(설치·입출력·형상관리)은 `../` 바로 아래에 있다.

| 문서 | 왜 보관인가 |
|---|---|
| `primer.md` | 입문 설명서. 용어 확인용 |
| `measurement_plan.md` | 2026-08-03 측정 계획. 현재 설계는 `../paper/experiment_design.md` |
| `generation_quality_2026-08-02.md` | 첫 본 실험 중단 기록 (gemma-3-270m) |
| `gate_results_2026-09-14.md` | 무맥락/정답근거 게이트 PC 측정. 파이 값은 `../paper/phase2_pi_results.md` |
| `retrieval_baseline_2026-09-15.md` | 검색 층위 기준선. 리랭커 q4 시절 값이라 대체됨 |
| `pc_results_2026-09-22.md` | 파이 고장 중 PC 측정. 파이 값으로 대체됨 |
| `gemma4_pc_prerun.md` | Gemma 4 PC 예행. 보고값은 파이 |
| `phase2_progress.md` | 파이 run 진행 상황 자동 기록 (`scripts/watch_phase2.sh`, git 미추적) |
| `report_bundle.md` | 2026-10-06 문서 묶음 스냅숏. 이후 수정은 원본 문서에만 반영 |
| `ADVANCED_RAG_IMPLEMENTATION_PLAN.md`, `ADVANCED_RAG_IMPLEMENTATION_TRACE.md` | 기법 구현 계획·추적 (구현 당시 기록) |
| `naive_record/` | 초기 naive RAG 예측·RAGAS 점수 (2026-05) |
