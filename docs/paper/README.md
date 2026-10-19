# 논문 작성용 문서

논문(`edge_rag_paper/draft_ko`)을 쓸 때 보는 문서만 모았다. 실험은 2026-10-06 에 동결했고,
여기 숫자가 보고값이다(라즈베리파이 5 측정). 지난 기록·예행·운영 문서는 `../archive/`.

## 먼저 읽을 것

| 문서 | 내용 |
|---|---|
| `results_summary.md` | **결과 종합.** 결론, 표, 정정 이력, 다음 단계. 논문 결과 절의 뼈대 |
| `experiment_design.md` | **설계만.** 본 설계(A)와 확인 실험 B1~B7, 판정 규칙 |
| `ci_tables.md` | 신뢰구간·검출 한계 표 (자동 생성: `scripts/ci_report.py`) |
| `b2_preregistration.md` | B2 검색기 교체 사전 등록 (10/18 동결 해제) — 예측 모형과 판정 규칙 |
| `b2_results.md` | B2 결과 — 임베더 교체 +7.4%p, 예측 P1 반증·P2 적중, 질문 A |

## 논문 절별로

| 절 | 문서 |
|---|---|
| 서론·관련 연구 | `related_work.md` (선행 연구와 우리가 채우는 빈틈) |
| 연구 설계 | `experiment_design.md`, `research_proposal.md`(v6 — 설계 이유, 사전 등록 대 사후, 변경 이력), `fiqa_answer_plan.md`(FiQA 채점 규칙, 결과 전 고정) |
| 실험 환경·구현 | `implementation_fidelity.md`(원 논문 대조, LLMLingua-2 599/600), `phase2_pi_results.md`(기기·비용) |
| 결과 — SciFact | `results_summary.md`, `phase2_pi_results.md`, `ci_tables.md` |
| 결과 — FiQA | `fiqa_answer_results.md`, `ci_tables.md` |
| 결과 — 확인 실험 | `gold_position_results.md`(B1 정답 위치), `reranker_sanity_results.md`(B5 리랭커 점검, 제목 누락), `b2_results.md`(B2 검색기 교체) |
| 타당성·한계 | `judge_retest_results.md`(심판 재채점 ICC 0.95), `reranker_sanity_results.md`, `implementation_fidelity.md` |
| 투고 | `venue_lineup.md` (투고 후보와 조건) |
