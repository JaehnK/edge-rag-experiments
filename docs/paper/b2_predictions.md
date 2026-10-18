# B2 예측 — 파이 답변 run 전에 고정 (2026-10-18)

`python3 scripts/b2_report.py predict` 출력 그대로다. 등록 문서는 `b2_preregistration.md`, 등록 커밋은
0f42c89. 이 커밋 뒤에 파이 답변 run(Qwen3-4B, none → Re-ranking → 오라클+잡음)을 건다.

검색 층위는 PC 검색 전용 run(`reports/b2-pc/`)이다. 질문 A 의 판정(§6)은 이 표에서 이미 정해진다 —
bge 의 검색 경로 상한 +2.3%p 는 5%p 미만이다.

### 모수 (MiniLM 본 실험, 판정가능 188)

- 정답 삽입 행의 답 변화 +1/0/−1 = 12/18/1 → 순 전환율 c = 0.355
- 문맥만 바뀐 행의 뒤집힘 18/160 = 0.113

### 검색 층위 (SciFact 판정가능 188)

| 임베더 | hit@3 none | hit@3 Re-ranking | recall@9 | 여지 (recall@9 − hit@3 none) | 검색 경로 상한 (여지 × c) |
|---|---|---|---|---|---|
| MiniLM | 83.5% | 88.3% | 92.0% | +8.5%p | +3.0%p |
| bge-small | 88.8% | 91.5% | 95.2% | +6.4%p | +2.3%p |

none hit@3 bge 대 MiniLM 짝지은 +17/−7, McNemar p=0.064

### 답변 층위 예측 (Δ정확도 %p, 판정가능)

| 비교 | ins / rem / pert / same | Δhit@3 | 예측 [95% 예측 구간] |
|---|---|---|---|
| (개발 데이터) MiniLM Re-ranking − none | 12 / 3 / 160 / 13 | +4.8 | **+1.7** [-3.2, +6.4] |
| **P1** bge none − MiniLM none | 17 / 7 / 150 / 14 | +5.3 | **+1.9** [-3.7, +6.9] |
| **P2** bge Re-ranking − bge none | 10 / 5 / 158 / 15 | +2.7 | **+0.9** [-4.3, +5.9] |

개발 데이터 실측: MiniLM Re-ranking − none = +4.8%p (모수를 잰 데이터와 같은 행이라 검증이 아니라 보정 확인이다)
