# 투고 후보 라인업 (2026-09-28 조사)

조건: 게재료 0원 또는 20만 원 미만(독립 연구, 지원금 없음). 위에서부터 순서대로 시도한다.
수치는 조사 시점 기준이며, **투고 직전에 각 저널 사이트에서 다시 확인한다.**

| 순서 | 곳 | 비용 | 등급·지표 | 범위 적합 | 비고 |
|---|---|---|---|---|---|
| 1 | **TMLR** | 0원 (다이아몬드 OA) | IF 없음, SCIE 아님(확인 필요). ML 커뮤니티 평판 높음. 수락률 약 50% | ★★★ "새로움"보다 "주장이 증거로 뒷받침되는가" 로 심사 | 결정까지 중앙 76~91일. OpenReview 공개 → 선점 효과 |
| 2 | **Information Processing & Management** (Elsevier) | 0원 — **구독 경로 선택 시** (OA 선택 시 $3,220) | IF 6.9, JCR Q1 | ★★★ 검색·RAG | 투고할 때 OA 를 고르지 말 것 |
| 3 | **Journal of Systems Architecture** (Elsevier) | 0원 — 구독 경로 | CiteScore 7.2, SJR Q2 | ★☆☆ 시스템 기여(설계·최적화)를 기대 | 정확도 ablation 위주면 범위 밖 판정 위험. 비용 특성화를 주 기여로 다시 짜야 한다 |
| 4 | ~~Future Generation Computer Systems~~ | | | ✗ 분산·클라우드 시스템 제안 논문 위주 | 우리 주제와 거리가 멀어 제외 (2026-09-28 재검토) |
| 5 | ~~IEEE Internet of Things Journal~~ | 8쪽 초과 시 쪽당 $175 | IF 8.9 | ✗ IoT 요소가 없다 | 제외 (2026-09-28 재검토) |
| 5' | **ETRI Journal** (Wiley, 한국전자통신연구원) | 0원 (다이아몬드 OA, 처리비 없음) | SCIE, IF 2.0 (2025), Q3, CiteScore 5.1 | ★★☆ 정보·통신·전자, 고성능 컴퓨팅 — **엣지 컴퓨팅 쪽으로 틀을 잡아야** 맞음 | 연 87편. 국내 인지도 높음. SCIE 실적이 목표면 무료로 갈 수 있는 가장 현실적인 곳 (2026-10-03 추가) |
| 6 | **NEJLT** (Northern European Journal of Language Technology) | 0원 (다이아몬드 OA) | NLP 학회 계열, 중간 문턱 | ★★☆ NLP 실증 연구 | 투고 전 범위·색인 확인 |
| 7 | **JCS&T** (Journal of Computer Science and Technology, 아르헨티나 UNLP) | 0원 (다이아몬드 OA) | Scopus, ESCI | ★★☆ 컴퓨터공학 전반 | 문턱 낮음, 인지도 낮음. 최후의 안전망 |

## 제외

- **Big Data Mining and Analytics** — 무료지만 범위("대규모 데이터 마이닝") 밖, desk reject 위험.
- **IEEE Access** (APC 약 $1,995), **MDPI 계열** (200만 원 이상) — 예산 초과.
- **JCST (Springer, 중국 CAS)** — 이름이 7번(JCS&T)과 비슷하니 혼동 주의.

## 프리프린트

- arXiv 는 보증인 없음 → **TechRxiv**(IEEE, 무료·보증 불필요) + 데이터·코드는 **Zenodo**(DOI).
- TMLR 은 투고 즉시 OpenReview 에 공개되므로 그 자체로 날짜가 남는다.

## 전략

1. TMLR 투고. 떨어지면 심사평 반영.
2. 국내 실적(SCIE)이 필요하면 IP&M(Q1, 구독 경로) → ETRI Journal(Q3, 다이아몬드) 순.
3. 엣지 시스템 쪽으로 틀을 바꿀 경우에만 JSA.
4. 빨리 한 편이 필요하면 NEJLT → JCS&T.

## 통과에 필요한 보강 (TMLR 기준)

- FiQA 답변 층위 재현 (진행 중, 파이)
- 두 번째 모델 계열 — Gemma 4 E2B (PC 예행 진행 중, 파이 본 run 예약)
- 구현 충실도 표, 다중 비교(Holm) 열, 한계 절
