# 선행 연구 정리 (2026-09-26 조사)

관련 연구 절 초안용. 우리 위치: **5개 Advanced RAG 기법을 개별 ablation, 실제 엣지 기기(파이 5) 실측, 4B 생성 모델, BEIR 정답 라벨, 짝지은 검정.**

## 가장 가까운 선행 연구

| 논문 | 한 것 | 우리와의 관계 |
|---|---|---|
| **Wang et al., Searching for Best Practices in RAG** (EMNLP 2024, arXiv 2407.01219) | HyDE·질의 재작성·분해, 리랭커(monoT5 등), 압축(Recomp, LongLLMLingua) 을 단계별로 비교. 생성은 Llama2-7B. HyDE 50.87 mAP(7.2s) vs 재작성 44.56(7.8s), 하이브리드 47.14(3.2s). 최고 조합은 HyDE+monoT5+Recomp | **기법 단위 비교의 직접 선행.** 서버 GPU·7B·검색 지표 위주, 기기 비용 없음. 우리는 엣지 실기기·답변 층위·짝지은 검정 |
| **MiniRAG** (Fan et al., arXiv 2501.06713, ACL 2026) | SLM(1.5B~4B)으로 바꾸면 LightRAG 56.9→35.4%, GraphRAG 동작 불가, NaiveRAG 는 버팀 | **"LLM 의존 구조는 SLM 에서 무너진다"의 선행 근거.** 시스템 단위 비교, 합성 데이터, 기기 실측·검정 없음 |
| **RoseRAG** (Findings ACL 2025, arXiv 2502.10993) | 소형 LLM 은 검색 잡음을 걸러내지 못해 오도된다 → 선호 최적화로 보강 | 우리 oracle_noisy 천장(+5.9%p)·CC 역효과 해석의 근거 |
| **EdgeRAG** (Seemakhupt et al., arXiv 2412.21023) | Jetson Orin 에서 메모리 제약 대응 인덱싱(IVF 임베딩 온디맨드 생성), BEIR | 엣지 RAG 의 **시스템(인덱스) 최적화** 계열. 기법 효과는 안 봄 → 우리와 보완 관계 |
| **Yazan et al., Impact of Quantization on RAG** (IR-RAG@SIGIR 2024, arXiv 2406.10251) | 7B/8B 를 INT4 로 양자화해도 RAG 성능 유지 | 생성 모델 Q4_K_M 사용의 정당화 근거 |

## 부분적으로 겹치는 연구 (추가 조사)

| 논문 | 한 것 | 겹침 / 차이 |
|---|---|---|
| **Sorstkins, RAG·HyDE on 1B vs 4B** (arXiv 2506.21568, 2025, 기술 보고서) | Gemma 1B/4B 로 RAG 와 HyDE 비교. HyDE 는 응답 시간 +25~40%, 개인 데이터 질의에서 환각 | **소형 모델 × HyDE 의 직접 선행.** 기법은 HyDE 하나, 표준 데이터셋·통계 검정·기기 명시 없음 |
| **ARAGOG** (Eibich et al., arXiv 2404.01037) | HyDE·LLM 리랭크·MMR·Cohere 리랭크·multi-query·sentence window 비교. HyDE·LLM 리랭크 효과, **MMR·Cohere 리랭크 효과 없음, multi-query 는 기준선보다 나쁨** | **기법 세트가 가장 비슷.** 대형 API 모델, 논문 1개 코퍼스. 우리 MMR·QR 결과와 방향 일치 |
| JOIN (Jurnal Online Informatika) — 저자원 기기 SLM 의 청킹·검색 방식 평가 | 청킹 크기·겹침·dense/sparse/hybrid 비교 | 기법이 아니라 청킹·검색기 차원 |

## 2026-10-04 추가 — 리뷰에서 지목된 연구

| 논문 | 한 것 | 우리와의 관계 |
|---|---|---|
| **Feric, Taherin, Wang, Kaeli, *From Retrieved Context to Runtime Control: Adaptive Compression for Edge-based RAG*** (arXiv 2608.19535, 2026-08) | Jetson AGX Thor, Llama·Qwen 7~8B, NQ·HotpotQA. **LLMLingua-2**(전용 압축기)로 압축 수준을 바꿔 가며 지연·에너지·품질을 잼. 생성이 지연의 약 90%·GPU 에너지의 91%. 중간 압축에서 GPU 에너지 최대 53.2% 절감에 품질 손실 미미, 강한 압축은 품질을 해침 → 고정 압축 대신 런타임 정책 제안 | **가장 가까운 엣지 RAG 압축 연구.** "생성이 비용의 대부분"은 우리 실측(검색 11ms, 생성 수십 초)과 일치. 차이: 그쪽은 **전용 압축기**, 우리는 생성 모델 자신이 발췌하는 LangChain 방식 — 리뷰어가 우리 CC 역효과를 "구현 선택 탓"으로 볼 근거. LLMLingua-2 비교 조건이 필요하다 |
| Alushi et al. | **찾지 못함** (arXiv·웹 검색, 2026-10-04) | 정확한 제목이나 링크 필요 |

## 기법 원 논문 (방법 절 인용용)

- HyDE — Gao et al., ACL 2023 (arXiv 2212.10496). 원 실험 생성기는 InstructGPT
- Query Rewriting — Ma et al., Rewrite-Retrieve-Read, EMNLP 2023 (arXiv 2305.14283). 재작성기를 RL 로 훈련, 판독기는 블랙박스 LLM
- 압축 — RECOMP (Xu et al., ICLR 2024), LongLLMLingua (Jiang et al., ACL 2024). 압축기가 훈련된 전용 모델
- 서베이 — Gao et al., RAG for LLMs survey (arXiv 2312.10997); 문맥 압축 서베이 (arXiv 2409.13385)

## 우리가 채우는 빈틈 (논문 서술용)

1. 선행 기법 비교(Wang et al.)는 서버·7B 이상이고, 기법이 쓰는 보조 LLM 이 충분히 유능하다는 전제가 깔려 있다.
2. 소형 모델 쪽(MiniRAG, RoseRAG)은 붕괴 현상을 보이지만 **어느 기법이 왜** 무너지는지 분해하지 않는다.
3. 엣지 쪽(EdgeRAG)은 인덱스·메모리를 다루지만 기법의 품질 효과는 재지 않는다.
→ 본 연구: 같은 4B 가 생성과 보조 역할을 모두 맡는 엣지 조건에서 5개 기법을 하나씩 켜고, 답변 정확도와 기기 비용을 짝지어 잰다.

## 아직 확인 못 한 것

- HyDE·압축이 소형 생성기에서 약해진다는 **정량 선행 결과**는 블로그 수준만 찾았다. 논문 근거는 추가 탐색 필요.
- MMR 을 RAG 답변 품질로 평가한 선행 연구 미확인.
