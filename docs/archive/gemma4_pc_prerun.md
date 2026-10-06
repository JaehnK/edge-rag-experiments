# Gemma 4 E2B — SciFact 7조건 PC 예행 (2026-09-28)

두 번째 모델 계열. **예행이다 — 보고 값은 파이 본 run**(`scripts/run_phase2_gemma4_pi.sh`,
FiQA 뒤 자동 시작). 원본 `reports/phase2-pc-gemma4-e2b/`, 집계 `scripts/phase2_report.py --decidable`.

설정: Gemma 4 E2B Q4_K_M(unsloth, 전체 5.1B·유효 2B), llama.cpp 4da6337, `build-gemma4/rag_query`,
RTX 3060. 검색·프롬프트·샘플링·후보 풀·fp32 리랭커는 Qwen 본 run 과 같다.

## 판정가능 188 — 두 모델 나란히

```
                    Qwen3-4B 파이(보고값)      Gemma4-E2B PC(예행)       판정 일치?
none 정확도          69.1%                     67.0%
오라클+잡음          +5.9%p  p=.003            +7.4%p  p<.001            ✓ 양성 대조 성립
Re-ranking (fp32)   +5.9%p  p=.043            +7.4%p  p=.016            ✓ 효과
Contextual Compr.   −8.0%p  p=.036            −9.0%p  p=.002            ✓ 역효과
Query Rewriting     +1.6%p  p=.61             +3.2%p  p=.21             ✓ 검출 한계 이하
HyDE                +6.9%p  p=.011            +4.3%p  p=.13             ✗ 효과 → 검출 한계 이하
MMR                 −2.1%p  p=.56             −6.4%p  p=.050            △ 경계 (역효과 쪽)
```

JSON 형식 준수 186~188/188. PC 초/질의: none 1.0 · rerank 3.1 · CC 3.1 · HyDE 53.8.

## 읽기

- **Re-ranking 효과와 CC 역효과가 계열을 넘어 재현된다.** 두 기법은 생성 모델에
  기대지 않거나(Re-ranking — 크로스인코더), 생성 모델에 전적으로 기대는(CC —
  발췌를 모델이 한다) 양 끝이다.
- **HyDE 는 모델을 탄다.** Gemma E2B 에서는 검색 hit@3 가 오히려 −0.5%p(Qwen +3.7%p)
  이고, 답변 효과도 유의하지 않다. 가상 문서가 "Here are a few options for a
  scientific paper passage…" 같은 잡담으로 시작한다 — 같은 프롬프트를 두 모델이
  다르게 따른다. 가상 문서의 질이 곧 검색 질의의 질이라는 순환 의존(계획서 §2.1
  읽는 틀)이 그대로 드러난 사례다.
- **MMR 은 Gemma 에서 더 나쁘다**(p=.0501, 기준 바로 밖). 검색 층위 −6.4%p 는
  두 모델이 같다 — 검색 결과는 생성 모델과 무관하므로 당연하다. 차이는 같은
  컨텍스트 손실을 약한 모델이 더 못 견딘다는 데서 온다.
- E2B 는 계산량 2B 급이라 이 차이에 계열과 역량이 섞여 있다(`configs/model_gemma4_e2b.yaml` 주석).

## 엔진 버전 대조

새 llama.cpp(4da6337)로 Qwen3-4B none 을 다시 돌려 옛 빌드(f5ddcd1)와 비교했다
(`reports/engine-check-pc/`): 판정 297/300 동일, 정답 뒤집힘 3문항(p=.25), 검색
300/300 동일. 같은 옛 빌드의 PC↔파이 차이(판정 292/300, 뒤집힘 6)보다 작다.
