#!/usr/bin/env python3
"""점추정을 범위추정으로 — 모든 비교의 95% 신뢰구간과 검출 한계 (experiment_design.md B4).

    ../edge_rag_server/.venv/bin/python scripts/ci_report.py > docs/paper/ci_tables.md

새 측정은 없다. 본 실험·정답 위치 실험의 파이 결과를 그대로 읽는다.

- SciFact 정확도·hit@3 차이: 짝지은 비율 차이의 Newcombe(1998) 방법 10 구간
  (두 비율의 Wilson 점수 구간을 짝 상관 φ 로 묶는다). p 는 McNemar 정확 검정.
- FiQA 정답근거 faithfulness 차이: 질의 단위 짝지은 부트스트랩 10,000회, 백분위 구간,
  seed 42. p 는 Wilcoxon 부호순위(본 실험과 같은 값).
- 정확 검정과 일관된 구간: 불일치 쌍만으로 낸 조건부 오즈비 b/c 와 Clopper–Pearson 구간.
  McNemar 정확 검정(양측, 2×한쪽 꼬리)과 같은 이항 분포에서 나오므로 판정이 엇갈리지 않는다.
- 검출 한계 (사후): 짝지은 McNemar(α=.05 양측, 검정력 .8)를 **실측 불일치율**로 푼 최소 차이.
  FiQA 는 짝지은 차이의 표준편차로 낸 t 근사(2.80·sd/√n). 결과를 본 뒤 계산한 값이라 설계
  단계 값(계획서 §9.5: n=300, 불일치 10~30% → 5~9%p)과 구분해 표기한다. 해석은 신뢰구간으로 한다.

"검출 한계 이하" 판정은 "효과가 구간 상한을 넘을 가능성은 낮다"로 읽는다.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.stats import beta, norm, wilcoxon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fiqa_answer_report import is_abstain, runs_in  # noqa: E402
from fiqa_answer_report import load_rows as load_fiqa_rows  # noqa: E402
from phase2_report import load_gold, load_rows, mcnemar_exact, parse_verdict  # noqa: E402
from retrieval_report import surviving_doc_ids  # noqa: E402

ROOT = os.path.join(HERE, "..")
GATE = os.path.join(ROOT, "reports", "gate-pi", "qwen3-4b.closed_book.jsonl")
SCIFACT = {"Qwen3-4B": "reports/phase2-pi", "Gemma 4 E2B": "reports/phase2-pi-gemma4-e2b"}
FIQA = {"Qwen3-4B": "reports/fiqa-answer-pi", "Gemma 4 E2B": "reports/fiqa-answer-pi-gemma4-e2b"}
GOLDPOS = {"Qwen3-4B": ("reports/goldpos-pi/qwen3-4b", "reports/phase2-pi/scifact_none.jsonl"),
           "Gemma 4 E2B": ("reports/goldpos-pi/gemma4-e2b", "reports/phase2-pi-gemma4-e2b/scifact_none.jsonl")}
# Re-ranking 은 리랭커 입력에 제목을 붙여 다시 잰 값이다(B7, 2026-10-05) — 제목 없이 잰 값은
# scifact_rerank_notitle.jsonl 로 남아 있다. LLMLingua-2 는 사후 확인 실험(B6)이라 Holm 가족에 넣지 않는다.
CONDS = [("oracle_noisy", "오라클+잡음"), ("rerank", "Re-ranking"), ("hyde", "HyDE"),
         ("query_rewrite", "Query Rewriting"), ("mmr", "MMR"), ("contextual_compression", "Contextual Compression"),
         ("llmlingua2", "LLMLingua-2 (B6, 사후)")]
Z = norm.ppf(0.975)
Z_POWER = norm.ppf(0.8)


# ── 짝지은 비율 ─────────────────────────────────────────────────────

def wilson(x: int, n: int) -> tuple[float, float]:
    p = x / n
    centre = (p + Z * Z / (2 * n)) / (1 + Z * Z / n)
    half = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / (1 + Z * Z / n)
    return centre - half, centre + half


def newcombe_paired(a: int, b: int, c: int, d: int) -> tuple[float, float, float]:
    """θ = p1 − p2, p1 = (a+b)/n (처치 정답), p2 = (a+c)/n (기준 정답).

    a 둘 다 맞음, b 처치만 맞음, c 기준만 맞음, d 둘 다 틀림. Newcombe (1998) 방법 10.
    """
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(denom) if denom > 0 else 0.0
    theta = p1 - p2
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return theta, theta - delta, theta + eps


def mde_mcnemar(n: int, discordant: float) -> float:
    """짝지은 McNemar 의 검출 가능 최소 차이 — 검정력 .8 이 되는 δ 를 이분법으로 찾는다."""
    psi = max(discordant, 1e-9)

    def power(delta: float) -> float:
        if delta * delta >= psi:
            return 1.0
        return norm.cdf((delta * math.sqrt(n) - Z * math.sqrt(psi)) / math.sqrt(psi - delta * delta))

    lo, hi = 0.0, math.sqrt(psi)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power(mid) < 0.8 else (lo, mid)
    return hi


def conditional_or(b: int, c: int) -> tuple[float, float, float]:
    """불일치 쌍 b(처치만 맞음)·c(기준만 맞음)의 조건부 오즈비와 Clopper–Pearson 95% 구간."""
    n = b + c
    lo = beta.ppf(0.025, b, n - b + 1) if b > 0 else 0.0
    hi = beta.ppf(0.975, b + 1, n - b) if b < n else 1.0
    odds = lambda x: x / (1 - x) if x < 1 else math.inf  # noqa: E731
    return (b / c if c else math.inf), odds(lo), odds(hi)


def fmt_or(x: float) -> str:
    return "∞" if math.isinf(x) else f"{x:.2f}"


def paired_table(base: dict[str, int], other: dict[str, int], ids: list[str]) -> tuple[int, int, int, int]:
    a = sum(1 for s in ids if base[s] and other[s])
    b = sum(1 for s in ids if not base[s] and other[s])
    c = sum(1 for s in ids if base[s] and not other[s])
    d = sum(1 for s in ids if not base[s] and not other[s])
    return a, b, c, d


def fmt_pp(x: float) -> str:
    return f"{x * 100:+.1f}"


def pct_row(label: str, base: dict[str, int], other: dict[str, int], ids: list[str]) -> str:
    a, b, c, d = paired_table(base, other, ids)
    theta, lo, hi = newcombe_paired(a, b, c, d)
    p = mcnemar_exact(b, c)
    mde = mde_mcnemar(len(ids), (b + c) / len(ids))
    if b + c == 0:  # 갈린 쌍이 없으면 오즈비와 검출 한계를 정의할 수 없다
        return f"| {label} | **{fmt_pp(theta)}** [{fmt_pp(lo)}, {fmt_pp(hi)}] | — | 0 / 0 | 1.000 | — |"
    o, olo, ohi = conditional_or(b, c)
    return (f"| {label} | **{fmt_pp(theta)}** [{fmt_pp(lo)}, {fmt_pp(hi)}] | {fmt_or(o)} [{fmt_or(olo)}, {fmt_or(ohi)}] | "
            f"{b} / {c} | {p:.3f} | {mde * 100:.1f} |")


# ── 데이터 ──────────────────────────────────────────────────────────

def scifact_scores(d: str, gold: dict[str, str]):
    runs = {m: load_rows(os.path.join(ROOT, d, f"scifact_{m}.jsonl")) for m in ["none"] + [c for c, _ in CONDS]}
    ids = [s for s in runs["none"] if gold.get(s) not in (None, "NOT_ENOUGH_INFO") and all(s in r for r in runs.values())]
    acc = {m: {s: int(parse_verdict(r[s].get("response", ""))[0] == gold[s]) for s in ids} for m, r in runs.items()}
    hit = {m: {s: int(bool(set(surviving_doc_ids(r[s])) & set(map(str, r[s].get("qrel_doc_ids") or []))))
               for s in ids} for m, r in runs.items()}
    return ids, acc, hit


def fiqa_scores(d: str):
    path = os.path.join(ROOT, d)
    runs = runs_in(path)
    ids = [s for s in runs["none"] if all(s in r for r in runs.values())]
    out = {}
    for m in runs:
        cache = os.path.join(path, "scores", f"{m}.gold_faithfulness.jsonl")
        sc = {s: r["score"] for s, r in load_fiqa_rows(cache).items()}
        out[m] = {s: (0.0 if is_abstain(runs[m][s]["response"]) else sc.get(s)) for s in ids}
    return ids, out


def boot_ci(diff: np.ndarray, reps: int = 10_000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ── 출력 ────────────────────────────────────────────────────────────

def main() -> int:
    gold = load_gold(os.path.join(ROOT, GATE))
    print("# 신뢰구간과 검출 한계 (자동 생성: `scripts/ci_report.py`)\n")
    print("모든 값은 none 대비 차이다. **굵은 값** = 점추정, 대괄호 = 95% 신뢰구간. "
          "조건부 OR = 불일치 쌍의 비(처치만 맞음 / 기준만 맞음)와 Clopper–Pearson 구간 — "
          "McNemar 정확 검정과 같은 분포에서 나와 판정과 엇갈리지 않는다. "
          "검출 한계 (사후) = 실측 불일치율로 계산한 값으로, 결과를 본 뒤의 계산이다. "
          "설계 단계 값은 계획서 §9.5(n=300, 불일치 10~30% → 5~9%p).\n")

    for layer, title in (("acc", "SciFact 정확도 차이 (%p, 판정가능 188)"), ("hit", "SciFact hit@3 차이 (%p, 판정가능 188)")):
        print(f"## {title}\n")
        for model, d in SCIFACT.items():
            ids, acc, hit = scifact_scores(d, gold)
            data = acc if layer == "acc" else hit
            print(f"**{model}** (none {sum(data['none'].values()) / len(ids):.1%})\n")
            print("| 조건 | 차이 [95% 구간] | 조건부 OR [정확 구간] | 얻음 / 잃음 | McNemar p | 검출 한계 (사후) |")
            print("|---|---|---|---|---|---|")
            for key, label in CONDS:
                print(pct_row(label, data["none"], data[key], ids))
            print()

    print("## FiQA 정답근거 faithfulness 차이 (100문항, 기권 0점)\n")
    for model, d in FIQA.items():
        ids, sc = fiqa_scores(d)
        base = sc["none"]
        print(f"**{model}** (none {np.mean([base[s] for s in ids]):.3f})\n")
        print("| 조건 | 차이 [95% 구간] | 오름 / 내림 | Wilcoxon p | 검출 한계 (사후, t 근사) |")
        print("|---|---|---|---|---|")
        for key, label in CONDS:
            pair = [(base[s], sc[key][s]) for s in ids if base[s] is not None and sc[key][s] is not None]
            diff = np.array([o - b for b, o in pair])
            lo, hi = boot_ci(diff)
            up, down = int((diff > 0).sum()), int((diff < 0).sum())
            p = wilcoxon(diff).pvalue if up + down else 1.0
            mde = (Z + Z_POWER) * diff.std(ddof=1) / math.sqrt(len(diff))
            print(f"| {label} | **{diff.mean():+.3f}** [{lo:+.3f}, {hi:+.3f}] | {up} / {down} | {p:.3f} | {mde:.3f} |")
        print()

    print("## 정답 위치 실험 (B1) — gold-first 와 gold-last (%p, 157문항)\n")
    print("| 모델 | first − last [95% 구간] | 조건부 OR [정확 구간] | first 만 / last 만 | McNemar p | 검출 한계 (사후) |")
    print("|---|---|---|---|---|---|")
    for model, (d, _none) in GOLDPOS.items():
        first = load_rows(os.path.join(ROOT, d, "scifact_gold_first.jsonl"))
        last = load_rows(os.path.join(ROOT, d, "scifact_gold_last.jsonl"))
        ids = sorted(set(first) & set(last), key=int)
        cf = {s: int(parse_verdict(first[s]["response"])[0] == gold[s]) for s in ids}
        cl = {s: int(parse_verdict(last[s]["response"])[0] == gold[s]) for s in ids}
        print(pct_row(model, cl, cf, ids).replace(f"| {model} |", f"| {model} |", 1))
    print()
    print("---\n")
    print("**방법 메모.** 차이 구간(SciFact): Newcombe(1998) 방법 10 의 공식 — 두 조건의 정답률에 "
          "Wilson 점수 구간을 내고 짝 상관 φ = (ad−bc)/√((a+b)(c+d)(a+c)(b+d)) 로 묶는다(φ 연속성 "
          "보정 없음). 이 구간은 점수 근사라 경계에서 정확 검정과 갈릴 수 있다(Gemma HyDE "
          "[+0.5, +10.2] 대 p=.052). 판정은 사전 등록한 McNemar 정확 검정을 따르며, 그와 일관된 "
          "구간은 조건부 OR 열이다. FiQA 구간: 질의 단위로 짝을 유지한 부트스트랩 10,000회, 백분위, "
          "seed 42. 검출 한계(사후): McNemar 는 실측 불일치율 ψ 로 검정력 "
          "Φ((δ√n − 1.96√ψ)/√(ψ−δ²)) = .8 을 푼 δ, FiQA 는 2.80·sd/√n.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
