#!/usr/bin/env python3
"""B2 검색기 교체 — 사전 예측과 실측 대조 (docs/paper/b2_preregistration.md).

    python3 scripts/b2_report.py predict    # 검색 층위 + 답변 층위 예측. bge 답변은 읽지 않는다
    python3 scripts/b2_report.py evaluate   # bge 답변 실측을 예측과 대조한다

예측은 MiniLM 본 실험(파이)에서 이미 잰 두 모수와, bge 검색 전용 run(PC)이 정하는 행 분류만으로
낸다. 행마다 기준 대비 처치의 검색이 어떻게 바뀌었는지를 넷으로 가른다.

    ins   정답 문서가 새로 들어감 (hit 0 → 1)
    rem   정답 문서가 빠짐       (hit 1 → 0)
    pert  정답 여부는 같고 문맥(청크·순서)만 바뀜
    same  문맥이 글자 단위로 같음 — 같은 빌드·seed 면 답도 같다

예측 모형 — "답변 이득은 정답이 들어가고 빠지는 경로로만 온다"(results_summary.md §4.1):

- ins 행의 답 변화(+1/0/−1)는 오라클+잡음에서 정답을 끼워 넣은 행의 분포를 따른다
  (MiniLM Qwen: +12/18/−1, 31행 → 순 전환율 c = 11/31).
- rem 행은 그 거울상이다.
- pert 행은 대칭으로 뒤집힌다(평균 0). 뒤집힘 비율은 MiniLM Re-ranking 대 none 의 pert 행에서
  잰다(18/160). 비대칭 몫이 있다면 그것이 모형이 놓친 경로다.

점 예측은 (ins − rem) × c. 95% 예측 구간은 두 모수의 불확실성(Dirichlet·Beta, Jeffreys 사전)과
행 단위 표집을 함께 모의해 낸다(20,000회, seed 42). 판정 규칙은 등록 문서에 있다.
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ci_report import newcombe_paired  # noqa: E402
from phase2_report import load_gold, load_rows, mcnemar_exact, parse_verdict  # noqa: E402
from retrieval_report import score_row  # noqa: E402

ROOT = os.path.join(HERE, "..")
GATE = "reports/gate-pi/qwen3-4b.closed_book.jsonl"
MINILM = "reports/phase2-pi"                       # 본 실험 Qwen3-4B 답변 (Re-ranking 은 B7 제목 포함 값)
MINILM_POOL9 = "reports/retrieval-pc/pool9_scifact_none.jsonl"
BGE_RET = "reports/b2-pc"                          # bge 검색 전용 (PC)
BGE_ANS = "reports/b2-pi/qwen3-4b"                 # bge 답변 (파이)
SIMS, SEED = 20_000, 42


def rows(path: str) -> dict[str, dict]:
    return load_rows(os.path.join(ROOT, path))


def hit(row: dict) -> int:
    return score_row(row)["hit"]


def correct(row: dict, gold: dict[str, str]) -> int:
    return int(parse_verdict(row.get("response", ""))[0] == gold[str(row["sample_id"])])


def classify(base: dict, new: dict) -> str:
    hb, hn = hit(base), hit(new)
    if hn > hb:
        return "ins"
    if hn < hb:
        return "rem"
    return "same" if base["retrieved_contexts"] == new["retrieved_contexts"] else "pert"


def decidable_ids(gold: dict[str, str], *runs: dict[str, dict]) -> list[str]:
    return [s for s in runs[0] if gold.get(s) not in (None, "NOT_ENOUGH_INFO") and all(s in r for r in runs)]


# ── 모수: MiniLM 본 실험에서 이미 잰 값 ──────────────────────────────

def parameters(gold: dict[str, str]) -> dict:
    none, oracle, rerank = (rows(f"{MINILM}/scifact_{m}.jsonl") for m in ("none", "oracle_noisy", "rerank"))
    ids = decidable_ids(gold, none, oracle, rerank)
    ins = {+1: 0, 0: 0, -1: 0}
    for s in ids:
        if classify(none[s], oracle[s]) == "ins":
            ins[correct(oracle[s], gold) - correct(none[s], gold)] += 1
    flips = stay = 0
    for s in ids:
        if classify(none[s], rerank[s]) == "pert":
            if correct(rerank[s], gold) != correct(none[s], gold):
                flips += 1
            else:
                stay += 1
    return {"ins": ins, "flips": flips, "stay": stay, "n": len(ids)}


def predict(counts: dict[str, int], n: int, par: dict) -> dict:
    ins = par["ins"]
    c = (ins[+1] - ins[-1]) / sum(ins.values())
    point = (counts["ins"] - counts["rem"]) * c / n
    rng = np.random.default_rng(SEED)
    alpha = np.array([ins[+1], ins[0], ins[-1]], dtype=float) + 0.5
    probs = rng.dirichlet(alpha, SIMS)
    q = rng.beta(par["flips"] + 0.5, par["stay"] + 0.5, SIMS)
    net = np.zeros(SIMS)
    for t in range(SIMS):
        gi = rng.multinomial(counts["ins"], probs[t])
        gr = rng.multinomial(counts["rem"], probs[t])
        f = rng.binomial(counts["pert"], q[t])
        up = rng.binomial(f, 0.5)
        net[t] = (gi[0] - gi[2]) - (gr[0] - gr[2]) + (2 * up - f)
    lo, hi = np.percentile(net / n, [2.5, 97.5])
    return {"c": c, "point": point, "lo": lo, "hi": hi}


def count_kinds(base: dict[str, dict], new: dict[str, dict], ids: list[str]) -> dict[str, int]:
    k = {"ins": 0, "rem": 0, "pert": 0, "same": 0}
    for s in ids:
        k[classify(base[s], new[s])] += 1
    return k


def pp(x: float) -> str:
    return f"{x * 100:+.1f}"


def print_prediction(label: str, kinds: dict[str, int], n: int, pr: dict) -> None:
    print(f"| {label} | {kinds['ins']} / {kinds['rem']} / {kinds['pert']} / {kinds['same']} | "
          f"{pp((kinds['ins'] - kinds['rem']) / n)} | **{pp(pr['point'])}** [{pp(pr['lo'])}, {pp(pr['hi'])}] |")


# ── predict ─────────────────────────────────────────────────────────

def cmd_predict(gold: dict[str, str]) -> int:
    par = parameters(gold)
    m_none, m_rerank = rows(f"{MINILM}/scifact_none.jsonl"), rows(f"{MINILM}/scifact_rerank.jsonl")
    m_pool = rows(MINILM_POOL9)
    b_none, b_rerank = rows(f"{BGE_RET}/scifact_none.jsonl"), rows(f"{BGE_RET}/scifact_rerank.jsonl")
    b_pool = rows(f"{BGE_RET}/pool9_scifact_none.jsonl")
    ids = decidable_ids(gold, m_none, m_rerank, m_pool, b_none, b_rerank, b_pool)
    n = len(ids)
    ins = par["ins"]
    c = (ins[+1] - ins[-1]) / sum(ins.values())

    print(f"## 모수 (MiniLM 본 실험, 판정가능 {par['n']})\n")
    print(f"- 정답 삽입 행의 답 변화 +1/0/−1 = {ins[+1]}/{ins[0]}/{ins[-1]} → 순 전환율 c = {c:.3f}")
    print(f"- 문맥만 바뀐 행의 뒤집힘 {par['flips']}/{par['flips'] + par['stay']} = "
          f"{par['flips'] / (par['flips'] + par['stay']):.3f}\n")

    print(f"## 검색 층위 (SciFact 판정가능 {n})\n")
    print("| 임베더 | hit@3 none | hit@3 Re-ranking | recall@9 | 여지 (recall@9 − hit@3 none) | 검색 경로 상한 (여지 × c) |")
    print("|---|---|---|---|---|---|")
    for name, nn, rr, pl in (("MiniLM", m_none, m_rerank, m_pool), ("bge-small", b_none, b_rerank, b_pool)):
        h = sum(hit(nn[s]) for s in ids) / n
        hr = sum(hit(rr[s]) for s in ids) / n
        r9 = sum(hit(pl[s]) for s in ids) / n  # top_k=9 run 의 hit = 후보 9개 안에 정답이 있는가
        print(f"| {name} | {h:.1%} | {hr:.1%} | {r9:.1%} | {pp(r9 - h)}%p | {pp((r9 - h) * c)}%p |")
    g = sum(1 for s in ids if hit(b_none[s]) and not hit(m_none[s]))
    l = sum(1 for s in ids if hit(m_none[s]) and not hit(b_none[s]))
    print(f"\nnone hit@3 bge 대 MiniLM 짝지은 +{g}/−{l}, McNemar p={mcnemar_exact(g, l):.3f}\n")

    print("## 답변 층위 예측 (Δ정확도 %p, 판정가능)\n")
    print("| 비교 | ins / rem / pert / same | Δhit@3 | 예측 [95% 예측 구간] |")
    print("|---|---|---|---|")
    k = count_kinds(m_none, m_rerank, ids)
    print_prediction("(개발 데이터) MiniLM Re-ranking − none", k, n, predict(k, n, par))
    k = count_kinds(m_none, b_none, ids)
    print_prediction("**P1** bge none − MiniLM none", k, n, predict(k, n, par))
    k = count_kinds(b_none, b_rerank, ids)
    print_prediction("**P2** bge Re-ranking − bge none", k, n, predict(k, n, par))
    m_corr = {s: correct(m_none[s], gold) for s in ids}
    m_rr = {s: correct(m_rerank[s], gold) for s in ids}
    print(f"\n개발 데이터 실측: MiniLM Re-ranking − none = {pp((sum(m_rr.values()) - sum(m_corr.values())) / n)}%p "
          "(모수를 잰 데이터와 같은 행이라 검증이 아니라 보정 확인이다)")
    return 0


# ── evaluate ────────────────────────────────────────────────────────

def cmd_evaluate(gold: dict[str, str]) -> int:
    par = parameters(gold)
    m_none = rows(f"{MINILM}/scifact_none.jsonl")
    ret = {m: rows(f"{BGE_RET}/scifact_{m}.jsonl") for m in ("none", "rerank")}
    ans = {m: rows(f"{BGE_ANS}/scifact_{m}.jsonl") for m in ("none", "rerank", "oracle_noisy")
           if os.path.exists(os.path.join(ROOT, BGE_ANS, f"scifact_{m}.jsonl"))}
    # 파이 빌드가 MiniLM none 을 재현하지 못했으면 run_b2_pi.sh 가 같은 빌드로 다시 돌린 것을 기준으로 쓴다.
    rerun = os.path.join(BGE_ANS, "scifact_minilm_none.jsonl")
    if os.path.exists(os.path.join(ROOT, rerun)):
        m_none = rows(rerun)
        print(f"(P1 기준: {rerun})\n")
    ids = decidable_ids(gold, m_none, ret["none"], ret["rerank"], *ans.values())
    n = len(ids)

    print(f"## 기기 간 검색 일치 (PC 검색 전용 대 파이 답변 run, 판정가능 {n})\n")
    for m in ("none", "rerank"):
        if m in ans:
            same = sum(ret[m][s]["retrieved_contexts"] == ans[m][s]["retrieved_contexts"] for s in ids)
            print(f"- {m}: 문맥 동일 {same}/{n}")

    print("\n## 예측 대 실측 (Δ정확도 %p)\n")
    print("| 비교 | 예측 [95% 예측 구간] | 실측 [95% Newcombe] | +/− | p | 판정 |")
    print("|---|---|---|---|---|---|")
    pairs = []
    if "none" in ans:
        pairs.append(("P1 bge none − MiniLM none", m_none, ret["none"], m_none, ans["none"]))
    if {"none", "rerank"} <= ans.keys():
        pairs.append(("P2 bge Re-ranking − bge none", ret["none"], ret["rerank"], ans["none"], ans["rerank"]))
    for label, rb, rn, ab, an in pairs:
        pr = predict(count_kinds(rb, rn, ids), n, par)
        cb = {s: correct(ab[s], gold) for s in ids}
        cn = {s: correct(an[s], gold) for s in ids}
        a = sum(1 for s in ids if cb[s] and cn[s])
        b = sum(1 for s in ids if not cb[s] and cn[s])
        c_ = sum(1 for s in ids if cb[s] and not cn[s])
        d = n - a - b - c_
        theta, lo, hi = newcombe_paired(a, b, c_, d)
        verdict = "적중" if pr["lo"] <= theta <= pr["hi"] else "반증"
        print(f"| {label} | {pp(pr['point'])} [{pp(pr['lo'])}, {pp(pr['hi'])}] | **{pp(theta)}** [{pp(lo)}, {pp(hi)}] | "
              f"{b}/{c_} | {mcnemar_exact(b, c_):.3f} | {verdict} |")

    print("\n## 경로별 분해 — 답 변화 +1/0/−1 (예측 평균은 ins·rem 은 ±c, pert 는 0)\n")
    print("| 비교 | ins | rem | pert | same |")
    print("|---|---|---|---|---|")
    for label, rb, rn, ab, an in pairs:
        cells = {}
        for kind in ("ins", "rem", "pert", "same"):
            ks = [s for s in ids if classify(rb[s], rn[s]) == kind]
            dv = [correct(an[s], gold) - correct(ab[s], gold) for s in ks]
            cells[kind] = f"{dv.count(1)}/{dv.count(0)}/{dv.count(-1)}"
        print(f"| {label} | {cells['ins']} | {cells['rem']} | {cells['pert']} | {cells['same']} |")

    if {"none", "oracle_noisy"} <= ans.keys():
        ins = {+1: 0, 0: 0, -1: 0}
        for s in ids:
            if classify(ans["none"][s], ans["oracle_noisy"][s]) == "ins":
                ins[correct(ans["oracle_noisy"][s], gold) - correct(ans["none"][s], gold)] += 1
        tot = sum(ins.values())
        c_m = (par["ins"][+1] - par["ins"][-1]) / sum(par["ins"].values())
        if tot:
            print(f"\n## 보조 — bge 잡음에서 잰 전환율\n\nbge 오라클+잡음 정답 삽입 {tot}행: +1/0/−1 = "
                  f"{ins[+1]}/{ins[0]}/{ins[-1]} → c = {(ins[+1] - ins[-1]) / tot:.3f} (MiniLM {c_m:.3f})")
    return 0


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in ("predict", "evaluate"):
        print(__doc__)
        return 2
    gold = load_gold(os.path.join(ROOT, GATE))
    return cmd_predict(gold) if sys.argv[1] == "predict" else cmd_evaluate(gold)


if __name__ == "__main__":
    sys.exit(main())
