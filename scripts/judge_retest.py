#!/usr/bin/env python3
"""FiQA 심판 재채점 일치도 — 같은 응답을 같은 설정으로 한 번 더 채점한다.

    ../edge_rag_server/.venv/bin/python scripts/judge_retest.py score    # API 호출 (100행)
    ../edge_rag_server/.venv/bin/python scripts/judge_retest.py report   # 집계만

사람 채점은 하지 않기로 했다(2026-10-04). 대신 심판(gpt-5.6-luna, temperature 1)이 같은
입력에 얼마나 같은 점수를 주는지로 채점 잡음의 크기를 보인다. 주 지표(정답근거
faithfulness)만, 두 모델 × 일곱 조건의 채점된 행(기권·결측 제외)에서 seed 42 로 100행을
뽑는다. 결과: reports/judge-retest/retest.jsonl

보고: 두 회차 점수의 상관(Pearson, Spearman), ICC(2,1)(절대 일치), 평균 절대 차이,
완전 일치 비율, 그리고 이 잡음이 짝지은 비교의 평균 차이에 얹는 표준오차.
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fiqa_answer_report import SERVER, gold_texts, is_abstain, load_rows, runs_in  # noqa: E402

ROOT = os.path.join(HERE, "..")
DIRS = {"qwen3-4b": "reports/fiqa-answer-pi", "gemma4-e2b": "reports/fiqa-answer-pi-gemma4-e2b"}
OUT_DIR = os.path.join(ROOT, "reports", "judge-retest")
OUT = os.path.join(OUT_DIR, "retest.jsonl")
N = 100


def pick() -> list[dict]:
    pool = []
    for model, d in DIRS.items():
        runs = runs_in(os.path.join(ROOT, d))
        for mode, rows in sorted(runs.items()):
            cache = os.path.join(ROOT, d, "scores", f"{mode}.gold_faithfulness.jsonl")
            first = {s: r["score"] for s, r in load_rows(cache).items()}
            for sid, row in sorted(rows.items(), key=lambda kv: int(kv[0])):
                if is_abstain(row["response"]) or first.get(sid) is None:
                    continue
                pool.append({"model": model, "mode": mode, "sample_id": sid, "first": first[sid], "row": row})
    random.seed(42)
    return random.sample(pool, N)


def score() -> int:
    sys.path.insert(0, SERVER)
    logging.basicConfig(level=logging.ERROR)
    from src.EvalCLI import _build_metrics, _load_env_file  # noqa: E402
    from src.Adapters.RagasEvaluator import RagasEvaluator  # noqa: E402
    from src.DomainModels import EvalRecord  # noqa: E402

    _load_env_file()
    os.makedirs(OUT_DIR, exist_ok=True)
    done = {(r["model"], r["mode"], r["sample_id"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    items = [it for it in pick() if (it["model"], it["mode"], it["sample_id"]) not in done]
    if not items:
        print("이미 다 채점됨")
        return 0
    gold = gold_texts({str(i) for it in items for i in it["row"].get("qrel_doc_ids") or []})
    recs = []
    for it in items:
        r = it["row"]
        ctx = ["\n\n".join(gold[str(i)] for i in r.get("qrel_doc_ids") or [] if str(i) in gold)]
        recs.append(EvalRecord(query_id=str(r["sample_id"]), user_input=r["user_input"], response=r["response"],
                               retrieved_contexts=ctx, retrieved_context_ids=["gold"]))
    # 본 채점과 같은 설정이다 (fiqa_answer_report.score).
    ev = RagasEvaluator(llm_model="gpt-5.6-luna", embedding_model="text-embedding-3-small",
                        judge_temperature=1, judge_seed=42, judge_timeout=900)
    ev.evaluate(records=recs, metrics=_build_metrics(["faithfulness"]))
    with open(OUT, "a", encoding="utf-8") as fh:
        for it, rec in zip(items, recs):
            v = (rec.ragas_scores or {}).get("faithfulness")
            v = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
            fh.write(json.dumps({"model": it["model"], "mode": it["mode"], "sample_id": it["sample_id"],
                                 "first": it["first"], "second": v}) + "\n")
    print(f"{len(items)}행 채점")
    return 0


def report() -> int:
    import numpy as np
    from scipy.stats import pearsonr, spearmanr

    rows = [r for r in map(json.loads, open(OUT)) if r["second"] is not None]
    a = np.array([r["first"] for r in rows])
    b = np.array([r["second"] for r in rows])
    n = len(rows)
    diff = b - a
    # ICC(2,1): 두 회차를 무작위 평가자로 보는 절대 일치 (Shrout & Fleiss)
    data = np.stack([a, b], axis=1)
    k = 2
    grand = data.mean()
    msr = k * ((data.mean(axis=1) - grand) ** 2).sum() / (n - 1)
    msc = n * ((data.mean(axis=0) - grand) ** 2).sum() / (k - 1)
    sse = ((data - data.mean(axis=1, keepdims=True) - data.mean(axis=0, keepdims=True) + grand) ** 2).sum()
    mse = sse / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
    sd_judge = diff.std(ddof=1) / math.sqrt(2)  # 한 번 채점의 잡음 표준편차

    print(f"# FiQA 심판 재채점 일치도 ({n}행, gpt-5.6-luna, temperature 1)\n")
    print("| 지표 | 값 |\n|---|---|")
    print(f"| Pearson r | {pearsonr(a, b)[0]:.3f} |")
    print(f"| Spearman ρ | {spearmanr(a, b)[0]:.3f} |")
    print(f"| ICC(2,1) 절대 일치 | {icc:.3f} |")
    print(f"| 평균 차이 (2회 − 1회) | {diff.mean():+.3f} |")
    print(f"| 평균 절대 차이 | {np.abs(diff).mean():.3f} |")
    print(f"| 완전 일치 | {(np.abs(diff) < 1e-9).mean():.0%} |")
    print(f"| 차이 0.25 이상 | {(np.abs(diff) >= 0.25).mean():.0%} |")
    print(f"| 한 번 채점의 잡음 SD | {sd_judge:.3f} |")
    # 100쌍 짝지은 비교의 평균 차이에 심판 잡음이 얹는 표준오차: 두 조건 각각 한 번씩 채점
    print(f"| 100쌍 비교 평균 차이에 얹는 심판 잡음 SE | {math.sqrt(2) * sd_judge / math.sqrt(100):.3f} |")
    return 0


if __name__ == "__main__":
    sys.exit(score() if len(sys.argv) > 1 and sys.argv[1] == "score" else report())
