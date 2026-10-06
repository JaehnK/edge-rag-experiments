#!/usr/bin/env python3
"""FiQA 답변 층위 채점·집계 — docs/paper/fiqa_answer_plan.md 의 규칙 그대로.

    # 채점 (심판 API 호출, 조건별로 캐시해 두고 이어서 돈다)
    ../edge_rag_server/.venv/bin/python scripts/fiqa_answer_report.py score --dir reports/fiqa-answer-pi
    # 집계 (API 호출 없음)
    ../edge_rag_server/.venv/bin/python scripts/fiqa_answer_report.py report --dir reports/fiqa-answer-pi

주 지표는 정답근거 faithfulness 다. RAGAS faithfulness 의 컨텍스트 자리에 검색
결과 대신 qrels 정답 문서 본문을 넣는다 — FiQA 의 정답 문서는 사람이 쓴 답변
이라, 이렇게 하면 "생성한 답의 주장 중 정답 답변이 뒷받침하는 비율"이 된다.
일반 faithfulness 는 틀린 문서에 충실해도 높게 나와서(계획서 §6) 판정에 안 쓴다.

기권("the passages do not contain ...")은 0점이다. RAGAS 는 주장이 없는 답에
NaN 을 주는데, 그걸 빼면 기권을 많이 하는 조건이 유리해진다.

심판 API 에 보내는 것은 공개 데이터셋(FiQA)의 질의·답변·정답 문서뿐이다.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from retrieval_report import surviving_doc_ids  # noqa: E402

SERVER = os.path.join(HERE, "..", "..", "edge_rag_server")
MODE_ORDER = ["none", "oracle_noisy", "rerank", "mmr", "query_rewrite", "hyde", "contextual_compression", "llmlingua2"]
CORPUS = os.path.join(HERE, "..", "data", "beir", "fiqa_corpus", "corpus.jsonl")

# 스모크에서 본 기권 문형과 그 변형. 문장 머리에서만 찾는다 — 답 중간의
# "passage 2 does not mention X, but ..." 같은 부분 부정을 기권으로 세지 않으려고.
ABSTAIN = re.compile(
    r"^\s*(the )?(provided )?passages? (do|does) not (contain|provide|include|mention|address)"
    r"|^\s*(i )?(cannot|can't|am unable to) (answer|determine)"
    r"|^\s*there is no (information|answer)"
    r"|^\s*i (don't|do not) know",
    re.IGNORECASE,
)


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[str(r["sample_id"])] = r
    return rows


def runs_in(d: str) -> dict[str, dict]:
    out = {}
    for name in os.listdir(d):
        if name.startswith("fiqa_") and name.endswith(".jsonl"):
            out[name[len("fiqa_") : -len(".jsonl")]] = load_rows(os.path.join(d, name))
    return out


def is_abstain(text: str) -> bool:
    return bool(ABSTAIN.search(text or ""))


def gold_texts(ids: set[str]) -> dict[str, str]:
    out = {}
    with open(CORPUS, encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["_id"] in ids:
                out[d["_id"]] = (d.get("title", "") + "\n" + d["text"]).strip()
    return out


# ── 채점 ─────────────────────────────────────────────────────────────

def score(args) -> int:
    sys.path.insert(0, SERVER)
    logging.basicConfig(level=logging.ERROR)
    from src.EvalCLI import _load_env_file, _build_metrics  # noqa: E402
    from src.Adapters.RagasEvaluator import RagasEvaluator  # noqa: E402
    from src.DomainModels import EvalRecord  # noqa: E402

    _load_env_file()
    runs = runs_in(args.dir)
    need = {str(i) for rows in runs.values() for r in rows.values() for i in r.get("qrel_doc_ids") or []}
    gold = gold_texts(need)
    os.makedirs(os.path.join(args.dir, "scores"), exist_ok=True)

    for mode in sorted(runs, key=lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else 99):
        for metric in args.metrics:
            cache = os.path.join(args.dir, "scores", f"{mode}.{metric}.jsonl")
            # 점수가 null 인 행(심판 API 연결 오류 등)은 다시 채점한다. 캐시는
            # 이어 쓰기라 같은 행이 두 번 나오면 load_rows 가 뒤의 것을 쓴다.
            done = {s for s, r in load_rows(cache).items() if r.get("score") is not None} if os.path.exists(cache) else set()
            todo = [r for sid, r in runs[mode].items() if sid not in done and not is_abstain(r["response"])]
            if not todo:
                continue
            print(f"[{mode} · {metric}] {len(todo)}행 채점", flush=True)
            recs = []
            for r in todo:
                if metric == "gold_faithfulness":
                    ctx = [gold[str(i)] for i in r.get("qrel_doc_ids") or [] if str(i) in gold]
                    ctx = ["\n\n".join(ctx)]  # 규칙 2: 이어 붙여 하나로
                    ctx_ids = ["gold"]
                else:
                    ctx = r.get("retrieved_contexts") or []
                    ctx_ids = [str(i) for i in r.get("retrieved_doc_ids") or []][: len(ctx)]
                    ctx_ids += [""] * (len(ctx) - len(ctx_ids))
                recs.append(EvalRecord(query_id=str(r["sample_id"]), user_input=r["user_input"],
                                       response=r["response"], retrieved_contexts=ctx,
                                       retrieved_context_ids=ctx_ids))
            ev = RagasEvaluator(llm_model=args.judge, embedding_model="text-embedding-3-small",
                                judge_temperature=1, judge_seed=42, judge_timeout=900)
            ev.evaluate(records=recs, metrics=_build_metrics(["faithfulness"]))
            with open(cache, "a", encoding="utf-8") as fh:
                for rec in recs:
                    v = (rec.ragas_scores or {}).get("faithfulness")
                    v = None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
                    fh.write(json.dumps({"sample_id": rec.query_id, "score": v}) + "\n")
    return 0


# ── 집계 ─────────────────────────────────────────────────────────────

def holm(ps: list[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def report(args) -> int:
    from scipy.stats import wilcoxon

    runs = runs_in(args.dir)
    if "none" not in runs:
        print("none run 이 없다", file=sys.stderr)
        return 1
    ids = [s for s in runs["none"] if all(s in r for r in runs.values())]
    modes = sorted(runs, key=lambda m: MODE_ORDER.index(m) if m in MODE_ORDER else 99)

    def per_mode(mode: str, metric: str) -> dict[str, float | None]:
        cache = os.path.join(args.dir, "scores", f"{mode}.{metric}.jsonl")
        sc = {s: r["score"] for s, r in load_rows(cache).items()} if os.path.exists(cache) else {}
        out = {}
        for s in ids:
            if is_abstain(runs[mode][s]["response"]):
                out[s] = 0.0  # 규칙 1
            else:
                out[s] = sc.get(s)  # 미채점·NaN 은 None
        return out

    print(f"[FiQA 답변 층위 · {len(ids)}문항 · 모든 조건에 있는 행만]\n")
    print(f"{'조건':24s} {'hit@3':>6s} {'기권':>5s} {'정답근거F':>9s} {'일반F':>7s} {'결측':>5s} {'초/질의':>8s}")
    print("─" * 72)
    gold_scores = {}
    for m in modes:
        rows = runs[m]
        hit = sum(bool(set(surviving_doc_ids(rows[s])) & set(map(str, rows[s].get("qrel_doc_ids") or []))) for s in ids) / len(ids)
        abst = sum(is_abstain(rows[s]["response"]) for s in ids) / len(ids)
        g = per_mode(m, "gold_faithfulness"); gold_scores[m] = g
        f = per_mode(m, "faithfulness")
        gv = [v for v in g.values() if v is not None]; fv = [v for v in f.values() if v is not None]
        secs = sum((rows[s].get("trace") or {}).get("latency_ms", {}).get("total", 0) for s in ids) / len(ids) / 1000
        print(f"{m:24s} {hit:6.1%} {abst:5.0%} "
              f"{(sum(gv)/len(gv) if gv else float('nan')):9.3f} {(sum(fv)/len(fv) if fv else float('nan')):7.3f} "
              f"{len(ids)-len(gv):5d} {secs:8.1f}")

    print(f"\n{'none 대비 (Wilcoxon, 짝지어)':24s} {'Δ정답근거F':>10s} {'+/−':>8s} {'p':>7s} {'Holm p':>7s}")
    print("─" * 72)
    tested, lines = [], []
    base = gold_scores["none"]
    for m in modes:
        if m == "none":
            continue
        pairs = [(base[s], gold_scores[m][s]) for s in ids if base[s] is not None and gold_scores[m][s] is not None]
        if len(pairs) < 10:
            lines.append((m, None)); continue
        d = [b - a for a, b in pairs]
        up = sum(x > 0 for x in d); down = sum(x < 0 for x in d)
        p = wilcoxon(d, zero_method="wilcox").pvalue if up + down else 1.0
        lines.append((m, (sum(d) / len(d), up, down, p, len(pairs))))
        # Holm 가족은 본 실험의 다섯 기법이다. 양성 대조와 사후 확인 실험(llmlingua2 등)은 넣지 않는다.
        if m in ("rerank", "mmr", "query_rewrite", "hyde", "contextual_compression"):
            tested.append((m, p))
    adj = dict(zip([m for m, _ in tested], holm([p for _, p in tested])))
    for m, r in lines:
        if r is None:
            print(f"{m:24s} 채점 부족"); continue
        dm, up, down, p, n = r
        hp = f"{adj[m]:7.3f}" if m in adj else f"{'—':>7s}"
        print(f"{m:24s} {dm:+10.3f} {f'{up}/{down}':>8s} {p:7.3f} {hp}   (n={n})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--dir", required=True)
    s.add_argument("--judge", default="gpt-5.6-luna")
    s.add_argument("--metrics", nargs="+", default=["gold_faithfulness", "faithfulness"])
    r = sub.add_parser("report"); r.add_argument("--dir", required=True)
    args = ap.parse_args()
    return score(args) if args.cmd == "score" else report(args)


if __name__ == "__main__":
    sys.exit(main())
