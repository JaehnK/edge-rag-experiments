#!/usr/bin/env python3
"""리랭커 건전성 점검 집계 — 문서 단위 nDCG@10 (dense 대 재정렬 후보 100).

    ../edge_rag_server/.venv/bin/python scripts/reranker_sanity_report.py

청크 순위를 문서로 접는다 — 같은 문서의 청크는 처음 나온 자리만 남긴다(MaxP 와 같다).
상위 10문서로 nDCG@10(이진 관련도)을 낸다. 원본 reports/reranker-sanity-pc/.
"""
import json
import math
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "reports", "reranker-sanity-pc")


def qrels(ds: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    with open(os.path.join(ROOT, "data", "beir", ds, "qrels", "test.tsv"), encoding="utf-8") as fh:
        for line in fh:
            q, d, s = line.rstrip("\n").split("\t")[:3]
            if q != "query-id" and float(s) > 0:
                out.setdefault(q, set()).add(d)
    return out


def ndcg10(ranked: list[str], rel: set[str]) -> float:
    docs, seen = [], set()
    for d in ranked:
        if d not in seen:
            seen.add(d)
            docs.append(d)
        if len(docs) == 10:
            break
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(docs) if d in rel)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
    return dcg / idcg if idcg else 0.0


def main() -> int:
    import numpy as np
    from scipy.stats import wilcoxon

    print("| 데이터셋 | 질의 | dense nDCG@10 | 재정렬(후보 100) nDCG@10 | 차이 [95% 구간] | 나은 / 못한 질의 | Wilcoxon p |")
    print("|---|---|---|---|---|---|---|")
    for ds in ("scifact", "fiqa"):
        # 전체 출력(문맥 포함, 수십 MB)은 git 에 넣지 않고 순위·점수만 담은 .ids.jsonl 을 남긴다.
        # 전체가 있으면 그것을, 없으면 .ids 를 읽는다 — 집계에는 순위만 필요하다.
        paths = {}
        for m in ("none", "rerank"):
            full = os.path.join(D, f"{ds}_{m}.jsonl")
            paths[m] = full if os.path.exists(full) else os.path.join(D, f"{ds}_{m}.ids.jsonl")
        if not all(os.path.exists(p) for p in paths.values()):
            print(f"| {ds} | (진행 중) | | | | | |")
            continue
        rel = qrels(ds)
        runs = {m: {str(json.loads(l)["sample_id"]): json.loads(l) for l in open(p)} for m, p in paths.items()}
        ids = [s for s in runs["none"] if s in runs["rerank"] and s in rel]
        sc = {m: {s: ndcg10([str(x) for x in runs[m][s]["retrieved_doc_ids"]], rel[s]) for s in ids} for m in runs}
        a = sum(sc["none"].values()) / len(ids)
        b = sum(sc["rerank"].values()) / len(ids)
        up = sum(sc["rerank"][s] > sc["none"][s] for s in ids)
        down = sum(sc["rerank"][s] < sc["none"][s] for s in ids)
        diff = np.array([sc["rerank"][s] - sc["none"][s] for s in ids])
        rng = np.random.default_rng(42)
        boots = diff[rng.integers(0, len(diff), size=(10_000, len(diff)))].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        p = wilcoxon(diff).pvalue
        print(f"| {ds} | {len(ids)} | {a:.3f} | {b:.3f} | {b - a:+.3f} [{lo:+.3f}, {hi:+.3f}] | {up} / {down} | {p:.3g} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
