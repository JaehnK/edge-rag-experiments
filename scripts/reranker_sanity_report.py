#!/usr/bin/env python3
"""리랭커 건전성 점검 집계 — 문서 단위 nDCG@10 (dense 대 재정렬 후보 100).

    python3 scripts/reranker_sanity_report.py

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
    print("| 데이터셋 | 질의 | dense nDCG@10 | 재정렬(후보 100) nDCG@10 | 차이 | 재정렬이 나은 / 못한 질의 |")
    print("|---|---|---|---|---|---|")
    for ds in ("scifact", "fiqa"):
        paths = {m: os.path.join(D, f"{ds}_{m}.jsonl") for m in ("none", "rerank")}
        if not all(os.path.exists(p) for p in paths.values()):
            print(f"| {ds} | (진행 중) | | | | |")
            continue
        rel = qrels(ds)
        runs = {m: {str(json.loads(l)["sample_id"]): json.loads(l) for l in open(p)} for m, p in paths.items()}
        ids = [s for s in runs["none"] if s in runs["rerank"] and s in rel]
        sc = {m: {s: ndcg10([str(x) for x in runs[m][s]["retrieved_doc_ids"]], rel[s]) for s in ids} for m in runs}
        a = sum(sc["none"].values()) / len(ids)
        b = sum(sc["rerank"].values()) / len(ids)
        up = sum(sc["rerank"][s] > sc["none"][s] for s in ids)
        down = sum(sc["rerank"][s] < sc["none"][s] for s in ids)
        print(f"| {ds} | {len(ids)} | {a:.3f} | {b:.3f} | {b - a:+.3f} | {up} / {down} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
