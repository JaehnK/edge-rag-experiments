#!/usr/bin/env python3
"""정답 위치 실험(experiment_design.md B1)의 질의 157개를 만든다.

    python3 scripts/make_gold_position_subset.py

SciFact 판정가능 188 중 none 의 상위 3개에 정답 문서 청크가 하나 이상 있는 질의다.
검색은 생성 모델과 무관하므로 파이 Qwen3-4B none run 의 검색 결과로 고르면 두 모델에
같은 집합이 된다. 출력: data/beir/scifact/queries_goldpos.jsonl
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase2_report import load_gold, load_rows  # noqa: E402

ROOT = os.path.join(HERE, "..")
NONE_RUN = os.path.join(ROOT, "reports", "phase2-pi", "scifact_none.jsonl")
GATE = os.path.join(ROOT, "reports", "gate-pi", "qwen3-4b.closed_book.jsonl")
QUERIES = os.path.join(ROOT, "data", "beir", "scifact", "queries.jsonl")
OUT = os.path.join(ROOT, "data", "beir", "scifact", "queries_goldpos.jsonl")


def main() -> None:
    gold = load_gold(GATE)
    rows = load_rows(NONE_RUN)
    keep = set()
    for sid, row in rows.items():
        if gold.get(sid) in (None, "NOT_ENOUGH_INFO"):
            continue
        qrels = set(map(str, row.get("qrel_doc_ids") or []))
        if qrels & set(map(str, row.get("retrieved_doc_ids") or [])):
            keep.add(sid)
    n = 0
    with open(QUERIES, encoding="utf-8") as fh, open(OUT, "w", encoding="utf-8") as out:
        for line in fh:
            if json.loads(line)["_id"] in keep:
                out.write(line)
                n += 1
    print(f"{n} 문항 → {OUT}")


if __name__ == "__main__":
    main()
