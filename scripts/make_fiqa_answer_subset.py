#!/usr/bin/env python3
"""FiQA 답변 층위용 100문항 표본을 만든다 (docs/paper/fiqa_answer_plan.md).

    python3 scripts/make_fiqa_answer_subset.py

test qrels 에 나오는 질의 648개를 qrels 등장 순서로 모아 seed 42 로 100개를
뽑고 id 순으로 정렬한다. 전량은 HyDE 만 파이에서 5일이 넘어서 표본으로 간다.
출력: data/beir/fiqa/queries_answer100.jsonl, data/beir/fiqa/qrels/test_answer100.tsv
"""
import json
import os
import random

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "beir", "fiqa")


def main() -> None:
    ids = []
    with open(os.path.join(ROOT, "qrels", "test.tsv"), encoding="utf-8") as fh:
        for line in fh:
            q = line.split("\t")[0]
            if q != "query-id" and q not in ids:
                ids.append(q)
    random.seed(42)
    sub = sorted(random.sample(ids, 100), key=int)
    keep = set(sub)

    queries = {}
    with open(os.path.join(ROOT, "queries.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            queries[json.loads(line)["_id"]] = line
    with open(os.path.join(ROOT, "queries_answer100.jsonl"), "w", encoding="utf-8") as out:
        for q in sub:
            out.write(queries[q])
    with open(os.path.join(ROOT, "qrels", "test_answer100.tsv"), "w", encoding="utf-8") as out:
        out.write("query-id\tcorpus-id\tscore\n")
        with open(os.path.join(ROOT, "qrels", "test.tsv"), encoding="utf-8") as fh:
            for line in fh:
                if line.split("\t")[0] in keep:
                    out.write(line)
    print(f"{len(ids)} 중 {len(sub)} 문항")


if __name__ == "__main__":
    main()
