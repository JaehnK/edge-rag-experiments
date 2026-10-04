#!/usr/bin/env python3
"""정답 위치 실험(experiment_design.md B1) 집계.

    python3 scripts/gold_position_report.py --dir reports/goldpos-pi/qwen3-4b \\
        --none reports/phase2-pi/scifact_none.jsonl
    python3 scripts/gold_position_report.py --rerank-check --dir reports/phase2-pi

주 검정은 gold-first 대 gold-last 정확도의 McNemar(양측)다. 같은 3개 청크에서
정답의 자리만 다르므로 차이는 순서 효과다. 보조로 각 조건 대 원래 순서(none),
원래 정답 칸(1/2/3)별 정확도를 낸다.

--rerank-check 는 새 측정 없이 본 실험 Re-ranking 행에서 B1 의 예측을 먼저 본다 —
none 과 Re-ranking 모두 정답이 들어 있고 답이 바뀐 행에서 정답 칸이 앞으로 왔는가.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase2_report import load_gold, load_rows, mcnemar_exact, parse_verdict  # noqa: E402

GATE = os.path.join(HERE, "..", "reports", "gate-pi", "qwen3-4b.closed_book.jsonl")


def correct(row: dict, gold: dict[str, str]) -> int:
    return int(parse_verdict(row.get("response", ""))[0] == gold[str(row["sample_id"])])


def first_gold_slot(row: dict) -> int | None:
    qrels = set(map(str, row.get("qrel_doc_ids") or []))
    for i, d in enumerate(row.get("retrieved_doc_ids") or []):
        if str(d) in qrels:
            return i + 1
    return None


def paired(a: dict[str, int], b: dict[str, int], ids: list[str]) -> tuple[int, int, float]:
    gain = sum(1 for s in ids if not a[s] and b[s])
    loss = sum(1 for s in ids if a[s] and not b[s])
    return gain, loss, mcnemar_exact(gain, loss)


def report(args, gold) -> int:
    first = load_rows(os.path.join(args.dir, "scifact_gold_first.jsonl"))
    last = load_rows(os.path.join(args.dir, "scifact_gold_last.jsonl"))
    none = load_rows(args.none)
    ids = sorted(set(first) & set(last) & set(none), key=int)
    if len(ids) != len(first) or len(ids) != len(last):
        print(f"[경고] 행 수가 맞지 않는다: first {len(first)} last {len(last)} 공통 {len(ids)}")
    cf = {s: correct(first[s], gold) for s in ids}
    cl = {s: correct(last[s], gold) for s in ids}
    cn = {s: correct(none[s], gold) for s in ids}
    n = len(ids)

    all_gold = sum(1 for s in ids if len(first[s]["trace"]["gold_positions_before"]) == len(first[s]["retrieved_doc_ids"]))
    print(f"[정답 위치 · SciFact 판정가능 중 none 에 정답이 든 {n}문항]")
    print(f"  세 칸이 모두 정답이라 순서가 안 바뀌는 문항: {all_gold}\n")
    print(f"{'조건':14s} {'정확도':>8s}")
    for name, c in (("gold-first", cf), ("원래 순서", cn), ("gold-last", cl)):
        print(f"{name:14s} {sum(c.values()) / n:8.1%}")

    g, l, p = paired(cl, cf, ids)
    print(f"\n주 검정 gold-first − gold-last: {(sum(cf.values()) - sum(cl.values())) / n:+.1%}  "
          f"(first 만 맞음 {g} / last 만 맞음 {l}, McNemar p={p:.3f})")
    for name, c in (("gold-first", cf), ("gold-last", cl)):
        g, l, p = paired(cn, c, ids)
        print(f"보조 {name} − 원래 순서: {(sum(c.values()) - sum(cn.values())) / n:+.1%}  (+{g}/−{l}, p={p:.3f})")

    print("\n원래 정답 칸별 (none 기준 첫 정답 칸)")
    print(f"{'칸':>4s} {'n':>5s} {'원래':>8s} {'first':>8s} {'last':>8s}")
    by_slot: dict[int, list[str]] = {}
    for s in ids:
        by_slot.setdefault(first_gold_slot(none[s]) or 0, []).append(s)
    for slot in sorted(by_slot):
        ss = by_slot[slot]
        acc = lambda c: sum(c[s] for s in ss) / len(ss)  # noqa: E731
        print(f"{slot:4d} {len(ss):5d} {acc(cn):8.1%} {acc(cf):8.1%} {acc(cl):8.1%}")
    return 0


def rerank_check(args, gold) -> int:
    none = load_rows(os.path.join(args.dir, "scifact_none.jsonl"))
    rr = load_rows(os.path.join(args.dir, "scifact_rerank.jsonl"))
    ids = [s for s in none if s in rr and gold.get(s) not in (None, "NOT_ENOUGH_INFO")]
    rows = Counter()
    for s in ids:
        a, b = first_gold_slot(none[s]), first_gold_slot(rr[s])
        if a is None or b is None:
            continue
        ca, cb = correct(none[s], gold), correct(rr[s], gold)
        move = "앞으로" if b < a else ("뒤로" if b > a else "그대로")
        change = "좋아짐" if cb > ca else ("나빠짐" if cb < ca else "같음")
        rows[(change, move)] += 1
    print(f"[Re-ranking 사전 점검 · {args.dir} · none·rerank 모두 정답이 든 판정가능 행]")
    print(f"{'답':6s} {'정답 칸 앞으로':>12s} {'그대로':>8s} {'뒤로':>6s}")
    for change in ("좋아짐", "나빠짐", "같음"):
        print(f"{change:6s} {rows[(change, '앞으로')]:12d} {rows[(change, '그대로')]:8d} {rows[(change, '뒤로')]:6d}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--none", help="원래 순서 none run (본 실험 결과)")
    ap.add_argument("--gate", default=GATE)
    ap.add_argument("--rerank-check", action="store_true")
    args = ap.parse_args()
    gold = load_gold(args.gate)
    return rerank_check(args, gold) if args.rerank_check else report(args, gold)


if __name__ == "__main__":
    sys.exit(main())
