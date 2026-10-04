#!/usr/bin/env python3
"""검색 전용 run 을 모드별 검색 지표와 짝지은 비교로 집계한다.

`rag_query --retrieval_only` 가 남긴 JSONL 을 읽는다. 행마다 `qrel_doc_ids`
(정답 문서)와 `retrieved_doc_ids`(프롬프트에 들어간 순서대로의 문서 id)가
있어 생성 모델 없이 채점된다.

모드마다 내는 것:

    hit@k       정답 문서가 하나라도 컨텍스트에 들어간 질의 비율 (주 지표)
    prec@k      컨텍스트 k칸 중 정답인 칸의 비율. 같은 문서의 청크 둘이 들어가면
                둘 다 센다 — 프롬프트에 실제로 들어간 것을 재는 지표라서다
    recall@k    정답 문서 중 들어간 것의 비율
    uniq@k      k칸에 서로 다른 문서가 몇 개인가. 3 미만이면 같은 초록의
                청크가 자리를 나눠 쓴 것이고, 그 여지가 MMR 이 노리는 것이다
    effect      applied / noop / fallback 비율 (전제 확인, §4.2)

`none` 이 있으면 나머지 모드를 그것과 짝지어 비교한다. 같은 질의에서
hit 이 갈린 건수를 세고 McNemar 정확 검정으로 p 를 낸다 — 두 집단으로
보면 검출 한계가 두 배 가까이 나빠진다(§9.5).

`--pool` 로 top_k 를 넓힌 none run 을 주면 recall@pool 을 따로 낸다. rerank
와 MMR 은 후보 풀 안에서만 재선택하므로 이 값이 두 기법의 천장이다.

`--decidable` 을 주면 SciFact 의 NOT_ENOUGH_INFO 문항을 뺀다. BEIR 의 SciFact
qrels 는 NOINFO 클레임에도 인용 초록을 정답으로 적어 두는데, 그 초록은 클레임을
판정하지 못하는 문서다. 컨텍스트를 거르는 기법(CC)이 그 문서를 버리면 옳은
행동인데 hit@k 는 벌점을 준다 — 8B 가 4B 보다 NOINFO 문서를 더 많이 버려서
전체 300 으로 보면 크기 효과가 가려졌다(2026-09-17). 게이트가 밴드를 판정가능
188 로 잰 것과 같은 이유로, SciFact 의 주 모집단은 이 부분집합이다. 라벨은
게이트 결과 행의 `gold` 에서 읽는다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter


def load_decidable_ids(gate_jsonl: str) -> set[str]:
    """게이트 결과 행에서 SUPPORTS / CONTRADICTS 문항의 sample_id 를 모은다."""
    ids = set()
    with open(gate_jsonl, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            gold = str(row.get("gold", "")).upper()
            if gold.startswith("SUPPORT") or gold.startswith("CONTRADICT"):
                ids.add(str(row["sample_id"]))
    return ids


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows[str(row["sample_id"])] = row
    return rows


# Contextual Compression 은 문서 id 를 남긴 채 본문만 바꾼다. 4B 가 발췌 대신
# 질문을 그대로 베끼거나(20문항 중 29건 가운데 11건, 2026-09-17) 몇 단어만
# 남기면 id 로는 적중인데 근거는 사라진 것이다. §6.5 의 CC 정의("압축 후에도
# 정답 근거가 살아남았는가")를 지키려면 그런 칸을 비운 것으로 세야 한다.
CC_MIN_WORDS = 8


def context_text(c) -> str:
    return (c.get("text") if isinstance(c, dict) else c) or ""


def surviving_doc_ids(row: dict) -> list[str]:
    ids = [str(d) for d in (row.get("retrieved_doc_ids") or [])]
    if row.get("advanced") not in ("contextual_compression", "llmlingua2"):
        return ids
    query = (row.get("user_input") or "").strip().lower()
    texts = [context_text(c) for c in (row.get("retrieved_contexts") or [])]
    kept = []
    for did, text in zip(ids, texts):
        t = text.strip()
        if t.lower() == query or len(t.split()) < CC_MIN_WORDS:
            continue
        kept.append(did)
    return kept


def score_row(row: dict) -> dict:
    gold = set(map(str, row.get("qrel_doc_ids") or []))
    got = surviving_doc_ids(row)
    uniq = set(got)
    hits = sum(1 for d in got if d in gold)
    return {
        "hit": 1 if (uniq & gold) else 0,
        "prec": hits / len(got) if got else 0.0,
        "recall": len(uniq & gold) / len(gold) if gold else 0.0,
        "uniq": len(uniq),
        "k": len(got),
        "effect": (row.get("trace") or {}).get("technique_effect", "?"),
        "cc_echo": sum(1 for c in (row.get("retrieved_contexts") or [])
                       if context_text(c).strip().lower() == (row.get("user_input") or "").strip().lower())
        if row.get("advanced") == "contextual_compression" else 0,
    }


def summarize(rows: dict[str, dict]) -> dict:
    scored = {sid: score_row(r) for sid, r in rows.items()}
    n = len(scored)
    if n == 0:
        raise SystemExit("빈 run")
    effects = Counter(s["effect"] for s in scored.values())
    return {
        "n": n,
        "k": max(s["k"] for s in scored.values()),
        "hit": sum(s["hit"] for s in scored.values()) / n,
        "prec": sum(s["prec"] for s in scored.values()) / n,
        "recall": sum(s["recall"] for s in scored.values()) / n,
        "uniq": sum(s["uniq"] for s in scored.values()) / n,
        "effects": effects,
        "per_query": scored,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """b, c = 갈린 두 방향의 건수. 양측 정확 이항 검정."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2 * tail)


def fmt_effects(effects: Counter, n: int) -> str:
    order = ["applied", "noop", "fallback", "not_applicable"]
    parts = [f"{e[:4]} {effects.get(e, 0) / n:4.0%}" for e in order if effects.get(e)]
    return " · ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="scifact_<mode>.jsonl 들이 있는 디렉터리")
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--pool", help="후보 풀 천장용 none run JSONL (top_k 를 넓힌 것)")
    ap.add_argument("--decidable", metavar="GATE_JSONL",
                    help="이 게이트 결과 행의 gold 가 SUPPORTS/CONTRADICTS 인 문항만 센다 (SciFact)")
    args = ap.parse_args()

    keep = load_decidable_ids(args.decidable) if args.decidable else None
    def restrict(rows: dict[str, dict]) -> dict[str, dict]:
        return {s: r for s, r in rows.items() if s in keep} if keep is not None else rows

    runs = {}
    for name in sorted(os.listdir(args.dir)):
        if not name.startswith(f"{args.dataset}_") or not name.endswith(".jsonl"):
            continue
        mode = name[len(args.dataset) + 1 : -len(".jsonl")]
        runs[mode] = summarize(restrict(load_rows(os.path.join(args.dir, name))))

    if not runs:
        print(f"{args.dir} 에 {args.dataset}_*.jsonl 없음", file=sys.stderr)
        return 1

    order = ["none", "rerank", "mmr", "query_rewrite", "hyde", "contextual_compression"]
    modes = sorted(runs, key=lambda m: (order.index(m) if m in order else 99, m))

    if keep is not None:
        print(f"[판정가능 문항만 — NOT_ENOUGH_INFO 제외, {len(keep)}건 기준]")
    print(f"{'모드':24s} {'n':>4s} {'hit@k':>7s} {'prec@k':>7s} {'recall':>7s} {'uniq':>5s}   effect")
    print("─" * 78)
    for mode in modes:
        s = runs[mode]
        print(
            f"{mode:24s} {s['n']:4d} {s['hit']:7.1%} {s['prec']:7.1%} {s['recall']:7.1%} "
            f"{s['uniq']:5.2f}   {fmt_effects(s['effects'], s['n'])}"
        )

    if "contextual_compression" in runs:
        pq = runs["contextual_compression"]["per_query"]
        n = len(pq)
        echo = sum(s["cc_echo"] for s in pq.values())
        kept = Counter(s["k"] for s in pq.values())
        print("─" * 78)
        print(f"{'CC 압축 결과':24s} 질문 복사 칸 {echo}개 · 압축 후 남은 문서 수 "
              + " ".join(f"{k}개:{kept.get(k, 0) / n:.0%}" for k in range(0, 4)))
        print("  (질문과 같거나 8단어 미만인 칸은 비운 것으로 세었다 — 위 hit@k 에 반영)")

    if args.pool:
        pool = summarize(restrict(load_rows(args.pool)))
        print("─" * 78)
        print(
            f"{'후보 풀 (none, k=' + str(pool['k']) + ')':24s} {pool['n']:4d} {pool['hit']:7.1%} "
            f"{'':7s} {pool['recall']:7.1%}"
        )
        if "none" in runs:
            gap = pool["hit"] - runs["none"]["hit"]
            print(f"  → rerank·mmr 이 올릴 수 있는 hit@{runs['none']['k']} 의 상한: +{gap:.1%}p")

    if "none" in runs and len(modes) > 1:
        base = runs["none"]["per_query"]
        print()
        print(f"{'none 대비 (짝지어)':24s} {'Δhit':>7s} {'갈림':>6s} {'+':>4s} {'−':>4s} {'McNemar p':>10s}")
        print("─" * 78)
        for mode in modes:
            if mode == "none":
                continue
            other = runs[mode]["per_query"]
            common = [sid for sid in base if sid in other]
            gain = sum(1 for sid in common if not base[sid]["hit"] and other[sid]["hit"])
            loss = sum(1 for sid in common if base[sid]["hit"] and not other[sid]["hit"])
            delta = (gain - loss) / len(common) if common else 0.0
            disc = (gain + loss) / len(common) if common else 0.0
            p = mcnemar_exact(loss, gain)
            print(f"{mode:24s} {delta:+7.1%} {disc:6.1%} {gain:4d} {loss:4d} {p:10.4f}")
        print()
        print("갈림 = hit 이 두 모드에서 다르게 나온 질의 비율. §9.5 의 검출 한계 표는 이 값으로 읽는다.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
