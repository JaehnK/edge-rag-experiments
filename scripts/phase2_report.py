#!/usr/bin/env python3
"""Phase 2 run(답변 생성 포함)을 두 층위로 집계한다 — SciFact.

`rag_query` 배치 모드가 남긴 JSONL 을 모드별로 읽어 행마다

    검색 층위   hit@3          정답 문서가 프롬프트에 들어갔는가 (retrieval_report 와 같은 규칙)
    생성 층위   정답 여부       response 에서 판정을 뽑아 gold 와 대조

를 내고, 모드별 정확도·macro-F1·형식 준수율과 none 대비 짝지어 비교(McNemar)를
찍는다. 두 층위를 같은 행에서 내는 이유가 이 스크립트의 존재 이유다 — 답변이
바뀌었을 때 검색이 바뀌어서인지, 같은 컨텍스트를 모델이 다르게 읽어서인지를
행 단위로 가를 수 있어야 한다(연구 계획서 §6.5).

gold 라벨은 게이트 결과 행의 `gold` 에서 읽는다(`--gate`). 게이트 요약이 있으면
무맥락·정답근거 정확도를 바닥·천장으로 같이 찍는다.

판정 파싱은 scripts/scifact_gate.py 와 같다: JSON 먼저, 실패하면 라벨 토큰,
둘 다 실패하면 fail 로 세고 오답 처리한다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval_report import surviving_doc_ids  # noqa: E402

LABELS = ("SUPPORTS", "CONTRADICTS", "NOT_ENOUGH_INFO")
MODE_ORDER = ["none", "oracle_noisy", "rerank", "mmr", "query_rewrite", "hyde", "contextual_compression", "llmlingua2"]


def parse_verdict(answer: str):
    text = (answer or "").strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            verdict = json.loads(match.group(0)).get("verdict", "")
            if verdict in LABELS:
                return verdict, "json"
        except (ValueError, AttributeError):
            pass
    for label in ("NOT_ENOUGH_INFO", "CONTRADICTS", "SUPPORTS"):
        if label in text:
            return label, "regex"
    return None, "fail"


def normalize_gold(value: str) -> str:
    v = str(value).upper()
    if v.startswith("SUPPORT"):
        return "SUPPORTS"
    if v.startswith("CONTRADICT"):
        return "CONTRADICTS"
    return "NOT_ENOUGH_INFO"


def load_gold(gate_jsonl: str) -> dict[str, str]:
    gold = {}
    with open(gate_jsonl, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            gold[str(row["sample_id"])] = normalize_gold(row["gold"])
    return gold


def load_rows(path: str) -> dict[str, dict]:
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                rows[str(row["sample_id"])] = row
    return rows


def macro_f1(pairs: list[tuple[str, str | None]]) -> float:
    f1s = []
    for label in LABELS:
        tp = sum(1 for g, p in pairs if g == label and p == label)
        fp = sum(1 for g, p in pairs if g != label and p == label)
        fn = sum(1 for g, p in pairs if g == label and p != label)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return sum(f1s) / len(f1s)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2**n))


def score_mode(rows: dict[str, dict], gold: dict[str, str], ids: list[str]) -> dict:
    per = {}
    for sid in ids:
        row = rows[sid]
        pred, how = parse_verdict(row.get("response", ""))
        gold_ids = set(map(str, row.get("qrel_doc_ids") or []))
        per[sid] = {
            "hit": int(bool(set(surviving_doc_ids(row)) & gold_ids)),
            "correct": int(pred == gold[sid]),
            "pred": pred,
            "how": how,
            "gen_ms": (row.get("trace") or {}).get("latency_ms", {}).get("generation", 0),
            "total_ms": (row.get("trace") or {}).get("latency_ms", {}).get("total", 0),
        }
    n = len(per)
    pairs = [(gold[s], per[s]["pred"]) for s in ids]
    return {
        "n": n,
        "hit": sum(p["hit"] for p in per.values()) / n,
        "acc": sum(p["correct"] for p in per.values()) / n,
        "f1": macro_f1(pairs),
        "fmt": Counter(p["how"] for p in per.values()),
        "total_s": sum(p["total_ms"] for p in per.values()) / n / 1000,
        "per": per,
    }


def paired(base: dict, other: dict, key: str, ids: list[str]) -> tuple[int, int, float]:
    gain = sum(1 for s in ids if not base[s][key] and other[s][key])
    loss = sum(1 for s in ids if base[s][key] and not other[s][key])
    return gain, loss, mcnemar_exact(loss, gain)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="scifact_<mode>.jsonl 들이 있는 디렉터리")
    ap.add_argument("--gate", required=True, help="gold 라벨을 읽을 게이트 결과 JSONL")
    ap.add_argument("--gate-summary-dir", help="무맥락·정답근거 요약(json)이 있는 디렉터리 — 바닥·천장 표시용")
    ap.add_argument("--decidable", action="store_true", help="NOT_ENOUGH_INFO 문항을 뺀다")
    args = ap.parse_args()

    gold = load_gold(args.gate)
    runs = {}
    for name in sorted(os.listdir(args.dir)):
        if name.startswith("scifact_") and name.endswith(".jsonl"):
            runs[name[len("scifact_") : -len(".jsonl")]] = load_rows(os.path.join(args.dir, name))
    if "none" not in runs:
        print("none run 이 없다", file=sys.stderr)
        return 1

    ids = [s for s in runs["none"] if s in gold and all(s in r for r in runs.values())]
    if args.decidable:
        ids = [s for s in ids if gold[s] != "NOT_ENOUGH_INFO"]
    modes = sorted(runs, key=lambda m: (MODE_ORDER.index(m) if m in MODE_ORDER else 99, m))
    scored = {m: score_mode(runs[m], gold, ids) for m in modes}

    print(f"[{'판정가능' if args.decidable else '전체'} {len(ids)}문항 · 모든 모드에 있는 행만]")
    if args.gate_summary_dir:
        for cond in ("closed_book", "oracle"):
            p = os.path.join(args.gate_summary_dir, f"qwen3-4b.{cond}.summary.json")
            if os.path.exists(p):
                s = json.load(open(p))
                key = "accuracy_decidable" if args.decidable else "accuracy"
                print(f"  게이트 {cond:12s} 정확도 {s.get(key, float('nan')):.1%}   (바닥/천장)")
    print()
    print(f"{'모드':24s} {'hit@3':>7s} {'정확도':>7s} {'macro-F1':>9s} {'형식(json/regex/fail)':>22s} {'초/질의':>8s}")
    print("─" * 84)
    for m in modes:
        s = scored[m]
        fmt = f"{s['fmt'].get('json',0)}/{s['fmt'].get('regex',0)}/{s['fmt'].get('fail',0)}"
        print(f"{m:24s} {s['hit']:7.1%} {s['acc']:7.1%} {s['f1']:9.3f} {fmt:>22s} {s['total_s']:8.1f}")

    print()
    print(f"{'none 대비 (짝지어)':24s} {'Δhit@3':>8s} {'+/−':>8s} {'p':>7s}   {'Δ정확도':>8s} {'+/−':>8s} {'p':>7s}")
    print("─" * 84)
    base = scored["none"]["per"]
    for m in modes:
        if m == "none":
            continue
        other = scored[m]["per"]
        gh, lh, ph = paired(base, other, "hit", ids)
        gc, lc, pc = paired(base, other, "correct", ids)
        print(f"{m:24s} {(gh-lh)/len(ids):+8.1%} {f'{gh}/{lh}':>8s} {ph:7.3f}   {(gc-lc)/len(ids):+8.1%} {f'{gc}/{lc}':>8s} {pc:7.3f}")

    # 검색이 바뀐 행에서만 답이 바뀌었는가 — 귀속의 핵심 표
    print()
    print("검색 변화 ↔ 답 변화 (none 대비, 행 단위)")
    print(f"{'모드':24s} {'검색↑답↑':>8s} {'검색↑답↓':>8s} {'검색↓답↑':>8s} {'검색↓답↓':>8s} {'검색=답변화':>10s}")
    print("─" * 84)
    for m in modes:
        if m == "none":
            continue
        other = scored[m]["per"]
        c = Counter()
        for s in ids:
            dh = other[s]["hit"] - base[s]["hit"]
            dc = other[s]["correct"] - base[s]["correct"]
            if dh > 0 and dc > 0: c["uu"] += 1
            elif dh > 0 and dc < 0: c["ud"] += 1
            elif dh < 0 and dc > 0: c["du"] += 1
            elif dh < 0 and dc < 0: c["dd"] += 1
            elif dh == 0 and dc != 0: c["same"] += 1
        print(f"{m:24s} {c['uu']:8d} {c['ud']:8d} {c['du']:8d} {c['dd']:8d} {c['same']:10d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
