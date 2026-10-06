#!/usr/bin/env python3
"""리랭커 입력 구성 진단 — B5 에서 재정렬이 공개값에 못 미친 원인을 가른다.

    ../edge_rag_server/.venv/bin/python scripts/reranker_input_diagnostic.py

B5 결과(2026-10-05): 재정렬(후보 100)이 SciFact 에서 dense 와 차이가 없고(0.665 대 0.653)
FiQA 에서 더 나빴다(0.332 대 0.377). 공개값(SciFact 0.7232, FiQA 0.3591)과도 떨어진다.
C++ 점수는 PyTorch 원본과 같으므로(600쌍 r=1.000) 남은 후보는 **입력 구성**이다:

- 우리 인덱스의 청크는 **제목 없이 본문만** 담는다(BEIR·MTEB 표준은 제목 + 본문).
- 우리는 256토큰 **청크**를 재정렬한다(공개 평가는 보통 문서 전체, 512토큰에서 자름).

같은 dense 상위 100청크 후보에서 리랭커 입력만 바꿔 nDCG@10 을 비교한다(PyTorch 원본, GPU).

  A. 청크, 제목 없음 — 우리 파이프라인 (C++ 결과와 같아야 한다)
  B. 문서 전체, 제목 없음
  C. 문서 전체, 제목 + 본문 — BEIR 식

후보 문서 = 상위 100청크가 가리키는 문서(처음 나온 순서). 결과는 표로 찍는다.
"""
from __future__ import annotations

import json
import math
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
D = os.path.join(ROOT, "reports", "reranker-sanity-pc")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reranker_sanity_report import ndcg10, qrels  # noqa: E402


def corpus(ds: str) -> dict[str, tuple[str, str]]:
    out = {}
    with open(os.path.join(ROOT, "data", "beir", f"{ds}_corpus", "corpus.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            out[str(d["_id"])] = (d.get("title") or "", d.get("text") or "")
    return out


@torch.no_grad()
def score(model, tok, query: str, passages: list[str], device: str) -> list[float]:
    out = []
    for i in range(0, len(passages), 32):
        batch = passages[i : i + 32]
        enc = tok([query] * len(batch), batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out.extend(model(**enc).logits.view(-1).float().cpu().tolist())
    return out


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
    model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").to(device).eval()
    print(f"device={device}\n")
    print("| 데이터셋 | dense (청크 순서) | A. 청크·제목 없음 | B. 문서·제목 없음 | C. 문서·제목+본문 | 제목 있는 문서 비율 |")
    print("|---|---|---|---|---|---|")
    for ds in ("scifact", "fiqa"):
        rel = qrels(ds)
        docs = corpus(ds)
        rows = [json.loads(l) for l in open(os.path.join(D, f"{ds}_dense100.jsonl"))]
        res = {k: [] for k in ("dense", "A", "B", "C")}
        for r in rows:
            sid = str(r["sample_id"])
            if sid not in rel:
                continue
            q = r["user_input"]
            chunk_docs = [str(x) for x in r["retrieved_doc_ids"]]
            res["dense"].append(ndcg10(chunk_docs, rel[sid]))
            # A: 청크 그대로 재정렬 → 문서로 접기
            sa = score(model, tok, q, r["retrieved_contexts"], device)
            order = [chunk_docs[i] for i in sorted(range(len(sa)), key=lambda i: -sa[i])]
            res["A"].append(ndcg10(order, rel[sid]))
            # B, C: 후보 문서 단위
            cand = list(dict.fromkeys(chunk_docs))
            for key, text_of in (("B", lambda d: docs[d][1]), ("C", lambda d: (docs[d][0] + " " + docs[d][1]).strip())):
                s = score(model, tok, q, [text_of(d) for d in cand], device)
                order = [cand[i] for i in sorted(range(len(s)), key=lambda i: -s[i])]
                res[key].append(ndcg10(order, rel[sid]))
        titled = sum(1 for t, _ in docs.values() if t.strip()) / len(docs)
        m = {k: sum(v) / len(v) for k, v in res.items()}
        print(f"| {ds} ({len(res['dense'])}) | {m['dense']:.3f} | {m['A']:.3f} | {m['B']:.3f} | {m['C']:.3f} | {titled:.0%} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
