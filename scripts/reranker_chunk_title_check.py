#!/usr/bin/env python3
"""리랭커 입력 "청크 + 제목" 확인 — 구현할 방식 그대로를 PyTorch 원본으로 먼저 잰다.

    ../edge_rag_server/.venv/bin/python scripts/reranker_chunk_title_check.py

입력 구성 진단(reranker_input_diagnostic.py)은 청크·제목 없음 / 문서·제목 없음 / 문서·제목+본문
셋을 쟀다. 고칠 방식은 "청크마다 그 문서의 제목을 앞에 붙이기"(BEIR 의 (title + " " + text).strip()
규칙)라 직접 잰 적이 없다. SciFact 상위 100청크에서 nDCG@10 을 낸다.
"""
import json
import os
import sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reranker_input_diagnostic import corpus, score  # noqa: E402
from reranker_sanity_report import ndcg10, qrels  # noqa: E402

ROOT = os.path.join(HERE, "..")


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
    model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").to(device).eval()
    ds = "scifact"
    rel, docs = qrels(ds), corpus(ds)
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "reports", "reranker-sanity-pc", f"{ds}_dense100.jsonl"))]
    vals = []
    for r in rows:
        sid = str(r["sample_id"])
        if sid not in rel:
            continue
        ids = [str(x) for x in r["retrieved_doc_ids"]]
        texts = [(docs[d][0] + " " + t).strip() for d, t in zip(ids, r["retrieved_contexts"])]
        s = score(model, tok, r["user_input"], texts, device)
        vals.append(ndcg10([ids[i] for i in sorted(range(len(s)), key=lambda i: -s[i])], rel[sid]))
    print(f"SciFact 청크+제목 nDCG@10 = {sum(vals) / len(vals):.3f} ({len(vals)}질의)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
