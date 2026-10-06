#!/usr/bin/env python3
"""C++ 리랭커(제목 포함 입력) 점수를 PyTorch 원본과 대조한다 — B7 절차 (1).

    ../edge_rag_server/.venv/bin/python scripts/rerank_title_equivalence.py <C++ 출력 JSONL>

C++ 출력의 retrieved_contexts 는 프롬프트용 본문(제목 없음)이고 점수는 제목을 붙여 매긴 것이다.
같은 규칙((title + " " + text).strip())으로 PyTorch 점수를 내서 비교한다.
"""
import json
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from reranker_input_diagnostic import corpus, score  # noqa: E402


def main() -> int:
    rows = [json.loads(l) for l in open(sys.argv[1])]
    docs = corpus("scifact")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("BAAI/bge-reranker-base")
    model = AutoModelForSequenceClassification.from_pretrained("BAAI/bge-reranker-base").to(device).eval()
    cpp, ref, same = [], [], 0
    for r in rows:
        ids = [str(x) for x in r["retrieved_doc_ids"]]
        passages = [(docs[d][0] + " " + t).strip() for d, t in zip(ids, r["retrieved_contexts"])]
        s = score(model, tok, r["user_input"], passages, device)
        c = [float(x) for x in r["retrieved_rerank_scores"]]
        cpp.extend(c)
        ref.extend(s)
        same += int(list(np.argsort(-np.array(c))) == list(np.argsort(-np.array(s))))
    cpp, ref = np.array(cpp), np.array(ref)
    print(f"쌍 {len(cpp)}  Pearson {pearsonr(cpp, ref)[0]:.6f}  평균 절대차 {np.abs(cpp - ref).mean():.5f}  "
          f"최대 절대차 {np.abs(cpp - ref).max():.4f}  순서 완전 일치 {same}/{len(rows)}")
    # 프롬프트 본문에 제목이 섞이지 않았는지
    leaked = sum(1 for r in rows for d, t in zip(r["retrieved_doc_ids"], r["retrieved_contexts"])
                 if docs[str(d)][0] and t.startswith(docs[str(d)][0]))
    print(f"프롬프트 본문이 제목으로 시작하는 청크 {leaked} (0 이어야 한다)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
