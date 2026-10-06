# C++ 리랭커 점수(reports/reranker-sanity-pc/fiqa_rerank.jsonl)와 PyTorch 원본 점수를 넓게 대조한다 — FiQA 20질의 × 상위 30청크.
# 실행: ../edge_rag_server/.venv/bin/python scripts/reranker_torch_equivalence.py (HF 캐시의 BAAI/bge-reranker-base)
import json, random, sys
import numpy as np, torch
from scipy.stats import spearmanr, pearsonr
from transformers import AutoTokenizer, AutoModelForSequenceClassification
rows = [json.loads(l) for l in open('reports/reranker-sanity-pc/fiqa_rerank.jsonl')]
random.seed(42); rows = random.sample(rows, 20)
tok = AutoTokenizer.from_pretrained('BAAI/bge-reranker-base')
model = AutoModelForSequenceClassification.from_pretrained('BAAI/bge-reranker-base').eval()
torch.set_num_threads(4)
cpp, ref, same_order = [], [], 0
for r in rows:
    q = r['retrieval_query'] if 'retrieval_query' in r else r['user_input']
    q = r['user_input']
    texts, scores = r['retrieved_contexts'], r['retrieved_rerank_scores']
    with torch.no_grad():
        enc = tok([q] * len(texts), texts, padding=True, truncation=True, max_length=512, return_tensors='pt')
        s = model(**enc).logits.view(-1).float().numpy()
    cpp.extend(scores); ref.extend(s.tolist())
    same_order += int(list(np.argsort(-np.array(scores))) == list(np.argsort(-s)))
cpp, ref = np.array(cpp, dtype=float), np.array(ref)
print(f"쌍 {len(cpp)}  Pearson {pearsonr(cpp, ref)[0]:.6f}  Spearman {spearmanr(cpp, ref)[0]:.6f}  최대 절대차 {np.abs(cpp-ref).max():.4f}  평균 절대차 {np.abs(cpp-ref).mean():.5f}")
print(f"질의 안 30청크 순서 완전 일치 {same_order}/20")
