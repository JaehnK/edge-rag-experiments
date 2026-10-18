# B2 — C++ 임베더(bge-small-en-v1.5, CLS 풀링·질의 지시문·512)를 sentence-transformers 원본과 대조한다.
# 실행: ../edge_rag_server/.venv/bin/python -I scripts/embedder_torch_equivalence.py (HF 캐시의 BAAI/bge-small-en-v1.5 @5c38ec7)
#
# 문서 쪽: faiss.index 에 저장된 벡터(IndexFlatIP 는 압축 없이 float32 를 끝에 이어 쓴다)를 청크 500개에서
#          원본 임베딩과 코사인으로 비교한다. 512 토큰을 넘는 청크(잘림 경로)는 전부 넣는다.
# 질의 쪽: 질의 벡터는 파일에 남지 않으므로, 검색 전용 run 의 retrieved_scores(질의·청크 내적)를
#          원본으로 다시 계산해 비교한다. 지시문이 빠지거나 문서에 붙으면 여기서 어긋난다.
import json, os, random, sys
import numpy as np, torch
from sentence_transformers import SentenceTransformer

REV = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
PREFIX = 'Represent this sentence for searching relevant passages: '
IDX = 'data/indexes/scifact_bgesmall/faiss.index'
CHUNKS = 'data/indexes/scifact_bgesmall/chunks.jsonl'
RUN = 'reports/b2-pc/scifact_none.jsonl'

torch.set_num_threads(8)
model = SentenceTransformer('BAAI/bge-small-en-v1.5', revision=REV, device='cpu')
model.max_seq_length = 512
assert model[1].get_config_dict()['pooling_mode'] == 'cls', '원본이 CLS 풀링이 아니다'

chunks = [json.loads(l) for l in open(CHUNKS)]
n, d = len(chunks), 384
raw = open(IDX, 'rb').read()
vecs = np.frombuffer(raw[len(raw) - n * d * 4:], dtype='<f4').reshape(n, d)
assert np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-3), '인덱스 끝 영역이 정규화된 벡터가 아니다'

tok = model.tokenizer
long_ids = [i for i, c in enumerate(chunks) if len(tok(c['text'])['input_ids']) > 512]
random.seed(42)
pick = sorted(set(long_ids) | set(random.sample(range(n), 500 - len(long_ids))))
ref = model.encode([chunks[i]['text'] for i in pick], normalize_embeddings=True, batch_size=32)
cos = (vecs[pick] * ref).sum(1)
print(f"문서 {len(pick)}청크(512 초과 {len(long_ids)} 포함)  코사인 최소 {cos.min():.6f}  평균 {cos.mean():.6f}")

rows = [json.loads(l) for l in open(RUN)]
random.seed(42)
rows = random.sample(rows, 50)
text_to_id = {}
for i, c in enumerate(chunks):
    text_to_id.setdefault(c['text'], i)
qref = model.encode([PREFIX + r['user_input'] for r in rows], normalize_embeddings=True)
qbare = model.encode([r['user_input'] for r in rows], normalize_embeddings=True)
cpp, with_prefix, without = [], [], []
for r, qv, qb in zip(rows, qref, qbare):
    for text, s in zip(r['retrieved_contexts'], r['retrieved_scores']):
        v = vecs[text_to_id[text if isinstance(text, str) else text['text']]]
        cpp.append(s); with_prefix.append(float(qv @ v)); without.append(float(qb @ v))
cpp, with_prefix, without = map(np.array, (cpp, with_prefix, without))
print(f"질의 {len(rows)}×3 점수  지시문 포함 원본과 최대 절대차 {np.abs(cpp - with_prefix).max():.6f}"
      f"  (지시문 없는 원본과는 {np.abs(cpp - without).max():.4f})")
ok = cos.min() > 0.9999 and np.abs(cpp - with_prefix).max() < 1e-3
print('판정:', '일치' if ok else '불일치')
sys.exit(0 if ok else 1)
