#!/usr/bin/env bash
# advanced=llmlingua2 의 압축기를 받는다 — PC 에서 실행하고 결과물을 파이로 보낸다.
#
#   PYTHON=<torch·transformers·onnx 가 깔린 python> bash scripts/setup_llmlingua2.sh
#
# 모델은 microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank 를 리비전으로
# 고정해 받고, ONNX 로 내보내 파이토치 출력과 대조한다. 같은 LLMLingua-2 의 큰 판
# (xlm-roberta-large, 560M, fp32 2.2GB)은 파이에서 Qwen3-4B(5.3GB)와 함께 8GB 에 들어가지
# 않아 작은 판을 쓴다. 토큰 가중치용 cl100k_base.tiktoken 도 공식 해시로 대조한다.
# 디렉터리 이름은 원래 모델 이름 그대로다 — 공식 패키지가 이름으로 토크나이저 규칙을
# 고르므로, 기준 출력(scripts/llmlingua2_reference.py)도 이 디렉터리를 그대로 쓴다.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python3}"
REPO=microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank
REV=5f0c82792b7ea14c6484e015b6a072009496b7f2
DIR=models/llmlingua-2-bert-base-multilingual-cased-meetingbank
mkdir -p "$DIR"
for f in config.json model.safetensors special_tokens_map.json tokenizer.json tokenizer_config.json vocab.txt; do
  [ -s "$DIR/$f" ] || curl -sfL -o "$DIR/$f" "https://huggingface.co/$REPO/resolve/$REV/$f"
done
echo "22b9ecde52fec5c97e8c54a293be768727df95a81c6c8dccb03f262a50c58324  $DIR/model.safetensors" | sha256sum -c -

TIK="$DIR/cl100k_base.tiktoken"
[ -s "$TIK" ] || curl -sfL -o "$TIK" https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken
echo "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7  $TIK" | sha256sum -c -

"$PYTHON" - "$DIR" <<'PY'
import sys
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

d = sys.argv[1]
tok = AutoTokenizer.from_pretrained(d)
model = AutoModelForTokenClassification.from_pretrained(d).eval()
enc = tok("The quick brown fox jumps over the lazy dog. Héllo wörld 東京.", return_tensors="pt")
with torch.no_grad():
    torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), f"{d}/model.onnx",
                      input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["logits"],
                      dynamic_axes={k: {0: "b", 1: "s"} for k in ["input_ids", "attention_mask", "token_type_ids", "logits"]},
                      opset_version=17, dynamo=False)
    ref = model(**enc).logits.numpy()
out = ort.InferenceSession(f"{d}/model.onnx").run(None, {k: v.numpy() for k, v in enc.items()})[0]
diff = float(np.abs(out - ref).max())
print(f"[ok] ONNX 대 파이토치 로짓 최대차 {diff:.2e}")
assert diff < 1e-4
PY
sha256sum "$DIR/model.onnx"
