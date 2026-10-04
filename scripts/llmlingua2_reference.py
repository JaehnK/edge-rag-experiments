#!/usr/bin/env python3
"""LLMLingua-2 기준 출력 — C++ 구현(src/llmlingua2_compressor.cpp)을 대조하는 정답지.

    <llmlingua 가 깔린 python> scripts/llmlingua2_reference.py IN.jsonl OUT.jsonl

IN 의 각 행은 {"id": ..., "text": ...}. 공식 패키지(llmlingua, Microsoft)의
compress_prompt_llmlingua2 를 문서 하나씩 기본값(rate 0.5, force_tokens 없음,
token_to_word mean)으로 부른다. 모델은 고정 리비전을 받아 둔 로컬 디렉터리다 — 패키지가
모델 이름에 "bert-base-multilingual-cased" 가 들어 있는지로 토크나이저 규칙을 고르므로
디렉터리 이름을 원래 모델 이름 그대로 둔다.

출력 행: {"id", "compressed", "compressed_unit_weight"}. 두 번째는 문턱을 잡을 때 단어마다
tiktoken(cl100k) 토큰 수 대신 1 을 가중치로 쓴 결과다. C++ 에는 tiktoken 이 없어 이 근사를
쓰므로, 근사가 원본과 얼마나 같은 단어를 남기는지를 함께 잰다.
"""
import json
import sys

import tiktoken
from llmlingua import PromptCompressor

MODEL = "models/llmlingua-2-bert-base-multilingual-cased-meetingbank"


class UnitWeight:
    """tiktoken 자리에 끼워 넣는 대역 — 모든 단어를 토큰 1개로 센다."""

    @staticmethod
    def encode(_word):
        return [0]


def main() -> None:
    src, dst = sys.argv[1], sys.argv[2]
    comp = PromptCompressor(model_name=MODEL, use_llmlingua2=True, device_map="cpu")
    real = tiktoken.encoding_for_model("gpt-3.5-turbo")
    with open(src, encoding="utf-8") as fh, open(dst, "w", encoding="utf-8") as out:
        for line in fh:
            r = json.loads(line)
            comp.oai_tokenizer = real
            a = comp.compress_prompt_llmlingua2([r["text"]], rate=0.5)["compressed_prompt"]
            comp.oai_tokenizer = UnitWeight()
            b = comp.compress_prompt_llmlingua2([r["text"]], rate=0.5)["compressed_prompt"]
            out.write(json.dumps({"id": r["id"], "compressed": a, "compressed_unit_weight": b},
                                 ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
