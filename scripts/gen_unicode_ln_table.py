#!/usr/bin/env python3
"""src/unicode_ln_table.inc 를 만든다 — \\p{L}(글자)·\\p{N}(숫자) 코드 포인트 구간표.

    python3 scripts/gen_unicode_ln_table.py > src/unicode_ln_table.inc

LLMLingua-2 의 압축 문턱은 단어마다 tiktoken(cl100k) 토큰 수를 가중치로 쓴다
(src/tiktoken_counter.cpp). cl100k 의 사전 분할 정규식이 \\p{L}·\\p{N} 를 쓰므로 C++ 에도
같은 분류가 필요한데, ICU 를 들이지 않으려고 Python unicodedata 에서 구간표를 뽑는다.
"""
import sys
import unicodedata


def ranges(pred):
    out, start = [], None
    for cp in range(sys.maxunicode + 1):
        ok = pred(unicodedata.category(chr(cp)))
        if ok and start is None:
            start = cp
        elif not ok and start is not None:
            out.append((start, cp - 1))
            start = None
    if start is not None:
        out.append((start, sys.maxunicode))
    return out


def emit(name, rs):
    print(f"// {len(rs)} ranges")
    print(f"constexpr CodepointRange {name}[] = {{")
    for a, b in rs:
        print(f"    {{0x{a:X}, 0x{b:X}}},")
    print("};")


print(f"// 자동 생성 — scripts/gen_unicode_ln_table.py (unicodedata {unicodedata.unidata_version}). 손으로 고치지 말 것.")
emit("kLetterRanges", ranges(lambda c: c.startswith("L")))
emit("kNumberRanges", ranges(lambda c: c.startswith("N")))
