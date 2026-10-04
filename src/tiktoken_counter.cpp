#include "tiktoken_counter.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace rag {

namespace {

struct CodepointRange {
  uint32_t first;
  uint32_t last;
};

#include "unicode_ln_table.inc"

template <size_t N>
bool inRanges(const CodepointRange (&table)[N], const uint32_t cp) {
  const auto* it = std::upper_bound(std::begin(table), std::end(table), cp,
                                    [](const uint32_t value, const CodepointRange& r) { return value < r.first; });
  if (it == std::begin(table)) {
    return false;
  }
  --it;
  return cp >= it->first && cp <= it->last;
}

bool isLetter(const uint32_t cp) { return inRanges(kLetterRanges, cp); }
bool isNumber(const uint32_t cp) { return inRanges(kNumberRanges, cp); }

bool isSpace(const uint32_t cp) {
  return cp == ' ' || (cp >= 0x09 && cp <= 0x0D) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

struct Codepoint {
  uint32_t value;
  size_t begin;  // byte offset
  size_t end;
};

std::vector<Codepoint> decodeUtf8(const std::string& s) {
  std::vector<Codepoint> out;
  size_t i = 0;
  while (i < s.size()) {
    const auto c = static_cast<unsigned char>(s[i]);
    size_t len = 1;
    uint32_t cp = c;
    if (c >= 0xF0) {
      len = 4;
      cp = c & 0x07;
    } else if (c >= 0xE0) {
      len = 3;
      cp = c & 0x0F;
    } else if (c >= 0xC0) {
      len = 2;
      cp = c & 0x1F;
    }
    if (i + len > s.size()) {
      len = 1;
      cp = c;
    } else {
      for (size_t k = 1; k < len; ++k) {
        cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
      }
    }
    out.push_back({cp, i, i + len});
    i += len;
  }
  return out;
}

int base64Value(const char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::string base64Decode(const std::string& in) {
  std::string out;
  int buffer = 0;
  int bits = 0;
  for (const char c : in) {
    if (c == '=') {
      break;
    }
    const int v = base64Value(c);
    if (v < 0) {
      throw std::runtime_error("cl100k rank file: invalid base64");
    }
    buffer = (buffer << 6) | v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<char>((buffer >> bits) & 0xFF));
    }
  }
  return out;
}

bool isContractionTail(const std::vector<Codepoint>& cps, const size_t i, size_t& len) {
  // '(?i:[sdmt]|ll|ve|re) — i points at the apostrophe.
  const auto lower = [&](const size_t k) -> uint32_t {
    const uint32_t c = cps[k].value;
    return (c >= 'A' && c <= 'Z') ? c + 32 : c;
  };
  if (i + 1 >= cps.size()) {
    return false;
  }
  const uint32_t a = lower(i + 1);
  if (i + 2 < cps.size()) {
    const uint32_t b = lower(i + 2);
    if ((a == 'l' && b == 'l') || (a == 'v' && b == 'e') || (a == 'r' && b == 'e')) {
      len = 3;
      return true;
    }
  }
  if (a == 's' || a == 'd' || a == 'm' || a == 't') {
    len = 2;
    return true;
  }
  return false;
}

}  // namespace

Cl100kTokenCounter::Cl100kTokenCounter(const std::string& rank_file_path) {
  std::ifstream in(rank_file_path);
  if (!in) {
    throw std::runtime_error("Failed to open cl100k rank file: " + rank_file_path);
  }
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const size_t sp = line.find(' ');
    if (sp == std::string::npos) {
      throw std::runtime_error("cl100k rank file: malformed line");
    }
    ranks_.emplace(base64Decode(line.substr(0, sp)), std::stoi(line.substr(sp + 1)));
  }
  if (ranks_.size() != 100256) {
    throw std::runtime_error("cl100k rank file: expected 100256 ranks, got " + std::to_string(ranks_.size()));
  }
}

size_t Cl100kTokenCounter::bytePairCount(const std::string& piece) const {
  if (piece.empty()) {
    return 0;
  }
  if (ranks_.count(piece) != 0) {
    return 1;
  }
  // tiktoken _byte_pair_merge: repeatedly merge the adjacent pair whose joined
  // bytes have the lowest rank; ties go to the leftmost pair.
  std::vector<size_t> bounds(piece.size() + 1);
  for (size_t i = 0; i <= piece.size(); ++i) {
    bounds[i] = i;
  }
  while (bounds.size() > 2) {
    int best_rank = std::numeric_limits<int>::max();
    size_t best = 0;
    for (size_t i = 0; i + 2 < bounds.size(); ++i) {
      const auto it = ranks_.find(piece.substr(bounds[i], bounds[i + 2] - bounds[i]));
      if (it != ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best = i;
      }
    }
    if (best_rank == std::numeric_limits<int>::max()) {
      break;
    }
    bounds.erase(bounds.begin() + static_cast<std::ptrdiff_t>(best) + 1);
  }
  return bounds.size() - 1;
}

size_t Cl100kTokenCounter::count(const std::string& word) const {
  const std::vector<Codepoint> cps = decodeUtf8(word);
  for (const auto& c : cps) {
    if (isSpace(c.value)) {
      throw std::runtime_error("Cl100kTokenCounter::count expects a single whitespace-free word");
    }
  }
  // The cl100k pre-tokenizer, restricted to whitespace-free input:
  //   '(?i:[sdmt]|ll|ve|re) | [^\r\n\p{L}\p{N}]?+\p{L}++ | \p{N}{1,3}+ | [^\s\p{L}\p{N}]++
  size_t total = 0;
  size_t i = 0;
  while (i < cps.size()) {
    size_t j = i;
    size_t len = 0;
    if (cps[i].value == '\'' && isContractionTail(cps, i, len)) {
      j = i + len;
    } else if (isLetter(cps[i].value) ||
               (!isNumber(cps[i].value) && i + 1 < cps.size() && isLetter(cps[i + 1].value))) {
      j = isLetter(cps[i].value) ? i : i + 1;
      while (j < cps.size() && isLetter(cps[j].value)) {
        ++j;
      }
    } else if (isNumber(cps[i].value)) {
      while (j < cps.size() && j - i < 3 && isNumber(cps[j].value)) {
        ++j;
      }
    } else {
      while (j < cps.size() && !isLetter(cps[j].value) && !isNumber(cps[j].value)) {
        ++j;
      }
    }
    total += bytePairCount(word.substr(cps[i].begin, cps[j - 1].end - cps[i].begin));
    i = j;
  }
  return total;
}

}  // namespace rag
