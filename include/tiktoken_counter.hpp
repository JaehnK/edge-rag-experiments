#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>

namespace rag {

// Counts cl100k_base (tiktoken, gpt-3.5/4) tokens in a string.
//
// LLMLingua-2 weights every word by its cl100k token count when it sets the
// keep/drop threshold (llmlingua PromptCompressor.__compress: one probability
// per tiktoken token, then a percentile). Counting every word as one token
// instead changed ~8% of the kept words on SciFact/FiQA chunks, so the count is
// reproduced exactly: the cl100k pre-tokenizer split, then byte-pair merging by
// rank over the official rank file (sha256 223921b7...).
//
// Only the split rules that a whitespace-free word can reach are implemented —
// LLMLingua-2 asks for the count of single BERT words, never of running text.
// Input with whitespace is rejected rather than silently mis-split.
class Cl100kTokenCounter {
 public:
  explicit Cl100kTokenCounter(const std::string& rank_file_path);

  size_t count(const std::string& word) const;

 private:
  size_t bytePairCount(const std::string& piece) const;

  std::unordered_map<std::string, int> ranks_;
};

}  // namespace rag
