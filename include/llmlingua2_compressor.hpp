#pragma once

#include <memory>
#include <string>

namespace rag {

struct Llmlingua2Config {
  // ONNX export of microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank
  // (token classification: keep / drop per token) and its tokenizer.json.
  std::string model_path;
  std::string tokenizer_json_path;
  // cl100k_base.tiktoken — the word weights for the threshold (tiktoken_counter.hpp).
  std::string tiktoken_path;
  // Target fraction of tokens kept. 0.5 is compress_prompt_llmlingua2's default.
  double rate = 0.5;
  int n_threads = 1;
};

struct Llmlingua2Result {
  std::string text;
  int words_in = 0;
  int words_kept = 0;
  int model_tokens = 0;
};

// LLMLingua-2 (Pan et al., Findings of ACL 2024), token-level filter only — the
// path compress_prompt_llmlingua2 takes with its defaults (rate 0.5, no force
// tokens, no context-level filter, token_to_word "mean"). Ported line for line
// from llmlingua 0.2.2 PromptCompressor: split the text into ≤510-token chunks
// at "." boundaries, score every WordPiece token with the classifier, average
// the keep-probability over each word's pieces, weight each word by its cl100k
// token count, keep the words above the (100·(1−rate)+1)-th percentile, and
// rejoin them through the WordPiece decoder with cleanup.
//
// A dedicated small encoder, not the generator: this is the compressor the
// review asked for to separate "compression hurts" from "the 4B is a bad
// extractor" (Contextual Compression asks the generator itself). Checked against
// the official package on SciFact/FiQA chunks — scripts/llmlingua2_reference.py.
class Llmlingua2Compressor {
 public:
  explicit Llmlingua2Compressor(const Llmlingua2Config& config);
  ~Llmlingua2Compressor();
  Llmlingua2Compressor(const Llmlingua2Compressor&) = delete;
  Llmlingua2Compressor& operator=(const Llmlingua2Compressor&) = delete;

  Llmlingua2Result compress(const std::string& text) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rag
