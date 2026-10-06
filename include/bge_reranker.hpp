#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "config.hpp"
#include "types.hpp"

namespace rag {

class BgeReranker {
 public:
  explicit BgeReranker(const RerankerConfig& config);
  ~BgeReranker();

  BgeReranker(const BgeReranker&) = delete;
  BgeReranker& operator=(const BgeReranker&) = delete;

  std::vector<RetrievedChunk> rerank(const std::string& query,
                                     const std::vector<RetrievedChunk>& candidates,
                                     int top_k) const;

  // Score each chunk as "<document title> <chunk text>" (reranker_input.hpp).
  // Titles only feed the score: the chunks handed back keep their own text, so
  // the generator prompt does not change.
  void setDocTitles(std::unordered_map<std::string, std::string> titles);
  bool usesTitles() const { return uses_titles_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::unordered_map<std::string, std::string> doc_titles_;
  bool uses_titles_ = false;
};

}  // namespace rag
