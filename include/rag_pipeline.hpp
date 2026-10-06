#pragma once

#include <functional>
#include <string>
#include <vector>

#include "advanced_mode.hpp"
#include "generator.hpp"
#include "prompt_builder.hpp"
#include "config.hpp"
#include "context_source.hpp"
#include "retriever.hpp"
#include "sentence_window.hpp"
#include "types.hpp"

namespace rag {

class BgeReranker;
class Llmlingua2Compressor;

struct ContextOverride {
  ContextSource source = ContextSource::Retrieved;
  std::vector<OracleContext> oracle_contexts;
  // OracleNoisy / GoldFirst / GoldLast: the gold document ids (qrels). The
  // pipeline retrieves as normal; OracleNoisy then swaps the last slot for the
  // first gold document's best-matching chunk if none made the top_k, and the
  // Gold* sources move the gold chunks to the front or back.
  std::vector<std::string> oracle_doc_ids;
};

class RagPipeline {
 public:
  // `generator` may be null for a retrieval-only run of a mode that never calls
  // it (see advancedModeUsesGenerator); run() throws if a mode needs one.
  RagPipeline(const Retriever& retriever,
              const PromptBuilder& prompt_builder,
              const Generator* generator,
              int top_k,
              int rerank_candidate_k,
              const BgeReranker* bge_reranker = nullptr,
              std::vector<DocumentSentence> sentences = {},
              int sentence_window_size = 1,
              HydeConfig hyde = {},
              std::string hyde_prompt_template = "",
              MmrConfig mmr = {},
              const Llmlingua2Compressor* llmlingua2 = nullptr);

  // on_token, when set, streams the final answer generation token-by-token.
  // Advanced-mode transform generations (HyDE, query rewrite, etc.) are never
  // streamed through this callback.
  using TokenCallback = std::function<void(const std::string&)>;

  // `context` selects the floor (closed_book) / ceiling (oracle) baselines
  // described in docs/archive/measurement_plan.md. Both skip retrieval, and with it the
  // transforms that exist only to change what retrieval returns.
  // `retrieval_only` skips the final answer and nothing else: query_rewrite,
  // hyde and contextual_compression still run their auxiliary generations
  // because for those modes that *is* the retrieval step. What it saves is the
  // one call whose output no retrieval metric reads.
  RagResult run(const std::string& query,
                AdvancedMode advanced = AdvancedMode::None,
                const TokenCallback& on_token = nullptr,
                const ContextOverride& context = {},
                bool retrieval_only = false) const;

 private:
  const Retriever* retriever_;
  const PromptBuilder* prompt_builder_;
  const Generator* generator_;
  const BgeReranker* bge_reranker_;
  int top_k_;
  int rerank_candidate_k_;
  int sentence_window_size_;
  HydeConfig hyde_;
  std::string hyde_prompt_template_;
  MmrConfig mmr_;
  const Llmlingua2Compressor* llmlingua2_;
  // Owns the sentence store; sentence_index_ points into it, so the vector must
  // outlive the index and must not be reallocated after construction.
  std::vector<DocumentSentence> sentences_;
  SentenceIndex sentence_index_;
};

}  // namespace rag
