#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "advanced_mode.hpp"
#include "context_source.hpp"

namespace rag {

struct Document {
  std::string id;
  std::string title;
  std::string text;
};

struct Chunk {
  int64_t chunk_id = -1;
  int doc_chunk_index = -1;
  int sentence_begin = -1;
  int sentence_end = -1;
  std::string doc_id;
  std::string text;
};

struct DocumentSentence {
  std::string doc_id;
  int sentence_index = -1;
  std::string text;
};

struct RetrievedChunk {
  Chunk chunk;
  float score = 0.0F;
  float rerank_score = 0.0F;
  bool has_rerank_score = false;
  // False for chunks that are not a retrieved passage — currently only the
  // merged chunk produced by contextual_compression, which has no retrieval
  // score and no document of its own. Serialization emits null instead of an
  // inherited score for these.
  bool has_retrieval_score = true;
};

struct RagResult {
  AdvancedMode advanced_mode = AdvancedMode::None;
  // Which baseline this row belongs to. Mixing closed_book or oracle rows into
  // a retrieved run's mean would compare a technique against a different
  // experiment.
  ContextSource context_source = ContextSource::Retrieved;
  std::string original_query;
  std::string retrieval_query;
  std::string prompt_body;
  std::string final_prompt;
  std::string prompt;  // Backward-compatible alias of final_prompt.
  std::string answer;
  int prompt_tokens_before_truncation = 0;
  int prompt_tokens = 0;
  int output_tokens = 0;
  // Tokens spent on auxiliary LLM calls (query_rewrite / hyde /
  // contextual_compression). These are real on-device work; leaving them out of
  // the accounting understated those modes' token cost, throughput, and energy.
  int aux_prompt_tokens = 0;
  int aux_output_tokens = 0;
  bool prompt_truncated = false;
  // True when the final answer was deliberately not generated. Retrieval
  // metrics need nothing past the contexts, and a row with an empty answer
  // must be distinguishable from one where generation ran and produced
  // nothing.
  bool generation_skipped = false;
  // OracleNoisy only: true when the gold chunk had to be inserted (retrieval
  // had missed it), false when retrieval already held gold and nothing changed.
  bool oracle_inserted = false;
  // GoldFirst / GoldLast only: 1-based slots the gold chunks held before and
  // after the reorder. Empty for every other source.
  std::vector<int> gold_positions_before;
  std::vector<int> gold_positions_after;
  // advanced=llmlingua2 only: words across all chunks before / after compression.
  int compression_words_in = 0;
  int compression_words_kept = 0;
  int64_t query_transform_ms = 0;
  int64_t retrieve_ms = 0;
  int64_t rerank_ms = 0;
  int64_t context_transform_ms = 0;
  int64_t prompt_build_ms = 0;
  int64_t generate_ms = 0;
  int64_t total_ms = 0;
  double output_tokens_per_sec = 0.0;
  // True when an advanced transform (query_rewrite / hyde / contextual_compression)
  // produced empty/unusable output and the pipeline silently reverted to the
  // original query / uncompressed contexts. Lets analysis separate genuine
  // transforms from fallbacks that were averaged into a mode's results.
  bool transform_used_fallback = false;
  // Whether this mode's transform changed anything — see TechniqueEffect. A
  // mode whose effect is NoOp produced the same result as advanced=none, so
  // averaging it into that mode's score reports the baseline as the technique.
  TechniqueEffect technique_effect = TechniqueEffect::NotApplicable;
  // Which reranker actually ran for advanced=rerank: "" (not a rerank run),
  // "lexical", or "bge". Guards against a rerank run silently using the lexical
  // heuristic while the config claimed a cross-encoder.
  std::string reranker_backend_used;
  // The hypothetical documents HyDE generated, in draw order. `retrieval_query`
  // is the plain claim for this mode because the search runs on the mean of
  // these documents' embeddings and the query's, not on any single string —
  // without them the trace gives no way to see or reproduce what was searched.
  std::vector<std::string> hyde_documents;
  std::vector<RetrievedChunk> contexts;
  // Retained for modes that replace `contexts` with passages carrying no
  // retrieval provenance of their own; consumers fall back to `contexts` when
  // this is empty. contextual_compression used to need it, merging every
  // passage into one doc_id="compressed" chunk. It now extracts per document
  // and keeps each doc_id, so nothing populates this today.
  std::vector<RetrievedChunk> pre_transform_contexts;
  // Set only when advanced_mode == Rerank: "bge" or "lexical" depending on which
  // backend RagPipeline::run() actually used. std::nullopt for every other mode.
  // Same fact as `reranker_backend_used` above; that one is emitted inside
  // `trace`, this one at the top level of the response. Both stay populated.
  std::optional<std::string> reranker_backend;
};

}  // namespace rag
