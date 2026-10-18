#include "rag_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "advanced_query_transformer.hpp"
#include "bge_reranker.hpp"
#include "contextual_compressor.hpp"
#include "gold_order.hpp"
#include "llmlingua2_compressor.hpp"
#include "hyde_transformer.hpp"
#include "mmr.hpp"
#include "reranker.hpp"
#include "sentence_window.hpp"
#include "technique_effect.hpp"

namespace rag {

namespace {

// Mean of the query embedding and each hypothetical document's, matching
// `np.mean([query] + hypothesis_documents)` in the reference implementation.
// The query is one contributor among N+1, not a weighted anchor.
std::vector<float> meanEmbedding(const Retriever& retriever,
                                 const std::string& query,
                                 const std::vector<std::string>& documents) {
  std::vector<float> sum = retriever.embedQuery(query);
  for (const auto& document : documents) {
    const std::vector<float> vec = retriever.embed(document);
    if (vec.size() != sum.size()) {
      throw std::runtime_error("HyDE embedding dimension mismatch.");
    }
    for (size_t i = 0; i < sum.size(); ++i) {
      sum[i] += vec[i];
    }
  }

  const float divisor = static_cast<float>(documents.size() + 1);
  for (float& value : sum) {
    value /= divisor;
  }
  return sum;
}

}  // namespace

RagPipeline::RagPipeline(const Retriever& retriever,
                         const PromptBuilder& prompt_builder,
                         const Generator* generator,
                         const int top_k,
                         const int rerank_candidate_k,
                         const BgeReranker* bge_reranker,
                         std::vector<DocumentSentence> sentences,
                         const int sentence_window_size,
                         HydeConfig hyde,
                         std::string hyde_prompt_template,
                         MmrConfig mmr,
                         const Llmlingua2Compressor* llmlingua2)
    : retriever_(&retriever),
      prompt_builder_(&prompt_builder),
      generator_(generator),
      bge_reranker_(bge_reranker),
      top_k_(std::max(1, top_k)),
      rerank_candidate_k_(std::max(std::max(1, top_k), rerank_candidate_k)),
      sentence_window_size_(std::max(0, sentence_window_size)),
      hyde_(hyde),
      hyde_prompt_template_(std::move(hyde_prompt_template)),
      mmr_(mmr),
      llmlingua2_(llmlingua2),
      sentences_(std::move(sentences)),
      // Built once here rather than per query: a per-call scan of the whole
      // sentence store made context_transform_ms measure the scan, not the mode.
      sentence_index_(sentences_) {}

RagResult RagPipeline::run(const std::string& query,
                           const AdvancedMode advanced,
                           const TokenCallback& on_token,
                           const ContextOverride& context_override,
                           const bool retrieval_only) const {
  const auto total_start = std::chrono::steady_clock::now();

  // Fail before any work rather than mid-pipeline: a null generator is only
  // legal when nothing on this path will call it.
  const bool needs_generator = !retrieval_only || advancedModeUsesGenerator(advanced);
  if (needs_generator && !generator_) {
    throw std::runtime_error("RagPipeline: mode '" + advancedModeToString(advanced) +
                             "' needs a generator but none was loaded.");
  }

  // closed_book and oracle both bypass retrieval, so query_rewrite, hyde and
  // rerank have nothing to act on. They are reported not_applicable rather than
  // silently burning an auxiliary generation on a query that never reaches an
  // index.
  const bool oracle_noisy = context_override.source == ContextSource::OracleNoisy;
  // OracleNoisy is a baseline, not a technique: it must see exactly what
  // advanced=none sees before gold is inserted, or the ceiling would depend on
  // which technique it was paired with.
  if (oracle_noisy && advanced != AdvancedMode::None) {
    throw std::runtime_error("context_source=oracle_noisy only runs with advanced=none.");
  }
  // Same for the gold-position runs: they reorder what advanced=none retrieved,
  // and any technique in between would change the set being reordered.
  const bool gold_reorder = isGoldReorder(context_override.source);
  if (gold_reorder && advanced != AdvancedMode::None) {
    throw std::runtime_error("context_source=" + contextSourceToString(context_override.source) +
                             " only runs with advanced=none.");
  }
  const bool retrieval_active =
      context_override.source == ContextSource::Retrieved || oracle_noisy || gold_reorder;

  const auto query_transform_start = std::chrono::steady_clock::now();
  std::string retrieval_query = query;
  bool transform_used_fallback = false;
  TechniqueEffect technique_effect = TechniqueEffect::NotApplicable;
  std::vector<std::string> hyde_documents;
  int aux_prompt_tokens = 0;
  int aux_output_tokens = 0;
  // Auxiliary generations pass an empty system prompt so they don't inherit the
  // final-answer QA system prompt (which would turn a rewrite into "Label: ..." /
  // "I don't know"). The final answer below still uses the configured QA prompt.
  // Auxiliary generations are not answers, so the answer-shaped stop strings
  // must not apply — see SamplingOverride::apply_stop_strings.
  Generator::SamplingOverride aux_sampling;
  aux_sampling.apply_stop_strings = false;

  if (retrieval_active && advanced == AdvancedMode::QueryRewrite) {
    const GenerationTrace rewrite_trace =
        generator_->generateWithSystemPrompt(buildQueryRewritePrompt(query), "", aux_sampling);
    const QueryTransformResult rewrite = sanitizeQueryRewrite(rewrite_trace.output_text, query);
    retrieval_query = rewrite.text;
    transform_used_fallback = rewrite.used_fallback;
    technique_effect = classifyTextTransform(rewrite.used_fallback, query, rewrite.text);
    aux_prompt_tokens += rewrite_trace.prompt_tokens;
    aux_output_tokens += rewrite_trace.output_tokens;
  } else if (retrieval_active && advanced == AdvancedMode::Hyde) {
    // Gao et al. draw several hypothetical documents and search with the mean of
    // their embeddings and the query's. Replacing the query with one document —
    // what this used to do — drops the anchor that keeps the search vector near
    // the question when a draw goes wrong.
    const std::string hyde_prompt = buildHydePromptFromTemplate(hyde_prompt_template_, query);
    std::vector<std::string> documents;
    documents.reserve(static_cast<size_t>(hyde_.num_documents));

    for (int draw = 0; draw < hyde_.num_documents; ++draw) {
      Generator::SamplingOverride sampling = aux_sampling;
      sampling.temperature = hyde_.temperature;
      // Each draw offsets the configured seed. Without this every draw would be
      // byte-identical and the mean would collapse to N=1; replacing the seed
      // instead of offsetting it would ignore model.yaml entirely.
      sampling.seed_offset = static_cast<uint32_t>(draw);
      sampling.max_new_tokens = hyde_.max_new_tokens;

      const GenerationTrace hyde_trace =
          generator_->generateWithSystemPrompt(hyde_prompt, "", sampling);
      aux_prompt_tokens += hyde_trace.prompt_tokens;
      aux_output_tokens += hyde_trace.output_tokens;

      const HydeTransformResult hyde = sanitizeHydeDocument(hyde_trace.output_text, query);
      if (!hyde.used_fallback) {
        documents.push_back(hyde.document);
      }
    }

    hyde_documents = documents;
    // Every draw unusable means there is nothing to average, so the plain query
    // embedding is used — the same search advanced=none performs.
    transform_used_fallback = documents.empty();
    technique_effect = documents.empty() ? TechniqueEffect::Fallback : TechniqueEffect::Applied;
  }

  const auto query_transform_end = std::chrono::steady_clock::now();

  const auto retrieve_start = std::chrono::steady_clock::now();
  std::vector<RetrievedChunk> contexts;
  // Kept because MMR scores candidates against whatever vector the search
  // actually used, which for HyDE is the mean of the drafts and the query
  // rather than the query itself.
  std::vector<float> search_embedding;
  if (retrieval_active) {
    int retrieve_k = top_k_;
    if (advanced == AdvancedMode::Rerank) {
      retrieve_k = rerank_candidate_k_;
    } else if (advanced == AdvancedMode::Mmr) {
      retrieve_k = std::max(top_k_, mmr_.fetch_k);
    }
    if (!hyde_documents.empty()) {
      search_embedding = meanEmbedding(*retriever_, query, hyde_documents);
    } else {
      search_embedding = retriever_->embedQuery(retrieval_query);
    }
    contexts = retriever_->retrieveByVector(search_embedding, retrieve_k);
  } else if (context_override.source == ContextSource::Oracle) {
    contexts.reserve(context_override.oracle_contexts.size());
    for (const auto& oracle : context_override.oracle_contexts) {
      RetrievedChunk chunk;
      chunk.chunk.doc_id = oracle.doc_id.empty() ? "oracle" : oracle.doc_id;
      chunk.chunk.text = oracle.text;
      // No index produced these, so a similarity score would be fabricated.
      chunk.has_retrieval_score = false;
      contexts.push_back(std::move(chunk));
    }
  }
  bool oracle_inserted = false;
  if (oracle_noisy && !contexts.empty()) {
    const auto& gold_ids = context_override.oracle_doc_ids;
    const bool gold_present = std::any_of(contexts.begin(), contexts.end(), [&](const RetrievedChunk& c) {
      return std::find(gold_ids.begin(), gold_ids.end(), c.chunk.doc_id) != gold_ids.end();
    });
    if (!gold_present) {
      for (const auto& gold_id : gold_ids) {
        if (auto gold_chunk = retriever_->bestChunkForDoc(gold_id, search_embedding)) {
          // Replace the weakest slot so the two stronger noise passages stay —
          // the point is gold *among* real noise, at the same k.
          contexts.back() = std::move(*gold_chunk);
          oracle_inserted = true;
          break;
        }
      }
    }
  }
  GoldReorderResult gold_reorder_result;
  if (gold_reorder) {
    gold_reorder_result = reorderGoldBlock(contexts, context_override.oracle_doc_ids,
                                           context_override.source == ContextSource::GoldFirst);
  }
  const auto retrieve_end = std::chrono::steady_clock::now();

  const auto rerank_start = std::chrono::steady_clock::now();
  std::optional<std::string> reranker_backend;
  if (retrieval_active && advanced == AdvancedMode::Rerank) {
    // What advanced=none would have used: the first top_k of the retrieval
    // order. If the reranker hands that same selection back, this query got the
    // baseline while being counted as a rerank.
    std::vector<RetrievedChunk> retrieval_order_top_k(
        contexts.begin(),
        contexts.begin() + std::min(contexts.size(), static_cast<size_t>(top_k_)));

    if (bge_reranker_) {
      contexts = bge_reranker_->rerank(query, contexts, top_k_);
      reranker_backend = bge_reranker_->usesTitles() ? "bge+title" : "bge";
    } else {
      contexts = rerankByLexicalOverlap(query, contexts, top_k_);
      reranker_backend = "lexical";
    }
    technique_effect = classifyContextTransform(false, retrieval_order_top_k, contexts);
  } else if (retrieval_active && advanced == AdvancedMode::Mmr) {
    // Same shape as the rerank branch above, and timed into the same bucket:
    // both re-select top_k out of a wider candidate pool, so putting MMR's cost
    // anywhere else would make the two techniques' latencies incomparable.
    std::vector<RetrievedChunk> retrieval_order_top_k(
        contexts.begin(),
        contexts.begin() + std::min(contexts.size(), static_cast<size_t>(top_k_)));

    std::vector<std::vector<float>> candidate_embeddings;
    candidate_embeddings.reserve(contexts.size());
    for (const auto& candidate : contexts) {
      candidate_embeddings.push_back(retriever_->chunkEmbedding(candidate.chunk.chunk_id));
    }

    contexts = selectByMmr(search_embedding, contexts, candidate_embeddings, mmr_.lambda, top_k_);
    // A candidate pool with no near-duplicates leaves the penalty term inert and
    // MMR hands back the retrieval order — a no-op, not a failure, and one that
    // must not be averaged in as if the technique had done something (§4.2).
    technique_effect = classifyContextTransform(false, retrieval_order_top_k, contexts);
  }
  const auto rerank_end = std::chrono::steady_clock::now();

  const auto context_transform_start = std::chrono::steady_clock::now();
  std::vector<RetrievedChunk> pre_transform_contexts;
  int compression_words_in = 0;
  int compression_words_kept = 0;
  if (advanced == AdvancedMode::SentenceWindow) {
    const std::vector<RetrievedChunk> before_expansion = contexts;
    contexts = expandSentenceWindows(query, contexts, sentence_index_, sentence_window_size_);
    // window_size 0, a missing sentence store, or a chunk already covering its
    // whole document all return the input untouched.
    technique_effect = classifyContextTransform(false, before_expansion, contexts);
  } else if (advanced == AdvancedMode::ContextualCompression) {
    // One call per document, as LLMChainExtractor does. Compressing all of them
    // in a single call asks a small model to synthesise across documents, which
    // is a harder task than the technique actually specifies.
    std::vector<RetrievedChunk> compressed;
    compressed.reserve(contexts.size());
    bool any_fallback = false;
    bool any_change = false;

    for (const auto& context : contexts) {
      const GenerationTrace compression_trace =
          generator_->generateWithSystemPrompt(buildContextualCompressionPrompt(query, context), "",
                                               aux_sampling);
      aux_prompt_tokens += compression_trace.prompt_tokens;
      aux_output_tokens += compression_trace.output_tokens;

      const SingleContextCompression result =
          compressSingleContext(compression_trace.output_text, context);
      any_fallback = any_fallback || result.used_fallback;
      if (result.dropped) {
        // NO_OUTPUT: the document holds nothing relevant, so it leaves the
        // prompt. Dropping every document is a legitimate outcome, not a
        // failure — the generator then answers from an empty context.
        any_change = true;
        continue;
      }
      any_change = any_change || result.context.chunk.text != context.chunk.text;
      compressed.push_back(result.context);
    }

    contexts = std::move(compressed);
    transform_used_fallback = any_fallback;
    technique_effect = any_fallback ? TechniqueEffect::Fallback
                                    : (any_change ? TechniqueEffect::Applied : TechniqueEffect::NoOp);
  } else if (advanced == AdvancedMode::Llmlingua2) {
    if (llmlingua2_ == nullptr) {
      throw std::runtime_error("advanced=llmlingua2 needs the llmlingua2 block in the retrieval config.");
    }
    // Each chunk is compressed on its own, as compress_prompt_llmlingua2 does
    // with a list of contexts. The chunk keeps its doc id; only its text shrinks.
    bool any_change = false;
    for (auto& context : contexts) {
      const Llmlingua2Result compressed = llmlingua2_->compress(context.chunk.text);
      compression_words_in += compressed.words_in;
      compression_words_kept += compressed.words_kept;
      any_change = any_change || compressed.text != context.chunk.text;
      context.chunk.text = compressed.text;
    }
    technique_effect = any_change ? TechniqueEffect::Applied : TechniqueEffect::NoOp;
  }

  const auto context_transform_end = std::chrono::steady_clock::now();

  const auto prompt_build_start = std::chrono::steady_clock::now();
  const std::string prompt_body = prompt_builder_->buildPrompt(query, contexts);
  const auto prompt_build_end = std::chrono::steady_clock::now();

  const auto generate_start = std::chrono::steady_clock::now();
  GenerationTrace generation_trace;
  if (retrieval_only) {
    // The prompt is still built and recorded so the row shows exactly what the
    // generator would have seen; only the call itself is skipped.
    generation_trace.prompt_body = prompt_body;
    generation_trace.final_prompt = prompt_body;
  } else {
    generation_trace = on_token ? generator_->generateWithTrace(prompt_body, on_token)
                                : generator_->generateWithTrace(prompt_body);
  }
  const auto generate_end = std::chrono::steady_clock::now();

  RagResult result;
  result.advanced_mode = advanced;
  result.context_source = context_override.source;
  result.original_query = query;
  result.retrieval_query = retrieval_query;
  result.prompt_body = generation_trace.prompt_body;
  result.final_prompt = generation_trace.final_prompt;
  result.prompt = generation_trace.final_prompt;
  result.answer = generation_trace.output_text;
  result.prompt_tokens_before_truncation = generation_trace.prompt_tokens_before_truncation;
  result.prompt_tokens = generation_trace.prompt_tokens;
  result.output_tokens = generation_trace.output_tokens;
  result.aux_prompt_tokens = aux_prompt_tokens;
  result.aux_output_tokens = aux_output_tokens;
  result.prompt_truncated = generation_trace.prompt_truncated;
  result.generation_skipped = retrieval_only;
  result.oracle_inserted = oracle_inserted;
  result.compression_words_in = compression_words_in;
  result.compression_words_kept = compression_words_kept;
  result.gold_positions_before = gold_reorder_result.positions_before;
  result.gold_positions_after = gold_reorder_result.positions_after;
  // Round to milliseconds once, from a microsecond measurement. Truncating each
  // stage with duration_cast<milliseconds> floored every sub-millisecond stage to
  // 0 and made the stage sum fall short of total for no real reason.
  const auto elapsedMs = [](const auto& from, const auto& to) -> int64_t {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(to - from).count();
    return (us + 500) / 1000;
  };
  result.query_transform_ms = elapsedMs(query_transform_start, query_transform_end);
  result.retrieve_ms = elapsedMs(retrieve_start, retrieve_end);
  result.rerank_ms = elapsedMs(rerank_start, rerank_end);
  result.context_transform_ms = elapsedMs(context_transform_start, context_transform_end);
  result.prompt_build_ms = elapsedMs(prompt_build_start, prompt_build_end);
  result.generate_ms = elapsedMs(generate_start, generate_end);
  result.total_ms = elapsedMs(total_start, generate_end);

  const double generate_sec = std::chrono::duration<double>(generate_end - generate_start).count();
  if (generate_sec > 0.0) {
    result.output_tokens_per_sec = static_cast<double>(result.output_tokens) / generate_sec;
  }

  result.transform_used_fallback = transform_used_fallback;
  result.technique_effect = technique_effect;
  result.reranker_backend_used = reranker_backend.value_or("");
  result.hyde_documents = std::move(hyde_documents);
  result.contexts = contexts;
  result.pre_transform_contexts = std::move(pre_transform_contexts);
  result.reranker_backend = reranker_backend;
  return result;
}

}  // namespace rag
