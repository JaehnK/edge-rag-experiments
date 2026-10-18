#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rag {

struct ModelConfig {
  std::string llama_model_path;
  std::string onnx_model_path;
  std::string tokenizer_json_path;
  // How the embedder is meant to be used, per its model card. The defaults
  // ("mean", no prefix) are all-MiniLM-L6-v2's. bge-small-en-v1.5 takes the
  // [CLS] vector and prefixes retrieval queries — never passages — with an
  // instruction (B2, experiment_design.md). Swapping the ONNX file without
  // these would run the new embedder the old one's way.
  std::string embedding_pooling;
  std::string embedding_query_prefix;
  // Token limit, [CLS]/[SEP] included. 256 is MiniLM's trained length;
  // bge-small-en-v1.5 takes 512. Chunks are 256 *words*, so on SciFact over
  // half of them run past 256 tokens and the limit decides how much of a chunk
  // the embedder sees.
  int embedding_max_length;
  std::string prompt_system_path;

  int n_gpu_layers;
  int n_ctx;
  int n_batch;
  int n_threads;

  // Generation length control key in YAML: max_new_tokens (max_tokens is unsupported).
  int max_new_tokens;
  float temperature;
  int top_k;
  float top_p;
  uint32_t seed;
  float repetition_penalty;
  int repetition_penalty_last_n;

  // Optional generation guards for instruction/chat models.
  bool use_model_chat_template;
  // Appended to every prompt this model sees, main and auxiliary alike.
  //
  // Hybrid-reasoning models need a switch ("/no_think" for Qwen3) or they spend
  // the whole token budget on chain of thought and return no answer. It belongs
  // here rather than in the dataset prompt files for two reasons: the auxiliary
  // generations pass an empty system prompt and would never see it, and the
  // dataset prompts should stay model-agnostic. Empty for models without a
  // reasoning mode.
  std::string reasoning_suppress_marker;
  std::vector<std::string> stop_strings;
};

struct PromptConfig {
  std::string system_prompt_path;
  std::string context_section;
  std::string context_item_label;
  std::string query_section;
  std::string output_section;
  // HyDE prompts are task-specific in the original work: SciFact asks for a
  // "scientific paper passage", which aims the hypothetical document at the
  // region of embedding space where paper abstracts live. A generic "write a
  // hypothetical document" loses that targeting. The file holds one template
  // with a {query} placeholder; empty falls back to the built-in generic one.
  std::string hyde_prompt_path;
};

// HyDE draws several hypothetical documents and searches with the mean of their
// embeddings and the query's. The defaults reproduce Gao et al. (arXiv:2212.10496)
// and its reference implementation: n=8, temperature 0.7, max_tokens 512.
//
// The temperature matters as much as the count. This project pins temperature
// 0.1 with a fixed seed for reproducibility, and under those settings eight
// draws are identical — the mean would equal a single document and the technique
// would quietly become N=1. Each draw therefore uses its own seed
// (base_seed + draw index) so the set stays diverse and still reproducible.
struct HydeConfig {
  int num_documents = 8;
  float temperature = 0.7F;
  int max_new_tokens = 512;
};

// MMR (Carbonell & Goldstein, SIGIR 1998). lambda 0.5 is the LangChain /
// LlamaIndex default. fetch_k is 9 rather than LangChain's 20 so that MMR and
// rerank pick from the same candidate pool — a wider pool would hand MMR an
// advantage that is not the technique's (docs/paper/research_proposal.md §6.4.2).
struct MmrConfig {
  float lambda = 0.5F;
  int fetch_k = 9;
};

struct RerankerConfig {
  std::string backend;
  std::string model_path;
  std::string sentencepiece_model_path;
  int max_length;
  // Prefix each chunk with its document title when scoring (BEIR reranking
  // input). Off by default so configs written before 2026-10-05 keep scoring
  // bare chunks and stay reproducible.
  bool include_title = false;
  // Resolved from RetrievalConfig::onnx_threads at startup; not read from YAML
  // directly so the embedder and reranker can never end up on different counts.
  int n_threads = 1;
};

// advanced=llmlingua2 (llmlingua2_compressor.hpp). Paths may stay empty when
// the mode is not run; the compressor is only loaded for that mode.
struct Llmlingua2Settings {
  std::string model_path;
  std::string tokenizer_json_path;
  std::string tiktoken_path;
  double rate = 0.5;
};

struct RetrievalConfig {
  std::string data_dir;
  std::string index_path;
  std::string chunk_store_path;

  int chunk_size;
  int chunk_overlap;
  int top_k;
  int rerank_candidate_k;
  // Sentences kept on each side of the representative sentence in
  // advanced=sentence_window. Was hard-coded to 1; it is the single knob that
  // defines the technique, so it belongs in the config and in the echoed
  // run_config rather than in the source.
  int sentence_window_size;
  // Intra-op threads for the ONNX models (embedder, reranker). 0 means "same as
  // the generator's n_threads". Both used to be pinned to 1 with no record of
  // why, while llama.cpp ran on 4 — so the cost comparison between generator-
  // dependent and generator-free techniques was measuring the thread count, not
  // the technique. RQ3 needs the retrieval-side models to get the same cores.
  int onnx_threads = 0;
  RerankerConfig reranker;
  PromptConfig prompt;
  HydeConfig hyde;
  MmrConfig mmr;
  Llmlingua2Settings llmlingua2;
};

class ConfigLoader {
 public:
  static ModelConfig loadModelConfig(const std::string& path);
  static RetrievalConfig loadRetrievalConfig(const std::string& path);
};

}  // namespace rag
