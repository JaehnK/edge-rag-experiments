#include "llmlingua2_compressor.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>
#include <onnxruntime_cxx_api.h>

#include "bert_basic_tokenizer.hpp"
#include "tiktoken_counter.hpp"

namespace rag {

namespace {

constexpr int kMaxSeqLen = 512;  // PromptCompressor.max_seq_len

// numpy.percentile(..., method="linear") on a float32 array, in float32 as numpy
// computes it (numpy's _lerp, including its t >= 0.5 branch).
float percentileLinear(std::vector<float> values, const double q) {
  std::sort(values.begin(), values.end());
  const double virtual_index = (q / 100.0) * static_cast<double>(values.size() - 1);
  const auto lo = static_cast<size_t>(std::floor(virtual_index));
  const size_t hi = std::min(lo + 1, values.size() - 1);
  const auto t = static_cast<float>(virtual_index - static_cast<double>(lo));
  const float a = values[lo];
  const float b = values[hi];
  const float diff = b - a;
  return t >= 0.5F ? b - diff * (1.0F - t) : a + diff * t;
}

// tokenizers' WordPiece decoder with cleanup=true, applied token by token
// (that is how PreTrainedTokenizerFast.convert_tokens_to_string runs it).
std::string decodeWords(const std::vector<std::string>& words) {
  std::string out;
  for (size_t i = 0; i < words.size(); ++i) {
    std::string token = (i == 0) ? words[i] : " " + words[i];
    static const std::pair<const char*, const char*> kCleanup[] = {
        {" .", "."}, {" ?", "?"}, {" !", "!"}, {" ,", ","}, {" ' ", "'"}, {" n't", "n't"},
        {" 'm", "'m"}, {" do not", " don't"}, {" 's", "'s"}, {" 've", "'ve"}, {" 're", "'re"}};
    for (const auto& [from, to] : kCleanup) {
      const std::string f(from);
      size_t pos = 0;
      while ((pos = token.find(f, pos)) != std::string::npos) {
        token.replace(pos, f.size(), to);
        pos += std::string(to).size();
      }
    }
    out += token;
  }
  return out;
}

}  // namespace

struct Llmlingua2Compressor::Impl {
  explicit Impl(const Llmlingua2Config& config)
      : rate_(config.rate),
        counter_(config.tiktoken_path),
        env_(ORT_LOGGING_LEVEL_WARNING, "rag-llmlingua2"),
        memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!(rate_ > 0.0 && rate_ <= 1.0)) {
      throw std::runtime_error("llmlingua2.rate must be in (0, 1].");
    }
    loadTokenizer(config.tokenizer_json_path);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    session_options_.SetIntraOpNumThreads(std::max(1, config.n_threads));
    session_ = std::make_unique<Ort::Session>(env_, config.model_path.c_str(), session_options_);
  }

  void loadTokenizer(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
      throw std::runtime_error("Failed to open LLMLingua-2 tokenizer.json: " + path);
    }
    nlohmann::json j;
    in >> j;
    const auto& model = j.at("model");
    if (model.at("type").get<std::string>() != "WordPiece") {
      throw std::runtime_error("LLMLingua-2 tokenizer must be WordPiece (bert-base-multilingual-cased).");
    }
    for (auto it = model.at("vocab").begin(); it != model.at("vocab").end(); ++it) {
      vocab_[it.key()] = it.value().get<int64_t>();
    }
    max_chars_per_word_ = model.value("max_input_chars_per_word", 100);
    const auto& norm = j.at("normalizer");
    if (norm.value("lowercase", true)) {
      throw std::runtime_error("LLMLingua-2 bert-base-multilingual-cased must not lowercase.");
    }
    for (const char* special : {"[CLS]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"}) {
      if (vocab_.count(special) == 0) {
        throw std::runtime_error(std::string("LLMLingua-2 vocab is missing ") + special);
      }
    }
  }

  // tokenizer.tokenize(text): BERT basic split (cased, no accent stripping), then
  // greedy longest-match WordPiece; a word that cannot be pieced becomes [UNK].
  std::vector<std::string> tokenize(const std::string& text) const {
    std::vector<std::string> out;
    for (const std::string& word : bertBasicTokenize(text, false)) {
      if (static_cast<int>(utf8Length(word)) > max_chars_per_word_) {
        out.emplace_back("[UNK]");
        continue;
      }
      std::vector<std::string> pieces;
      size_t start = 0;
      bool bad = false;
      while (start < word.size()) {
        size_t end = word.size();
        std::string found;
        while (start < end) {
          std::string piece = word.substr(start, end - start);
          if (start > 0) {
            piece = "##" + piece;
          }
          if (vocab_.count(piece) != 0) {
            found = std::move(piece);
            break;
          }
          --end;
        }
        if (found.empty()) {
          bad = true;
          break;
        }
        pieces.push_back(std::move(found));
        start = end;
      }
      if (bad) {
        out.emplace_back("[UNK]");
      } else {
        out.insert(out.end(), pieces.begin(), pieces.end());
      }
    }
    return out;
  }

  // PromptCompressor.__chunk_context with chunk_end_tokens {".", "\n"}.
  static std::vector<std::vector<std::string>> chunk(const std::vector<std::string>& tokens) {
    const size_t max_len = kMaxSeqLen - 2;
    std::vector<std::vector<std::string>> chunks;
    const size_t n = tokens.size();
    size_t st = 0;
    while (st < n) {
      if (st + max_len > n - 1) {
        chunks.emplace_back(tokens.begin() + static_cast<std::ptrdiff_t>(st), tokens.end());
        break;
      }
      size_t ed = st + max_len;
      for (size_t j = 0; j < ed - st; ++j) {
        if (tokens[ed - j] == "." || tokens[ed - j] == "\n") {
          ed = ed - j;
          break;
        }
      }
      chunks.emplace_back(tokens.begin() + static_cast<std::ptrdiff_t>(st),
                          tokens.begin() + static_cast<std::ptrdiff_t>(ed + 1));
      st = ed + 1;
    }
    return chunks;
  }

  std::vector<float> keepProbabilities(const std::vector<std::string>& seq) const {
    std::vector<int64_t> ids;
    ids.reserve(seq.size());
    for (const auto& t : seq) {
      ids.push_back(vocab_.at(t));
    }
    const std::vector<int64_t> mask(ids.size(), 1);
    const std::vector<int64_t> types(ids.size(), 0);
    const std::array<int64_t, 2> shape{1, static_cast<int64_t>(ids.size())};
    auto make = [&](const std::vector<int64_t>& v) {
      return Ort::Value::CreateTensor<int64_t>(memory_info_, const_cast<int64_t*>(v.data()), v.size(),
                                               shape.data(), shape.size());
    };
    std::vector<Ort::Value> inputs;
    inputs.push_back(make(ids));
    inputs.push_back(make(mask));
    inputs.push_back(make(types));
    const char* input_names[] = {"input_ids", "attention_mask", "token_type_ids"};
    const char* output_names[] = {"logits"};
    auto outputs = session_->Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(),
                                 output_names, 1);
    const float* logits = outputs[0].GetTensorData<float>();
    std::vector<float> probs(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      // torch.softmax over the two labels, float32; label 1 = keep.
      const float l0 = logits[2 * i];
      const float l1 = logits[2 * i + 1];
      const float m = std::max(l0, l1);
      const float e0 = std::exp(l0 - m);
      const float e1 = std::exp(l1 - m);
      probs[i] = e1 / (e0 + e1);
    }
    return probs;
  }

  // One chunk of PromptCompressor.__compress.
  std::string compressChunk(const std::vector<std::string>& chunk_tokens, Llmlingua2Result& stats) const {
    // TokenClfDataset: [CLS] + tokens + [SEP], truncated to max_len.
    std::vector<std::string> seq;
    seq.reserve(chunk_tokens.size() + 2);
    seq.emplace_back("[CLS]");
    seq.insert(seq.end(), chunk_tokens.begin(), chunk_tokens.end());
    seq.emplace_back("[SEP]");
    if (seq.size() > static_cast<size_t>(kMaxSeqLen)) {
      seq.resize(kMaxSeqLen);
    }
    stats.model_tokens += static_cast<int>(seq.size());
    const std::vector<float> probs = keepProbabilities(seq);

    // __merge_token_to_word: special tokens (including [UNK]) are skipped; a
    // "##" piece joins the previous word.
    static const std::unordered_set<std::string> kSpecial{"[CLS]", "[SEP]", "[UNK]", "[PAD]", "[MASK]"};
    std::vector<std::string> words;
    std::vector<std::vector<float>> word_token_probs;
    for (size_t i = 0; i < seq.size(); ++i) {
      const std::string& token = seq[i];
      if (kSpecial.count(token) != 0) {
        continue;
      }
      if (token.rfind("##", 0) != 0 || words.empty()) {
        words.push_back(token);
        word_token_probs.push_back({probs[i]});
      } else {
        // get_pure_token: token.lstrip("##") strips every leading '#'.
        size_t k = 0;
        while (k < token.size() && token[k] == '#') {
          ++k;
        }
        words.back() += token.substr(k);
        word_token_probs.back().push_back(probs[i]);
      }
    }
    if (words.empty()) {
      return "";
    }

    // __token_prob_to_word_prob("mean") — float32, summed left to right.
    std::vector<float> word_probs;
    word_probs.reserve(words.size());
    for (const auto& ps : word_token_probs) {
      float sum = 0.0F;
      for (const float p : ps) {
        sum += p;
      }
      word_probs.push_back(sum / static_cast<float>(ps.size()));
    }

    // One entry per cl100k token of the word, then the percentile.
    std::vector<float> expanded;
    for (size_t i = 0; i < words.size(); ++i) {
      const size_t n = counter_.count(words[i]);
      expanded.insert(expanded.end(), n, word_probs[i]);
    }
    const double reduce_rate = std::max(0.0, 1.0 - rate_);
    const double q = static_cast<double>(static_cast<int>(100.0 * reduce_rate + 1.0));
    const float threshold = expanded.empty() ? 1.0F : percentileLinear(expanded, q);

    std::vector<std::string> keep;
    for (size_t i = 0; i < words.size(); ++i) {
      if (word_probs[i] > threshold || (threshold == 1.0F && word_probs[i] == threshold)) {
        keep.push_back(words[i]);
      }
    }
    stats.words_in += static_cast<int>(words.size());
    stats.words_kept += static_cast<int>(keep.size());
    return decodeWords(keep);
  }

  Llmlingua2Result compress(const std::string& text) const {
    Llmlingua2Result result;
    const std::vector<std::string> tokens = tokenize(text);
    // compressed_context = "".join(compressed chunks) — no separator, as upstream.
    for (const auto& c : chunk(tokens)) {
      result.text += compressChunk(c, result);
    }
    return result;
  }

  double rate_;
  Cl100kTokenCounter counter_;
  std::unordered_map<std::string, int64_t> vocab_;
  int max_chars_per_word_ = 100;
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_;
};

Llmlingua2Compressor::Llmlingua2Compressor(const Llmlingua2Config& config) : impl_(std::make_unique<Impl>(config)) {}

Llmlingua2Compressor::~Llmlingua2Compressor() = default;

Llmlingua2Result Llmlingua2Compressor::compress(const std::string& text) const { return impl_->compress(text); }

}  // namespace rag
