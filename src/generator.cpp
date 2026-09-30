#include "generator.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <llama.h>

#include "reasoning_output.hpp"

namespace rag {

namespace {

void silentLlamaLog(enum ggml_log_level /* level */, const char* /* text */, void* /* user_data */) {}

struct SamplerDeleter {
  void operator()(llama_sampler* sampler) const {
    if (sampler != nullptr) {
      llama_sampler_free(sampler);
    }
  }
};

std::string loadTextFile(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open system prompt file: " + path);
  }

  std::ostringstream oss;
  oss << in.rdbuf();
  const std::string text = oss.str();
  if (text.empty()) {
    throw std::runtime_error("System prompt file is empty: " + path);
  }
  return text;
}

// PromptBuilder marks sections with brackets ("[Evidence]") and individual items
// with a bare label followed by a space ("Evidence 1:"). Both are structure the
// model must never emit, so both are safe to cut at the very start of a reply.
bool isStructuralMarker(const std::string& stop) {
  if (stop.size() < 2 || stop.front() != '\n') {
    return false;
  }
  const char first = stop[1];
  return first == '[' || (stop.back() == ' ' && std::isupper(static_cast<unsigned char>(first)));
}

// llama.cpp 가 2026 봄 이후 llama_sampler_init_penalties 앞에 n_vocab 인자를
// 추가했다. Qwen 결과를 낸 빌드(f5ddcd1, 4인자)와 Gemma 4 용 빌드(4da6337, 5인자)
// 양쪽에서 같은 소스가 컴파일되어야 하므로 인자 수를 보고 고른다. 넘기는 값은
// 둘 다 같다 — 새 인자는 어휘 크기일 뿐 샘플링 규칙을 바꾸지 않는다.
template <typename R, typename... Args>
constexpr size_t arityOf(R (*)(Args...)) {
  return sizeof...(Args);
}

// if constexpr 는 템플릿 안에서만 버린 쪽을 인스턴스화하지 않는다. 그래서 함수
// 포인터를 템플릿 인자로 받아 호출을 의존 표현식으로 만든다.
template <typename F>
llama_sampler* callPenalties(F init, const llama_vocab* vocab, int32_t last_n, float repeat) {
  if constexpr (arityOf(F{}) == 5) {
    return init(llama_vocab_n_tokens(vocab), last_n, repeat, 0.0F, 0.0F);
  } else {
    (void)vocab;
    return init(last_n, repeat, 0.0F, 0.0F);
  }
}

llama_sampler* makePenaltiesSampler(const llama_vocab* vocab, int32_t last_n, float repeat) {
  return callPenalties(&llama_sampler_init_penalties, vocab, last_n, repeat);
}

}  // namespace

Generator::Generator(ModelConfig config)
    : config_(std::move(config)),
      model_(nullptr),
      vocab_(nullptr),
      system_prompt_(),
      chat_template_(),
      context_limit_(std::max(128, config_.n_ctx)),
      ctx_n_batch_(0),
      ctx_(nullptr),
      ctx_mutex_() {
  llama_log_set(silentLlamaLog, nullptr);
  llama_backend_init();
  system_prompt_ = loadTextFile(config_.prompt_system_path);

  llama_model_params model_params = llama_model_default_params();
  model_params.n_gpu_layers = config_.n_gpu_layers;

  model_ = llama_model_load_from_file(config_.llama_model_path.c_str(), model_params);
  if (model_ == nullptr) {
    throw std::runtime_error("Failed to load GGUF model: " + config_.llama_model_path);
  }

  vocab_ = llama_model_get_vocab(model_);
  if (vocab_ == nullptr) {
    throw std::runtime_error("Failed to get model vocabulary.");
  }

  if (config_.use_model_chat_template) {
    const char* tmpl = llama_model_chat_template(model_, nullptr);
    if (tmpl != nullptr) {
      chat_template_ = tmpl;
    }
  }

  const int initial_n_batch = std::max(1, std::min(context_limit_, config_.n_batch));
  recreateContextLocked(initial_n_batch);
}

Generator::~Generator() {
  {
    std::lock_guard<std::mutex> lock(ctx_mutex_);
    if (ctx_ != nullptr) {
      llama_free(ctx_);
      ctx_ = nullptr;
      ctx_n_batch_ = 0;
    }
  }

  if (model_ != nullptr) {
    llama_model_free(model_);
    model_ = nullptr;
  }
}

std::string Generator::buildFinalPrompt(const std::string& prompt_body,
                                        const std::string& system_prompt) const {
  if (!chat_template_.empty()) {
    return buildChatPrompt(prompt_body, system_prompt);
  }

  if (system_prompt.empty()) {
    return prompt_body;
  }

  std::string final_prompt = system_prompt;
  if (!final_prompt.empty() && final_prompt.back() != '\n') {
    final_prompt.push_back('\n');
  }
  final_prompt.push_back('\n');
  final_prompt.append(prompt_body);
  return final_prompt;
}

std::string Generator::buildChatPrompt(const std::string& prompt_body,
                                       const std::string& system_prompt) const {
  // Gemma 4 는 llama.cpp 코어의 llama_chat_apply_template 가 모른다 — Jinja 층
  // (common/)만 안다. 그대로 두면 -1 이 돌아와 템플릿 없는 날 텍스트로 떨어지는데,
  // 모델은 그래도 뭔가 답하므로 겉보기로는 모른다. GGUF 에 든 Jinja 템플릿을
  // system+user, add_generation_prompt, enable_thinking 미지정으로 렌더한 결과를
  // 그대로 옮긴다(<bos> 는 토크나이저가 붙인다). 사고 모드는 system 첫 줄의
  // <|think|> 로만 켜지므로 여기서는 꺼진 상태다.
  if (chat_template_.find("<|turn>") != std::string::npos) {
    std::string out;
    if (!system_prompt.empty()) {
      out += "<|turn>system\n" + system_prompt + "<turn|>\n";
    }
    out += "<|turn>user\n" + prompt_body + "<turn|>\n<|turn>model\n";
    return out;
  }

  std::vector<llama_chat_message> chat;
  chat.reserve(system_prompt.empty() ? 1 : 2);

  if (!system_prompt.empty()) {
    chat.push_back({"system", system_prompt.c_str()});
  }
  chat.push_back({"user", prompt_body.c_str()});

  const size_t approx_chars = system_prompt.size() + prompt_body.size();
  std::vector<char> buf(std::max<size_t>(512, approx_chars * 4 + 256), '\0');
  int32_t needed =
      llama_chat_apply_template(chat_template_.c_str(), chat.data(), chat.size(), true, buf.data(), buf.size());
  if (needed < 0) {
    // 모르는 템플릿을 날 텍스트로 넘기면 측정이 조용히 틀린다. 멈춘다.
    throw std::runtime_error("llama_chat_apply_template: model chat template not supported by this llama.cpp");
  }

  if (needed >= static_cast<int32_t>(buf.size())) {
    buf.assign(static_cast<size_t>(needed) + 1, '\0');
    needed = llama_chat_apply_template(chat_template_.c_str(), chat.data(), chat.size(), true, buf.data(), buf.size());
    if (needed < 0) {
      throw std::runtime_error("llama_chat_apply_template: model chat template not supported by this llama.cpp");
    }
  }

  return std::string(buf.data(), static_cast<size_t>(needed));
}

bool Generator::trimAtStopString(std::string& output_text) const {
  // Stop strings apply to the answer, not to the reasoning block in front of it.
  // Qwen3 under /no_think writes "<think>\n\n</think>\n\n" first, and the newline
  // just before the answer's first character satisfies every "\n..." stop: a FiQA
  // reply that opened with "Passage 2 explains ..." matched "\nPassage " there and
  // was erased whole, then skipped as an empty response — 8~12 of 100 rows per
  // condition on 2026-09-28. So matches are searched only from the first answer
  // character on.
  size_t body = 0;
  const size_t close = output_text.find("</think>");
  if (close != std::string::npos) {
    body = close + std::char_traits<char>::length("</think>");
    while (body < output_text.size() && std::isspace(static_cast<unsigned char>(output_text[body])) != 0) {
      ++body;
    }
  }

  size_t first_match = std::string::npos;
  for (const auto& stop : config_.stop_strings) {
    if (stop.empty()) {
      continue;
    }

    const size_t pos = output_text.find(stop, body);
    if (pos != std::string::npos && (first_match == std::string::npos || pos < first_match)) {
      first_match = pos;
    }

    // Every configured stop string requires a leading newline so that the same
    // word mid-sentence does not trigger a cut. That guard also blinds them to
    // output that opens with the marker: an answer starting with "Evidence 4:"
    // matched nothing and ran to max_new_tokens. Treat the answer start as a
    // match, but only for the structural markers — a reply that legitimately
    // opens with "I don't know" must survive. Item labels count only in their
    // label form ("Passage 3:"); "Passage 2 explains ..." is an answer citing
    // the context, not the context being regurgitated.
    if (isStructuralMarker(stop)) {
      const std::string at_start = stop.substr(1);
      if (output_text.compare(body, at_start.size(), at_start) == 0) {
        if (at_start.front() == '[') {
          first_match = body;
        } else {
          size_t i = body + at_start.size();
          const size_t digits_begin = i;
          while (i < output_text.size() && std::isdigit(static_cast<unsigned char>(output_text[i])) != 0) {
            ++i;
          }
          if (i > digits_begin && i < output_text.size() && output_text[i] == ':') {
            first_match = body;
          }
        }
      }
    }
  }

  if (first_match == std::string::npos) {
    return false;
  }

  output_text.erase(first_match);
  return true;
}

std::string Generator::generate(const std::string& prompt_body) const {
  return generateWithTrace(prompt_body).output_text;
}

int Generator::computeRequiredBatchSize(const int prompt_token_count) const {
  return std::max(1, std::min(context_limit_, std::max(config_.n_batch, prompt_token_count)));
}

void Generator::recreateContextLocked(const int requested_n_batch) const {
  const int safe_n_batch = std::max(1, std::min(context_limit_, requested_n_batch));

  if (ctx_ != nullptr) {
    llama_free(ctx_);
    ctx_ = nullptr;
  }

  llama_context_params ctx_params = llama_context_default_params();
  ctx_params.n_ctx = static_cast<uint32_t>(context_limit_);
  ctx_params.n_batch = static_cast<uint32_t>(safe_n_batch);
  ctx_params.n_threads = std::max(1, config_.n_threads);
  ctx_params.n_threads_batch = std::max(1, config_.n_threads);
  ctx_params.no_perf = false;

  ctx_ = llama_init_from_model(model_, ctx_params);
  if (ctx_ == nullptr) {
    throw std::runtime_error("Failed to create llama context.");
  }
  ctx_n_batch_ = safe_n_batch;
}

GenerationTrace Generator::generateWithTrace(const std::string& prompt_body) const {
  return generateImpl(prompt_body, system_prompt_, nullptr, SamplingOverride{});
}

GenerationTrace Generator::generateWithTrace(const std::string& prompt_body,
                                             const TokenCallback& on_token) const {
  return generateImpl(prompt_body, system_prompt_, on_token, SamplingOverride{});
}

GenerationTrace Generator::generateWithSystemPrompt(const std::string& prompt_body,
                                                    const std::string& system_prompt_override) const {
  return generateImpl(prompt_body, system_prompt_override, nullptr, SamplingOverride{});
}

GenerationTrace Generator::generateWithSystemPrompt(const std::string& prompt_body,
                                                    const std::string& system_prompt_override,
                                                    const SamplingOverride& sampling) const {
  return generateImpl(prompt_body, system_prompt_override, nullptr, sampling);
}

GenerationTrace Generator::generateImpl(const std::string& prompt_body,
                                        const std::string& system_prompt,
                                        const TokenCallback& on_token,
                                        const SamplingOverride& sampling) const {
  const float temperature = sampling.temperature >= 0.0F ? sampling.temperature : config_.temperature;
  const uint32_t seed = config_.seed + sampling.seed_offset;
  if (model_ == nullptr || vocab_ == nullptr) {
    throw std::runtime_error("Generator model is not initialized.");
  }

  GenerationTrace trace;
  trace.prompt_body = config_.reasoning_suppress_marker.empty()
                          ? prompt_body
                          : prompt_body + config_.reasoning_suppress_marker + "\n";
  trace.final_prompt = buildFinalPrompt(trace.prompt_body, system_prompt);

  const int n_prompt =
      -llama_tokenize(vocab_, trace.final_prompt.c_str(), static_cast<int32_t>(trace.final_prompt.size()), nullptr, 0, true, true);
  if (n_prompt <= 0) {
    throw std::runtime_error("Failed to tokenize prompt.");
  }
  trace.prompt_tokens_before_truncation = n_prompt;

  std::vector<llama_token> prompt_tokens(static_cast<size_t>(n_prompt));
  if (llama_tokenize(vocab_,
                     trace.final_prompt.c_str(),
                     static_cast<int32_t>(trace.final_prompt.size()),
                     prompt_tokens.data(),
                     static_cast<int32_t>(prompt_tokens.size()),
                     true,
                     true) < 0) {
    throw std::runtime_error("Failed to tokenize prompt into token buffer.");
  }

  const int generation_limit =
      std::max(1, sampling.max_new_tokens >= 0 ? sampling.max_new_tokens : config_.max_new_tokens);
  const int max_prompt_tokens = std::max(16, context_limit_ - generation_limit);
  if (static_cast<int>(prompt_tokens.size()) > max_prompt_tokens) {
    trace.prompt_truncated = true;
    // Drop from the MIDDLE (the overflowing retrieved context), preserving the
    // head (BOS + system prompt / template preamble) and the tail (the query and
    // output marker, which carry the actual question). Dropping the head instead
    // — as this did before — deletes BOS and the system instructions, so a
    // truncated run measures a structurally broken prompt rather than the RAG
    // condition under test.
    int head_keep = 0;
    if (!system_prompt.empty()) {
      const int system_tokens =
          -llama_tokenize(vocab_, system_prompt.c_str(),
                          static_cast<int32_t>(system_prompt.size()), nullptr, 0, true, true);
      if (system_tokens > 0) {
        head_keep = system_tokens;
      }
    }
    // Never let the head consume the whole budget; always leave room for the tail.
    head_keep = std::max(0, std::min(head_keep, max_prompt_tokens / 2));
    const int total = static_cast<int>(prompt_tokens.size());
    const int tail_keep = max_prompt_tokens - head_keep;
    prompt_tokens.erase(prompt_tokens.begin() + head_keep,
                        prompt_tokens.begin() + (total - tail_keep));
  }
  trace.prompt_tokens = static_cast<int>(prompt_tokens.size());
  const int required_n_batch = computeRequiredBatchSize(static_cast<int>(prompt_tokens.size()));

  auto sampler_params = llama_sampler_chain_default_params();
  std::unique_ptr<llama_sampler, SamplerDeleter> sampler(llama_sampler_chain_init(sampler_params));
  if (!sampler) {
    throw std::runtime_error("Failed to create llama sampler chain.");
  }

  if (config_.repetition_penalty_last_n != 0 && config_.repetition_penalty != 1.0F) {
    llama_sampler_chain_add(sampler.get(), makePenaltiesSampler(vocab_, config_.repetition_penalty_last_n,
                                                                config_.repetition_penalty));
  }

  if (temperature <= 0.0F) {
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
  } else {
    if (config_.top_k > 0) {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(config_.top_k));
    }
    if (config_.top_p > 0.0F && config_.top_p <= 1.0F) {
      llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(config_.top_p, 1));
    }
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(temperature));
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));
  }

  std::lock_guard<std::mutex> lock(ctx_mutex_);
  if (ctx_ == nullptr || required_n_batch > ctx_n_batch_) {
    recreateContextLocked(required_n_batch);
  }
  llama_memory_clear(llama_get_memory(ctx_), false);

  llama_batch batch = llama_batch_get_one(prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size()));

  if (llama_model_has_encoder(model_)) {
    if (llama_encode(ctx_, batch) != 0) {
      throw std::runtime_error("llama_encode failed.");
    }
    llama_token decoder_start = llama_model_decoder_start_token(model_);
    if (decoder_start == LLAMA_TOKEN_NULL) {
      decoder_start = llama_vocab_bos(vocab_);
    }
    batch = llama_batch_get_one(&decoder_start, 1);
  }

  trace.output_text.reserve(1024);
  int output_tokens = 0;

  for (int generated = 0; generated < generation_limit; ++generated) {
    if (llama_decode(ctx_, batch) != 0) {
      throw std::runtime_error("llama_decode failed.");
    }

    llama_token token = llama_sampler_sample(sampler.get(), ctx_, -1);
    if (llama_vocab_is_eog(vocab_, token)) {
      break;
    }

    char piece[256];
    const int n = llama_token_to_piece(vocab_, token, piece, sizeof(piece), 0, true);
    if (n < 0) {
      throw std::runtime_error("llama_token_to_piece failed.");
    }
    trace.output_text.append(piece, piece + n);
    ++output_tokens;
    if (on_token && n > 0) {
      on_token(std::string(piece, piece + n));
    }
    if (sampling.apply_stop_strings && trimAtStopString(trace.output_text)) {
      break;
    }

    // NOTE: do not call llama_sampler_accept here. llama_sampler_sample()
    // already accepts the sampled token internally; a second accept double-counts
    // every token in the repetition-penalty ring buffer, halving the effective
    // penalty window.
    batch = llama_batch_get_one(&token, 1);
  }
  trace.output_tokens = output_tokens;
  stripReasoningBlock(trace.output_text);

  return trace;
}

}  // namespace rag
