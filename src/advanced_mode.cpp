#include "advanced_mode.hpp"

#include <stdexcept>

namespace rag {

AdvancedMode advancedModeFromString(const std::string& value) {
  if (value.empty() || value == "none") {
    return AdvancedMode::None;
  }
  if (value == "query_rewrite") {
    return AdvancedMode::QueryRewrite;
  }
  if (value == "hyde") {
    return AdvancedMode::Hyde;
  }
  if (value == "rerank") {
    return AdvancedMode::Rerank;
  }
  if (value == "mmr") {
    return AdvancedMode::Mmr;
  }
  if (value == "sentence_window") {
    return AdvancedMode::SentenceWindow;
  }
  if (value == "contextual_compression") {
    return AdvancedMode::ContextualCompression;
  }
  if (value == "llmlingua2") {
    return AdvancedMode::Llmlingua2;
  }

  throw std::runtime_error("Unsupported advanced mode: " + value);
}

std::string advancedModeToString(const AdvancedMode mode) {
  switch (mode) {
    case AdvancedMode::None:
      return "none";
    case AdvancedMode::QueryRewrite:
      return "query_rewrite";
    case AdvancedMode::Hyde:
      return "hyde";
    case AdvancedMode::Rerank:
      return "rerank";
    case AdvancedMode::Mmr:
      return "mmr";
    case AdvancedMode::SentenceWindow:
      return "sentence_window";
    case AdvancedMode::ContextualCompression:
      return "contextual_compression";
    case AdvancedMode::Llmlingua2:
      return "llmlingua2";
  }

  throw std::runtime_error("Unknown advanced mode enum value.");
}

bool advancedModeUsesGenerator(const AdvancedMode mode) {
  switch (mode) {
    case AdvancedMode::QueryRewrite:
    case AdvancedMode::Hyde:
    case AdvancedMode::ContextualCompression:
      return true;
    case AdvancedMode::None:
    case AdvancedMode::Rerank:
    case AdvancedMode::Mmr:
    case AdvancedMode::SentenceWindow:
    case AdvancedMode::Llmlingua2:
      return false;
  }

  throw std::runtime_error("Unknown advanced mode enum value.");
}

std::string techniqueEffectToString(const TechniqueEffect effect) {
  switch (effect) {
    case TechniqueEffect::NotApplicable:
      return "not_applicable";
    case TechniqueEffect::Applied:
      return "applied";
    case TechniqueEffect::NoOp:
      return "noop";
    case TechniqueEffect::Fallback:
      return "fallback";
  }

  throw std::runtime_error("Unknown technique effect enum value.");
}

}  // namespace rag
