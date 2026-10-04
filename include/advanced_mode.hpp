#pragma once

#include <string>

namespace rag {

enum class AdvancedMode {
  None,
  QueryRewrite,
  Hyde,
  Rerank,
  Mmr,
  SentenceWindow,
  ContextualCompression,
  // LLMLingua-2: a dedicated token classifier drops low-information words from
  // each retrieved chunk. Same slot as ContextualCompression, but no generator
  // call — it separates "compressing the context hurts" from "the 4B is a poor
  // extractor" (review, 2026-10-04).
  Llmlingua2,
};

AdvancedMode advancedModeFromString(const std::string& value);
std::string advancedModeToString(AdvancedMode mode);

// Does this mode reach the generator to do its own work, before the final
// answer? This is the split the hypothesis is built on (research_proposal
// §2.2): query_rewrite (1 call), hyde (N), contextual_compression (top_k) do;
// rerank and mmr do not. A retrieval-only run can skip loading the GGUF
// entirely for the modes that return false.
bool advancedModeUsesGenerator(AdvancedMode mode);

// Did the mode's transform actually change anything on this query?
//
// `transform_used_fallback` only reports the defensive path — empty or otherwise
// unusable model output. A transform that hands its input straight back takes
// the success path, so a run could report 300 successful rewrites while 252 of
// them retrieved with a byte-identical query (SciFact, 2026-08-01). NoOp
// separates "ran, changed nothing" from both "ran, changed something" and
// "failed, reverted" — which matters because a no-op and a fallback produce the
// same output for opposite reasons.
enum class TechniqueEffect {
  NotApplicable,  // advanced=none, or the mode did not reach its transform
  Applied,
  NoOp,
  Fallback,
};

std::string techniqueEffectToString(TechniqueEffect effect);

}  // namespace rag
