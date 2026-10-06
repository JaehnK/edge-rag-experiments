#include <cassert>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "advanced_mode.hpp"
#include "advanced_query_transformer.hpp"
#include "bert_basic_tokenizer.hpp"
#include "contextual_compressor.hpp"
#include "gold_order.hpp"
#include "reranker_input.hpp"
#include "hyde_transformer.hpp"
#include "mmr.hpp"
#include "query_request_io.hpp"
#include "reranker.hpp"
#include "sentence_window.hpp"
#include "context_source.hpp"
#include "hyde_transformer.hpp"
#include "reasoning_output.hpp"
#include "technique_effect.hpp"
#include "text_chunker.hpp"

namespace {

void require(bool condition, const char* message) {
  if (!condition) {
    throw std::runtime_error(message);
  }
}

void expectUnsupportedAdvancedMode() {
  bool threw = false;
  try {
    (void)rag::advancedModeFromString("unknown_mode");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "unknown advanced mode must throw");
}

std::filesystem::path writeTempJson(const std::string& name, const std::string& body) {
  const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("failed to write temp request json");
  }
  out << body;
  return path;
}

void testAdvancedModeParser() {
  require(rag::advancedModeFromString("") == rag::AdvancedMode::None, "empty advanced mode must be none");
  require(rag::advancedModeFromString("none") == rag::AdvancedMode::None, "none mode parse failed");
  require(rag::advancedModeFromString("query_rewrite") == rag::AdvancedMode::QueryRewrite,
          "query_rewrite mode parse failed");
  require(rag::advancedModeFromString("hyde") == rag::AdvancedMode::Hyde, "hyde mode parse failed");
  require(rag::advancedModeFromString("rerank") == rag::AdvancedMode::Rerank, "rerank mode parse failed");
  require(rag::advancedModeFromString("sentence_window") == rag::AdvancedMode::SentenceWindow,
          "sentence_window mode parse failed");
  require(rag::advancedModeFromString("contextual_compression") == rag::AdvancedMode::ContextualCompression,
          "contextual_compression mode parse failed");
  require(rag::advancedModeToString(rag::AdvancedMode::Hyde) == "hyde", "hyde mode stringify failed");
  expectUnsupportedAdvancedMode();
}

void testRequestDefaultAdvancedMode() {
  const auto path = writeTempJson("rag_contract_default_request.json", R"({"question":"What is RAG?"})");
  const rag::query::QueryRequest request = rag::query::loadRequestFromJson(path.string());
  std::filesystem::remove(path);

  require(request.question == "What is RAG?", "question parse failed");
  require(request.advanced == rag::AdvancedMode::None, "missing advanced field must default to none");
}

void testRequestAdvancedMode() {
  const auto path =
      writeTempJson("rag_contract_hyde_request.json", R"({"question":"What is RAG?","advanced":"hyde"})");
  const rag::query::QueryRequest request = rag::query::loadRequestFromJson(path.string());
  std::filesystem::remove(path);

  require(request.question == "What is RAG?", "question parse failed");
  require(request.advanced == rag::AdvancedMode::Hyde, "advanced field parse failed");
}

void testRequestRejectsInvalidAdvancedMode() {
  const auto path =
      writeTempJson("rag_contract_invalid_request.json", R"({"question":"What is RAG?","advanced":"invalid"})");

  bool threw = false;
  try {
    (void)rag::query::loadRequestFromJson(path.string());
  } catch (const std::runtime_error&) {
    threw = true;
  }
  std::filesystem::remove(path);

  require(threw, "invalid advanced request field must throw");
}

void testQueryRewritePrompt() {
  const std::string query = "0-dimensional biomaterials show inductive properties.";
  const std::string prompt = rag::buildQueryRewritePrompt(query);
  require(prompt.find(query) != std::string::npos, "rewrite prompt must include query");
  require(prompt.find("[Rewritten Query]") != std::string::npos, "rewrite prompt must request rewritten query");
}

void testQueryRewriteSanitizer() {
  const rag::QueryTransformResult rewritten =
      rag::sanitizeQueryRewrite("\n  \"biomaterials inductive properties\"  \nextra line", "fallback query");
  require(!rewritten.used_fallback, "valid rewrite must not fallback");
  require(rewritten.text == "biomaterials inductive properties", "rewrite sanitizer should keep first clean line");
}

void testQueryRewriteFallback() {
  const rag::QueryTransformResult rewritten = rag::sanitizeQueryRewrite(" \n\t\n", "fallback query");
  require(rewritten.used_fallback, "blank rewrite must fallback");
  require(rewritten.text == "fallback query", "blank rewrite fallback text mismatch");
}

void testHydePrompt() {
  const std::string query = "Who invented the frisbee?";
  const std::string prompt = rag::buildHydePrompt(query);
  require(prompt.find(query) != std::string::npos, "HyDE prompt must include query");
  require(prompt.find("[Hypothetical Document]") != std::string::npos, "HyDE prompt must request document");
}

void testHydeSanitizer() {
  const rag::HydeTransformResult result = rag::sanitizeHydeDocument("  A short retrieval document.\n", "fallback");
  require(!result.used_fallback, "valid HyDE document must not fallback");
  require(result.document == "A short retrieval document.", "HyDE sanitizer trim failed");
}

void testHydeFallback() {
  const rag::HydeTransformResult result = rag::sanitizeHydeDocument("\n \t", "fallback query");
  require(result.used_fallback, "blank HyDE document must fallback");
  require(result.document == "fallback query", "HyDE fallback text mismatch");
}





rag::RetrievedChunk makeCandidate(int64_t chunk_id, const std::string& text, float dense_score) {
  rag::RetrievedChunk candidate;
  candidate.chunk.chunk_id = chunk_id;
  candidate.chunk.doc_id = "doc-" + std::to_string(chunk_id);
  candidate.chunk.text = text;
  candidate.score = dense_score;
  return candidate;
}

void testRerankByLexicalOverlap() {
  const std::vector<rag::RetrievedChunk> candidates = {
      makeCandidate(1, "unrelated cooking recipe", 0.95F),
      makeCandidate(2, "biomaterials show inductive properties", 0.60F),
      makeCandidate(3, "inductive biomaterials evidence", 0.50F),
  };

  const std::vector<rag::RetrievedChunk> reranked =
      rag::rerankByLexicalOverlap("Do biomaterials show inductive properties?", candidates, 2);

  require(reranked.size() == 2, "rerank must return top_k candidates");
  require(reranked.front().chunk.chunk_id == 2, "rerank should prefer strongest lexical overlap");
  require(reranked.front().has_rerank_score, "reranked result must mark rerank score");
  require(reranked.front().rerank_score > reranked.back().rerank_score, "rerank scores must be ordered");
}

void testRerankZeroTopK() {
  const std::vector<rag::RetrievedChunk> candidates = {makeCandidate(1, "text", 0.1F)};
  require(rag::rerankByLexicalOverlap("text", candidates, 0).empty(), "top_k <= 0 must return empty rerank");
}

rag::RetrievedChunk makeHit(const std::string& doc_id,
                            const int sentence_begin,
                            const int sentence_end,
                            const std::string& text) {
  rag::RetrievedChunk hit;
  hit.chunk.chunk_id = 1;
  hit.chunk.doc_id = doc_id;
  hit.chunk.sentence_begin = sentence_begin;
  hit.chunk.sentence_end = sentence_end;
  hit.chunk.text = text;
  hit.score = 0.9F;
  return hit;
}

std::vector<rag::DocumentSentence> sampleSentences() {
  return {
      rag::DocumentSentence{"doc-1", 0, "Cats sleep quietly."},
      rag::DocumentSentence{"doc-1", 1, "Quantum biomaterials induce bone growth."},
      rag::DocumentSentence{"doc-1", 2, "Dogs bark loudly."},
      rag::DocumentSentence{"doc-2", 0, "Biomaterials appear in another document."},
  };
}

void testChunkerBuildsSentenceMetadata() {
  const std::vector<rag::Document> docs = {
      rag::Document{"doc-1", "", "Alpha beta. Gamma delta. Epsilon zeta."},
  };

  rag::TextChunker chunker(4, 0);
  const rag::ChunkingResult result = chunker.chunkDocumentsWithSentences(docs);

  require(result.sentences.size() == 3, "chunker must split document sentences");
  require(result.chunks.size() == 2, "chunker must preserve chunking cadence");
  require(result.chunks.front().doc_chunk_index == 0, "first chunk doc index mismatch");
  require(result.chunks.front().sentence_begin == 0, "first chunk sentence_begin mismatch");
  require(result.chunks.front().sentence_end == 2, "first chunk sentence_end mismatch");
  require(result.chunks.back().sentence_begin == 2, "second chunk sentence_begin mismatch");
  require(result.chunks.back().sentence_end == 3, "second chunk sentence_end mismatch");
}

void testRepresentativeSentenceSelection() {
  const rag::RetrievedChunk hit = makeHit("doc-1", 0, 3, "full hit text");
  const int selected = rag::selectRepresentativeSentence("biomaterials bone", hit, sampleSentences());
  require(selected == 1, "representative sentence should maximize lexical overlap inside hit range");
}

void testSentenceWindowExpansion() {
  const rag::RetrievedChunk hit = makeHit("doc-1", 0, 3, "full hit text");
  const std::vector<rag::RetrievedChunk> expanded =
      rag::expandSentenceWindows("biomaterials bone", {hit}, sampleSentences(), 1);

  require(expanded.size() == 1, "sentence window must preserve hit count");
  require(expanded.front().chunk.doc_id == "doc-1", "sentence window must preserve doc_id");
  require(expanded.front().chunk.sentence_begin == 0, "sentence window begin mismatch");
  require(expanded.front().chunk.sentence_end == 3, "sentence window end mismatch");
  require(expanded.front().chunk.text ==
              "Cats sleep quietly. Quantum biomaterials induce bone growth. Dogs bark loudly.",
          "sentence window text mismatch");
}

void testSentenceWindowSizeZero() {
  const rag::RetrievedChunk hit = makeHit("doc-1", 0, 3, "full hit text");
  const std::vector<rag::RetrievedChunk> expanded =
      rag::expandSentenceWindows("biomaterials bone", {hit}, sampleSentences(), 0);

  require(expanded.size() == 1, "window_size=0 must preserve hit count");
  require(expanded.front().chunk.text == "Quantum biomaterials induce bone growth.",
          "window_size=0 must keep selected sentence only");
  require(expanded.front().chunk.sentence_begin == 1, "window_size=0 begin mismatch");
  require(expanded.front().chunk.sentence_end == 2, "window_size=0 end mismatch");
}

void testSentenceWindowLegacyFallback() {
  const rag::RetrievedChunk hit = makeHit("doc-1", -1, -1, "legacy chunk text");
  const std::vector<rag::RetrievedChunk> expanded =
      rag::expandSentenceWindows("biomaterials bone", {hit}, sampleSentences(), 1);

  require(expanded.size() == 1, "legacy fallback must preserve hit count");
  require(expanded.front().chunk.text == "legacy chunk text", "legacy fallback must preserve text");
}

void testSentenceWindowCrossDocIsolation() {
  const rag::RetrievedChunk hit = makeHit("doc-2", 0, 1, "doc two hit");
  const std::vector<rag::RetrievedChunk> expanded =
      rag::expandSentenceWindows("biomaterials", {hit}, sampleSentences(), 1);

  require(expanded.size() == 1, "cross-doc test must preserve hit count");
  require(expanded.front().chunk.doc_id == "doc-2", "cross-doc test must preserve doc_id");
  require(expanded.front().chunk.text == "Biomaterials appear in another document.",
          "sentence window must not include other documents");
}


void testSentenceWindowDeduplicatesIdenticalWindows() {
  // Two overlapping chunks of the same document that expand to the same window.
  const std::vector<rag::RetrievedChunk> hits = {makeHit("doc-1", 0, 3, "chunk a"),
                                                 makeHit("doc-1", 1, 3, "chunk b")};
  const std::vector<rag::RetrievedChunk> expanded =
      rag::expandSentenceWindows("biomaterials bone", hits, sampleSentences(), 1);

  require(expanded.size() == 1, "identical sentence windows must be deduplicated");
  require(expanded.front().chunk.sentence_begin == 0, "surviving window begin mismatch");
  require(expanded.front().chunk.sentence_end == 3, "surviving window end mismatch");
}

void testSentenceIndexRangeIsScopedToDocument() {
  const auto sentences = sampleSentences();
  const rag::SentenceIndex index(sentences);

  const auto doc1 = index.range("doc-1", 0, 3);
  require(doc1.size() == 3, "doc-1 window size mismatch");
  require(doc1.front()->sentence_index == 0 && doc1.back()->sentence_index == 2, "doc-1 window ordering mismatch");

  const auto doc2 = index.range("doc-2", 0, 3);
  require(doc2.size() == 1, "doc-2 must not pull in other documents");

  require(index.range("missing-doc", 0, 3).empty(), "unknown doc must yield an empty range");
  require(index.range("doc-1", 5, 9).empty(), "out-of-range window must be empty");
}

void testBasicTokenizerHandlesUtf8() {
  // Byte-wise tokenization used to turn each continuation byte into its own
  // "word", so `café` produced caf + two unmatchable fragments.
  const auto accented = rag::bertBasicTokenize("Caf\xC3\xA9 au lait", true);
  require(accented.size() == 3, "accented input token count mismatch");
  require(accented[0] == "cafe", "lowercase + accent strip failed for cafe");

  // Combining-mark form must normalize to the same token as the precomposed one.
  const auto decomposed = rag::bertBasicTokenize("Cafe\xCC\x81", true);
  require(decomposed.size() == 1 && decomposed[0] == "cafe", "combining mark must be stripped");

  // Curly quotes / en dash are punctuation: their own tokens, word left intact.
  const auto punctuation = rag::bertBasicTokenize("don\xE2\x80\x99t\xE2\x80\x94stop", true);
  require(punctuation.size() == 5, "unicode punctuation must split into standalone tokens");
  require(punctuation[0] == "don" && punctuation[2] == "t" && punctuation[4] == "stop",
          "unicode punctuation split mismatch");

  // CJK ideographs are one token each.
  const auto cjk = rag::bertBasicTokenize("\xE6\x97\xA5\xE6\x9C\xAC", true);
  require(cjk.size() == 2, "CJK characters must each be their own token");

  // Characters without a canonical decomposition survive unchanged, as in HF.
  const auto no_decomp = rag::bertBasicTokenize("\xC3\xB8l", true);
  require(no_decomp.size() == 1 && no_decomp[0] == "\xC3\xB8l", "non-decomposable letter must be preserved");

  // Truncated UTF-8 must not hang or emit garbage words.
  const auto truncated = rag::bertBasicTokenize("abc\xC3", true);
  require(truncated.size() == 1 && truncated[0] == "abc", "invalid trailing byte must be dropped");

  require(rag::utf8Length("caf\xC3\xA9") == 4, "utf8Length must count code points");
}

void testHydeSanitizerStripsMarkersAndMarkdown() {
  // Shape the model actually produces on the Pi (observed 2026-08-01): a bold
  // section header followed by markdown-bulleted prose.
  const std::string generated =
      "**Hypothetical Document:**\n"
      "\n"
      "*   **Question:** Does cardiac injury increase mortality?\n"
      "Cardiac troponin elevation predicted in-hospital death.";
  const rag::HydeTransformResult result = rag::sanitizeHydeDocument(generated, "fallback query");

  require(!result.used_fallback, "hyde sanitizer must not fall back on valid markdown output");
  require(result.document.rfind("Hypothetical Document", 0) != 0,
          "hyde document must not start with the model's section header");
  require(result.document.find('*') == std::string::npos, "hyde document must not keep markdown emphasis");
  require(result.document.rfind("Question: Does cardiac injury", 0) == 0,
          "hyde document must start with the generated content");
  require(result.document.find("troponin") != std::string::npos, "hyde document must keep the body text");
}

void testHydeSanitizerKeepsPlainProse() {
  const rag::HydeTransformResult result =
      rag::sanitizeHydeDocument("Cardiac injury is associated with higher mortality.", "fallback");
  require(!result.used_fallback, "plain prose must not fall back");
  require(result.document == "Cardiac injury is associated with higher mortality.",
          "plain prose must pass through unchanged");
}

void testHydeSanitizerFallsBackOnMarkerOnlyOutput() {
  const rag::HydeTransformResult result = rag::sanitizeHydeDocument("[Hypothetical Document]\n\n", "fallback query");
  require(result.used_fallback, "marker-only output must fall back to the original query");
  require(result.document == "fallback query", "fallback document mismatch");
}

void testBasicTokenizerPreservesCaseWhenNotLowercasing() {
  const auto tokens = rag::bertBasicTokenize("Caf\xC3\xA9", false);
  require(tokens.size() == 1, "no-lowercase token count mismatch");
  require(tokens[0] == "Caf\xC3\xA9", "accents must be kept when do_lower_case is false");
}


rag::RetrievedChunk chunkWithText(const std::string& doc_id, const std::string& text) {
  rag::RetrievedChunk c;
  c.chunk.doc_id = doc_id;
  c.chunk.text = text;
  return c;
}

// The defect this instrumentation exists for: sanitizeQueryRewrite returns the
// success path when the model echoes the query back, so a run reported 300
// rewrites while 252 of them retrieved with the original string.
void testEchoedRewriteIsNoOpNotSuccess() {
  const std::string query = "ALDH1 expression is associated with poorer prognosis.";
  const rag::QueryTransformResult echoed = rag::sanitizeQueryRewrite(query, query);
  require(!echoed.used_fallback, "echoing the query is not the fallback path");
  require(rag::classifyTextTransform(echoed.used_fallback, query, echoed.text) ==
              rag::TechniqueEffect::NoOp,
          "an unchanged rewrite must classify as noop, not applied");
}

void testChangedRewriteIsApplied() {
  require(rag::classifyTextTransform(false, "who wrote Dune", "Dune novel author") ==
              rag::TechniqueEffect::Applied,
          "a changed query must classify as applied");
}

// A no-op and a fallback both retrieve with the original query, so they are
// indistinguishable downstream unless the fallback flag wins here.
void testFallbackOutranksNoOp() {
  require(rag::classifyTextTransform(true, "same", "same") == rag::TechniqueEffect::Fallback,
          "fallback must not be reported as noop");
}

// Transforms round-trip through the generator; a stray newline is not a change.
void testWhitespaceOnlyDifferenceIsNoOp() {
  require(rag::classifyTextTransform(false, "a b c", "  a   b  c\n") == rag::TechniqueEffect::NoOp,
          "whitespace-only differences must not count as applied");
}

void testRerankKeepingRetrievalOrderIsNoOp() {
  const std::vector<rag::RetrievedChunk> before = {chunkWithText("d1", "alpha"), chunkWithText("d2", "beta")};
  require(rag::classifyContextTransform(false, before, before) == rag::TechniqueEffect::NoOp,
          "a reranker returning the retrieval order unchanged is a noop");

  const std::vector<rag::RetrievedChunk> reordered = {chunkWithText("d2", "beta"), chunkWithText("d1", "alpha")};
  require(rag::classifyContextTransform(false, before, reordered) == rag::TechniqueEffect::Applied,
          "a reordered selection is applied");
}

void testContextTransformDetectsSizeChange() {
  const std::vector<rag::RetrievedChunk> before = {chunkWithText("d1", "alpha")};
  const std::vector<rag::RetrievedChunk> expanded = {chunkWithText("d1", "alpha"), chunkWithText("d1", "gamma")};
  require(rag::classifyContextTransform(false, before, expanded) == rag::TechniqueEffect::Applied,
          "a sentence window that added a chunk is applied");
}

// Compression replaces N chunks with one, so a selection comparison would call
// every run "applied". Only the concatenated text can tell an echo apart.
void testCompressionEchoIsNoOp() {
  const std::vector<rag::RetrievedChunk> before = {chunkWithText("d1", "alpha"), chunkWithText("d2", "beta")};
  const std::vector<rag::RetrievedChunk> echoed = {chunkWithText("compressed", "alpha beta")};
  require(rag::classifyCompression(false, before, echoed) == rag::TechniqueEffect::NoOp,
          "a compressor echoing its input is a noop");

  const std::vector<rag::RetrievedChunk> shortened = {chunkWithText("compressed", "alpha")};
  require(rag::classifyCompression(false, before, shortened) == rag::TechniqueEffect::Applied,
          "a compressor that dropped text is applied");
}

void testTechniqueEffectStrings() {
  require(rag::techniqueEffectToString(rag::TechniqueEffect::NotApplicable) == "not_applicable", "n/a string");
  require(rag::techniqueEffectToString(rag::TechniqueEffect::Applied) == "applied", "applied string");
  require(rag::techniqueEffectToString(rag::TechniqueEffect::NoOp) == "noop", "noop string");
  require(rag::techniqueEffectToString(rag::TechniqueEffect::Fallback) == "fallback", "fallback string");
}


rag::query::QueryRequest parseRequest(const char* name, const std::string& body) {
  const auto path = writeTempJson(name, body);
  const rag::query::QueryRequest request = rag::query::loadRequestFromJson(path.string());
  std::filesystem::remove(path);
  return request;
}

bool requestRejects(const char* name, const std::string& body) {
  const auto path = writeTempJson(name, body);
  bool threw = false;
  try {
    const rag::query::QueryRequest request = rag::query::loadRequestFromJson(path.string());
    rag::query::validateRequest(request);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  std::filesystem::remove(path);
  return threw;
}

void testContextSourceDefaultsToRetrieved() {
  const auto request = parseRequest("rag_ctx_default.json", R"({"question":"q"})");
  require(request.context_source == rag::ContextSource::Retrieved,
          "a request without context_source must run the normal pipeline");
  require(request.oracle_contexts.empty(), "no oracle contexts by default");
}

void testClosedBookParses() {
  const auto request =
      parseRequest("rag_ctx_closed.json", R"({"question":"q","context_source":"closed_book"})");
  require(request.context_source == rag::ContextSource::ClosedBook, "closed_book parse failed");
}

void testOracleAcceptsStringsAndObjects() {
  const auto request = parseRequest(
      "rag_ctx_oracle.json",
      R"({"question":"q","context_source":"oracle","oracle_contexts":["plain",{"doc_id":"d7","text":"rich"}]})");
  require(request.oracle_contexts.size() == 2, "both entry shapes must parse");
  require(request.oracle_contexts[0].doc_id.empty(), "a bare string carries no provenance");
  require(request.oracle_contexts[0].text == "plain", "string entry text");
  require(request.oracle_contexts[1].doc_id == "d7", "object entry keeps doc_id");
  require(request.oracle_contexts[1].text == "rich", "object entry text");
}

// Retrieving because the caller forgot the gold passages would turn the ceiling
// condition back into an ordinary run, and no downstream column would show it.
void testOracleWithoutContextsIsRejected() {
  require(requestRejects("rag_ctx_oracle_empty.json", R"({"question":"q","context_source":"oracle"})"),
          "oracle without oracle_contexts must be rejected, not silently retrieved");
}

void testOracleContextsWithoutOracleSourceIsRejected() {
  require(requestRejects("rag_ctx_stray_oracle.json", R"({"question":"q","oracle_contexts":["x"]})"),
          "gold passages sent to a retrieved run must be rejected as contradictory");
}

void testContextSourceStrings() {
  require(rag::contextSourceToString(rag::ContextSource::Retrieved) == "retrieved", "retrieved string");
  require(rag::contextSourceToString(rag::ContextSource::ClosedBook) == "closed_book", "closed_book string");
  require(rag::contextSourceToString(rag::ContextSource::Oracle) == "oracle", "oracle string");
  require(rag::contextSourceFromString("") == rag::ContextSource::Retrieved, "empty defaults to retrieved");

  bool threw = false;
  try {
    (void)rag::contextSourceFromString("gold");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "unknown context source must throw");
}


std::string stripped(std::string text) {
  rag::stripReasoningBlock(text);
  return text;
}

void testEmptyReasoningBlockIsRemoved() {
  require(stripped("<think>\n\n</think>\n\nSUPPORTS") == "SUPPORTS",
          "/no_think still emits the markers; the answer is what follows them");
}

// The failure that motivated this: the auxiliary generations take the first
// non-empty line, so an unstripped reply made "<think>" the retrieval query —
// and the hygiene counter called it `applied`, because it did differ.
void testReasoningMarkerNeverBecomesTheFirstLine() {
  const std::string out = stripped("<think>\n\n</think>\n\nVitamin B12 deficiency raises homocysteine.");
  require(out.rfind("<think>", 0) != 0, "reply must not start with the reasoning marker");
  require(out == "Vitamin B12 deficiency raises homocysteine.", "answer text must survive intact");
}

void testFilledReasoningBlockIsRemoved() {
  require(stripped("<think>\nWeighing the evidence...\n</think>\nNo.") == "No.",
          "a non-empty reasoning block is dropped too");
}

// Reasoning ran past max_new_tokens: there is no answer in the reply at all.
// Empty is the honest result — the sanitizers then take their fallback path.
void testUnclosedReasoningBlockLeavesNothing() {
  require(stripped("<think>\nOkay, let me think about ALDH1 and whether") == "",
          "a truncated thought must not be handed downstream as the answer");
}

void testTextWithoutReasoningIsUntouched() {
  require(stripped("The claim is supported.") == "The claim is supported.",
          "models without a reasoning mode must be unaffected");
  require(stripped("") == "", "empty stays empty");
}


// LangChain's LLMChainExtractor prompt is reproduced verbatim because the
// emphasis markers do the work: without *AS IS* and *DO NOT* edit the model
// summarises, and a summary can assert things the passage never said.
void testCompressionPromptCarriesTheExtractionContract() {
  const rag::RetrievedChunk ctx = chunkWithText("d1", "ALDH1 correlated with poor prognosis.");
  const std::string prompt = rag::buildContextualCompressionPrompt("Is ALDH1 prognostic?", ctx);

  require(prompt.find("*AS IS*") != std::string::npos, "extraction must be demanded verbatim");
  require(prompt.find("*DO NOT* edit") != std::string::npos, "editing must be forbidden");
  require(prompt.find(rag::kCompressionNoOutput) != std::string::npos, "NO_OUTPUT must be offered");
  require(prompt.find("Is ALDH1 prognostic?") != std::string::npos, "question must appear");
  require(prompt.find(ctx.chunk.text) != std::string::npos, "the passage must appear");
}

// One document per call. A prompt holding several would be asking the model to
// synthesise across them, which is a different and harder task.
void testCompressionPromptHoldsOneDocument() {
  const rag::RetrievedChunk a = chunkWithText("d1", "FIRST PASSAGE");
  const rag::RetrievedChunk b = chunkWithText("d2", "SECOND PASSAGE");
  const std::string prompt = rag::buildContextualCompressionPrompt("q", a);

  require(prompt.find("FIRST PASSAGE") != std::string::npos, "the given passage appears");
  require(prompt.find("SECOND PASSAGE") == std::string::npos, "no other passage may leak in");
  (void)b;
}

// The extract replaces the text and nothing else, so doc_id survives and
// retrieval metrics stay computable without a provenance side-channel.
void testCompressionKeepsDocumentIdentity() {
  rag::RetrievedChunk original = chunkWithText("doc-42", "Long passage with one useful clause and much else.");
  original.score = 0.87F;

  const auto out = rag::compressSingleContext("one useful clause", original);

  require(!out.dropped && !out.used_fallback, "a normal extract is neither dropped nor a fallback");
  require(out.context.chunk.doc_id == "doc-42", "doc_id must survive compression");
  require(out.context.score == 0.87F, "retrieval score must survive compression");
  require(out.context.chunk.text == "one useful clause", "text is replaced by the extract");
}

void testCompressionNoOutputDropsTheDocument() {
  const rag::RetrievedChunk original = chunkWithText("d1", "Irrelevant passage.");
  const auto out = rag::compressSingleContext("NO_OUTPUT", original);

  require(out.dropped, "NO_OUTPUT must drop the document from the prompt");
  require(!out.used_fallback, "answering NO_OUTPUT is a correct answer, not a failure");
}

// Observed on the Pi: gemma-3-270m answered "No_OUTPUT". An exact match filed
// that token as the extracted evidence and passed it to the generator.
void testCompressionNoOutputIsCaseInsensitive() {
  const rag::RetrievedChunk original = chunkWithText("d1", "Irrelevant passage.");
  for (const char* reply : {"No_OUTPUT", "no_output", " NO_output \n"}) {
    require(rag::compressSingleContext(reply, original).dropped,
            "NO_OUTPUT must be recognised whatever the casing");
  }
}

// Empty output is the model failing, not the model saying "nothing relevant".
// Keeping the passage untouched is safer than dropping evidence on a glitch.
void testCompressionEmptyOutputKeepsTheDocument() {
  const rag::RetrievedChunk original = chunkWithText("d1", "Original passage.");
  const auto out = rag::compressSingleContext("   \n  ", original);

  require(out.used_fallback, "empty output is a fallback");
  require(!out.dropped, "a fallback must not silently discard the passage");
  require(out.context.chunk.text == "Original passage.", "the original text is kept");
}


// HyDE's prompts name the document genre per dataset — SciFact asks for a
// "scientific paper passage" — which is what aims the hypothetical document at
// the part of the embedding space where paper abstracts live.
void testHydeTemplateSubstitutesTheClaim() {
  const std::string tmpl = "Please write a scientific paper passage to support/refute the claim.\nClaim: {query}\nPassage:";
  const std::string out = rag::buildHydePromptFromTemplate(tmpl, "ALDH1 is prognostic.");

  require(out.find("ALDH1 is prognostic.") != std::string::npos, "the claim must be substituted in");
  require(out.find("{query}") == std::string::npos, "no placeholder may survive");
  require(out.find("scientific paper passage") != std::string::npos, "the genre instruction must survive");
}

// A template with no placeholder would send an identical prompt for every claim,
// so all eight draws would describe the same nonexistent paper.
void testHydeTemplateWithoutPlaceholderIsRejected() {
  bool threw = false;
  try {
    (void)rag::buildHydePromptFromTemplate("Write a passage.", "any claim");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "a template missing {query} must be rejected");
}

// ── MMR ──────────────────────────────────────────────────────────────────────

rag::RetrievedChunk mmrChunk(const int64_t chunk_id, const std::string& doc_id, const float score) {
  rag::RetrievedChunk chunk;
  chunk.chunk.chunk_id = chunk_id;
  chunk.chunk.doc_id = doc_id;
  chunk.chunk.text = doc_id + "#" + std::to_string(chunk_id);
  chunk.score = score;
  return chunk;
}

void testMmrFirstPickIsTheTopHit() {
  // Nothing is selected yet on the first pick, so the diversity term has no
  // meaning and MMR must fall back to pure relevance. A lambda low enough to
  // dominate any real penalty still cannot change the opening choice.
  const std::vector<float> query{1.0F, 0.0F};
  const std::vector<rag::RetrievedChunk> candidates{
      mmrChunk(0, "a", 0.9F), mmrChunk(1, "b", 0.4F)};
  const std::vector<std::vector<float>> embeddings{{1.0F, 0.0F}, {0.0F, 1.0F}};

  const auto selected = rag::selectByMmr(query, candidates, embeddings, 0.01F, 1);
  require(selected.size() == 1, "mmr must return top_k rows");
  require(selected[0].chunk.chunk_id == 0, "mmr first pick must be the top retrieval hit");
}

void testMmrPushesAsideANearDuplicate() {
  // Two chunks of the same abstract sit at ranks 1-2 and a different document
  // at rank 3. This is the SciFact case from §6.2: 54% of abstracts split into
  // several chunks, so plain top-3 can read one document twice.
  // Unit vectors at 20 deg / 25 deg / -30 deg from the query. doc2 is slightly
  // less relevant than doc1's second chunk (0.866 vs 0.906) but points away
  // from what is already selected (0.643 vs 0.996), which is exactly the trade
  // MMR is meant to make.
  const std::vector<float> query{1.0F, 0.0F};
  const std::vector<rag::RetrievedChunk> candidates{
      mmrChunk(0, "doc1", 0.93969F), mmrChunk(1, "doc1", 0.90631F), mmrChunk(2, "doc2", 0.86603F)};
  const std::vector<std::vector<float>> embeddings{
      {0.93969F, 0.34202F}, {0.90631F, 0.42262F}, {0.86603F, -0.50000F}};

  const auto selected = rag::selectByMmr(query, candidates, embeddings, 0.5F, 2);
  require(selected.size() == 2, "mmr must return top_k rows");
  require(selected[0].chunk.doc_id == "doc1", "mmr must keep the top hit");
  require(selected[1].chunk.doc_id == "doc2",
          "mmr must prefer a new document over a near-duplicate of the one already selected");
}

void testMmrLambdaOneReproducesRetrievalOrder() {
  // lambda = 1 zeroes the penalty term, so MMR degenerates to plain ranking.
  // This is the control that separates "the technique did nothing" from "the
  // technique is wired wrong".
  // Same pool as the near-duplicate test, where lambda 0.5 reorders it.
  const std::vector<float> query{1.0F, 0.0F};
  const std::vector<rag::RetrievedChunk> candidates{
      mmrChunk(0, "doc1", 0.93969F), mmrChunk(1, "doc1", 0.90631F), mmrChunk(2, "doc2", 0.86603F)};
  const std::vector<std::vector<float>> embeddings{
      {0.93969F, 0.34202F}, {0.90631F, 0.42262F}, {0.86603F, -0.50000F}};

  const auto selected = rag::selectByMmr(query, candidates, embeddings, 1.0F, 3);
  require(selected.size() == 3, "mmr must return every candidate when top_k covers the pool");
  require(selected[0].chunk.chunk_id == 0 && selected[1].chunk.chunk_id == 1 &&
              selected[2].chunk.chunk_id == 2,
          "lambda=1 must reproduce retrieval order");
}

void testMmrOrthogonalCandidatesAreANoOp() {
  // No candidate resembles another, so the penalty never bites and MMR returns
  // the retrieval order. classifyContextTransform must see that as a no-op —
  // averaging it in as an applied transform would report the baseline as the
  // technique (§4.2).
  // Candidates are mutually orthogonal but each still has its own relevance, so
  // the ordering is decided by real numbers rather than by a three-way tie.
  const std::vector<float> query{0.80178F, 0.53452F, 0.26726F};
  const std::vector<rag::RetrievedChunk> candidates{
      mmrChunk(0, "a", 0.80178F), mmrChunk(1, "b", 0.53452F), mmrChunk(2, "c", 0.26726F)};
  const std::vector<std::vector<float>> embeddings{
      {1.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F}, {0.0F, 0.0F, 1.0F}};

  const std::vector<rag::RetrievedChunk> retrieval_order_top_k(candidates.begin(), candidates.begin() + 2);
  const auto selected = rag::selectByMmr(query, candidates, embeddings, 0.5F, 2);
  require(rag::classifyContextTransform(false, retrieval_order_top_k, selected) ==
              rag::TechniqueEffect::NoOp,
          "mmr over orthogonal candidates must classify as noop");
}

void testMmrTopKBeyondPoolReturnsEveryCandidate() {
  const std::vector<float> query{1.0F, 0.0F};
  const std::vector<rag::RetrievedChunk> candidates{mmrChunk(0, "a", 0.9F), mmrChunk(1, "b", 0.4F)};
  const std::vector<std::vector<float>> embeddings{{1.0F, 0.0F}, {0.0F, 1.0F}};

  const auto selected = rag::selectByMmr(query, candidates, embeddings, 0.5F, 10);
  require(selected.size() == 2, "mmr must not invent rows beyond the candidate pool");
}

void testMmrRejectsMismatchedEmbeddingCount() {
  // A silent mismatch would score one candidate against another's vector and
  // still return a plausible selection, which no metric downstream could catch.
  const std::vector<float> query{1.0F, 0.0F};
  const std::vector<rag::RetrievedChunk> candidates{mmrChunk(0, "a", 0.9F), mmrChunk(1, "b", 0.4F)};
  const std::vector<std::vector<float>> embeddings{{1.0F, 0.0F}};

  bool threw = false;
  try {
    (void)rag::selectByMmr(query, candidates, embeddings, 0.5F, 2);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "mmr must reject a candidate/embedding count mismatch");
}

void testOracleNoisyParsesAndValidates() {
  require(rag::contextSourceFromString("oracle_noisy") == rag::ContextSource::OracleNoisy,
          "oracle_noisy must parse");
  require(rag::contextSourceToString(rag::ContextSource::OracleNoisy) == "oracle_noisy",
          "oracle_noisy must round-trip");

  const auto ok_path = writeTempJson(
      "oracle_noisy_ok.json",
      R"({"question": "q", "context_source": "oracle_noisy", "oracle_doc_ids": ["d1", "d2"]})");
  const rag::query::QueryRequest ok = rag::query::loadRequestFromJson(ok_path.string());
  rag::query::validateRequest(ok);
  require(ok.oracle_doc_ids.size() == 2 && ok.oracle_doc_ids[0] == "d1", "oracle_doc_ids must be read");

  // Missing ids would silently turn the ceiling into an ordinary run.
  const auto missing_path =
      writeTempJson("oracle_noisy_missing.json", R"({"question": "q", "context_source": "oracle_noisy"})");
  bool threw = false;
  try {
    rag::query::validateRequest(rag::query::loadRequestFromJson(missing_path.string()));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "oracle_noisy without oracle_doc_ids must be rejected");

  // And ids on a retrieved run mean the caller expected a ceiling they won't get.
  const auto stray_path =
      writeTempJson("oracle_noisy_stray.json", R"({"question": "q", "oracle_doc_ids": ["d1"]})");
  threw = false;
  try {
    rag::query::validateRequest(rag::query::loadRequestFromJson(stray_path.string()));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "oracle_doc_ids without oracle_noisy must be rejected");
}

void testGoldPositionSourcesParseAndValidate() {
  require(rag::contextSourceFromString("gold_first") == rag::ContextSource::GoldFirst, "gold_first must parse");
  require(rag::contextSourceFromString("gold_last") == rag::ContextSource::GoldLast, "gold_last must parse");
  require(rag::contextSourceToString(rag::ContextSource::GoldFirst) == "gold_first", "gold_first must round-trip");
  require(rag::contextSourceToString(rag::ContextSource::GoldLast) == "gold_last", "gold_last must round-trip");

  // Without the gold ids there is nothing to move and the run is an ordinary
  // retrieval wearing the experiment's label.
  const auto missing_path =
      writeTempJson("gold_first_missing.json", R"({"question": "q", "context_source": "gold_first"})");
  bool threw = false;
  try {
    rag::query::validateRequest(rag::query::loadRequestFromJson(missing_path.string()));
  } catch (const std::runtime_error&) {
    threw = true;
  }
  require(threw, "gold_first without oracle_doc_ids must be rejected");
}

void testGoldReorderMovesOnlyTheGoldBlock() {
  const auto chunk = [](const std::string& doc_id) {
    rag::RetrievedChunk c;
    c.chunk.doc_id = doc_id;
    c.chunk.text = doc_id;
    return c;
  };

  // One gold chunk in the middle.
  std::vector<rag::RetrievedChunk> contexts{chunk("a"), chunk("g"), chunk("b")};
  auto moved = rag::reorderGoldBlock(contexts, {"g"}, true);
  require(contexts[0].chunk.doc_id == "g" && contexts[1].chunk.doc_id == "a" && contexts[2].chunk.doc_id == "b",
          "gold_first must put gold first and keep the rest in order");
  require(moved.positions_before == std::vector<int>{2} && moved.positions_after == std::vector<int>{1},
          "gold_first must report slots 2 -> 1");

  contexts = {chunk("a"), chunk("g"), chunk("b")};
  moved = rag::reorderGoldBlock(contexts, {"g"}, false);
  require(contexts[0].chunk.doc_id == "a" && contexts[1].chunk.doc_id == "b" && contexts[2].chunk.doc_id == "g",
          "gold_last must put gold last and keep the rest in order");
  require(moved.positions_after == std::vector<int>{3}, "gold_last must report slot 3");

  // Two gold chunks move together and keep their own order.
  contexts = {chunk("g1"), chunk("a"), chunk("g2")};
  moved = rag::reorderGoldBlock(contexts, {"g2", "g1"}, false);
  require(contexts[0].chunk.doc_id == "a" && contexts[1].chunk.doc_id == "g1" && contexts[2].chunk.doc_id == "g2",
          "a gold block must move as one and keep its internal order");
  require(moved.positions_before == (std::vector<int>{1, 3}) && moved.positions_after == (std::vector<int>{2, 3}),
          "two-gold slots must be reported before and after");

  // No gold: nothing moves.
  contexts = {chunk("a"), chunk("b"), chunk("c")};
  moved = rag::reorderGoldBlock(contexts, {"g"}, true);
  require(contexts[0].chunk.doc_id == "a" && moved.positions_before.empty() && moved.positions_after.empty(),
          "without gold the order must not change");
}

void testLlmlingua2ModeParsesAndSkipsGenerator() {
  require(rag::advancedModeFromString("llmlingua2") == rag::AdvancedMode::Llmlingua2, "llmlingua2 parse failed");
  require(rag::advancedModeToString(rag::AdvancedMode::Llmlingua2) == "llmlingua2", "llmlingua2 string failed");
  // A separate encoder does the compression; a retrieval-only run must not load the GGUF.
  require(!rag::advancedModeUsesGenerator(rag::AdvancedMode::Llmlingua2), "llmlingua2 must not need the generator");
}

void testRerankerPassageFollowsBeir() {
  // BEIR builds (title + " " + text).strip() — a missing title must not leave a
  // leading space or a stray placeholder in what the cross-encoder reads.
  require(rag::rerankerPassage("Title", "body text") == "Title body text", "title is prefixed with one space");
  require(rag::rerankerPassage("", "body text") == "body text", "empty title leaves the chunk unchanged");
  require(rag::rerankerPassage("  ", " body ") == "body", "surrounding whitespace is stripped");
}

void testMmrModeParses() {
  require(rag::advancedModeFromString("mmr") == rag::AdvancedMode::Mmr, "mmr mode parse failed");
  require(rag::advancedModeToString(rag::AdvancedMode::Mmr) == "mmr", "mmr mode string failed");
}

void testHydeEmptyTemplateFallsBackToGeneric() {
  const std::string out = rag::buildHydePromptFromTemplate("", "some claim");
  require(out == rag::buildHydePrompt("some claim"), "an empty template uses the built-in prompt");
}

}  // namespace

int main() {
  testAdvancedModeParser();
  testRequestDefaultAdvancedMode();
  testRequestAdvancedMode();
  testRequestRejectsInvalidAdvancedMode();
  testQueryRewritePrompt();
  testQueryRewriteSanitizer();
  testQueryRewriteFallback();
  testHydePrompt();
  testHydeSanitizer();
  testHydeFallback();
  testRerankByLexicalOverlap();
  testRerankZeroTopK();
  testChunkerBuildsSentenceMetadata();
  testRepresentativeSentenceSelection();
  testSentenceWindowExpansion();
  testSentenceWindowSizeZero();
  testSentenceWindowLegacyFallback();
  testSentenceWindowCrossDocIsolation();
  testSentenceWindowDeduplicatesIdenticalWindows();
  testSentenceIndexRangeIsScopedToDocument();
  testBasicTokenizerHandlesUtf8();
  testBasicTokenizerPreservesCaseWhenNotLowercasing();
  testHydeSanitizerStripsMarkersAndMarkdown();
  testHydeSanitizerKeepsPlainProse();
  testHydeSanitizerFallsBackOnMarkerOnlyOutput();
  testEchoedRewriteIsNoOpNotSuccess();
  testChangedRewriteIsApplied();
  testFallbackOutranksNoOp();
  testWhitespaceOnlyDifferenceIsNoOp();
  testRerankKeepingRetrievalOrderIsNoOp();
  testContextTransformDetectsSizeChange();
  testCompressionEchoIsNoOp();
  testTechniqueEffectStrings();
  testContextSourceDefaultsToRetrieved();
  testClosedBookParses();
  testOracleAcceptsStringsAndObjects();
  testOracleWithoutContextsIsRejected();
  testOracleContextsWithoutOracleSourceIsRejected();
  testContextSourceStrings();
  testEmptyReasoningBlockIsRemoved();
  testReasoningMarkerNeverBecomesTheFirstLine();
  testFilledReasoningBlockIsRemoved();
  testUnclosedReasoningBlockLeavesNothing();
  testTextWithoutReasoningIsUntouched();
  testCompressionPromptCarriesTheExtractionContract();
  testCompressionPromptHoldsOneDocument();
  testCompressionKeepsDocumentIdentity();
  testCompressionNoOutputDropsTheDocument();
  testCompressionNoOutputIsCaseInsensitive();
  testCompressionEmptyOutputKeepsTheDocument();
  testHydeTemplateSubstitutesTheClaim();
  testHydeTemplateWithoutPlaceholderIsRejected();
  testHydeEmptyTemplateFallsBackToGeneric();
  testMmrFirstPickIsTheTopHit();
  testMmrPushesAsideANearDuplicate();
  testMmrLambdaOneReproducesRetrievalOrder();
  testMmrOrthogonalCandidatesAreANoOp();
  testMmrTopKBeyondPoolReturnsEveryCandidate();
  testMmrRejectsMismatchedEmbeddingCount();
  testMmrModeParses();
  testLlmlingua2ModeParsesAndSkipsGenerator();
  testOracleNoisyParsesAndValidates();
  testGoldPositionSourcesParseAndValidate();
  testGoldReorderMovesOnlyTheGoldBlock();
  testRerankerPassageFollowsBeir();
  return 0;
}
