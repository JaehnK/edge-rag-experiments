#include <cassert>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "advanced_mode.hpp"
#include "query_request_io.hpp"
#include "sentence_window.hpp"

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

std::vector<rag::Chunk> sampleChunks() {
  return {
      rag::Chunk{0, 0, "doc-1", "chunk zero"},
      rag::Chunk{1, 1, "doc-1", "chunk one"},
      rag::Chunk{2, 2, "doc-1", "chunk two"},
      rag::Chunk{3, 0, "doc-2", "other doc"},
  };
}

void testSentenceWindowExpansion() {
  const std::vector<rag::Chunk> chunks = sampleChunks();
  rag::RetrievedChunk hit;
  hit.chunk = chunks[1];
  hit.score = 0.9F;

  const std::vector<rag::RetrievedChunk> expanded = rag::expandSentenceWindow({hit}, chunks, 1);
  require(expanded.size() == 1, "sentence window must preserve hit count");
  require(expanded.front().chunk.doc_id == "doc-1", "sentence window must preserve hit doc_id");
  require(expanded.front().chunk.text == "chunk zero\n\nchunk one\n\nchunk two", "sentence window text mismatch");
}

void testSentenceWindowLegacyFallback() {
  rag::RetrievedChunk hit;
  hit.chunk.chunk_id = 9;
  hit.chunk.doc_chunk_index = -1;
  hit.chunk.doc_id = "legacy-doc";
  hit.chunk.text = "legacy text";

  const std::vector<rag::RetrievedChunk> expanded = rag::expandSentenceWindow({hit}, sampleChunks(), 1);
  require(expanded.size() == 1, "legacy fallback must preserve hit count");
  require(expanded.front().chunk.text == "legacy text", "legacy fallback must preserve text");
}

}  // namespace

int main() {
  testAdvancedModeParser();
  testRequestDefaultAdvancedMode();
  testRequestAdvancedMode();
  testRequestRejectsInvalidAdvancedMode();
  testSentenceWindowExpansion();
  testSentenceWindowLegacyFallback();
  return 0;
}
