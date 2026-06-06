#include "sentence_window.hpp"

#include <algorithm>
#include <sstream>
#include <utility>
#include <vector>

namespace rag {

namespace {

std::string joinWindowText(std::vector<const Chunk*> window_chunks) {
  std::sort(window_chunks.begin(), window_chunks.end(), [](const Chunk* a, const Chunk* b) {
    if (a->doc_chunk_index != b->doc_chunk_index) {
      return a->doc_chunk_index < b->doc_chunk_index;
    }
    return a->chunk_id < b->chunk_id;
  });

  std::ostringstream oss;
  for (size_t i = 0; i < window_chunks.size(); ++i) {
    if (i > 0) {
      oss << "\n\n";
    }
    oss << window_chunks[i]->text;
  }
  return oss.str();
}

}  // namespace

std::vector<RetrievedChunk> expandSentenceWindow(const std::vector<RetrievedChunk>& contexts,
                                                 const std::vector<Chunk>& chunks,
                                                 const int window_size) {
  const int safe_window_size = std::max(0, window_size);
  std::vector<RetrievedChunk> expanded;
  expanded.reserve(contexts.size());

  for (const auto& context : contexts) {
    if (context.chunk.doc_chunk_index < 0) {
      expanded.push_back(context);
      continue;
    }

    std::vector<const Chunk*> window_chunks;
    const int begin = context.chunk.doc_chunk_index - safe_window_size;
    const int end = context.chunk.doc_chunk_index + safe_window_size;
    for (const auto& candidate : chunks) {
      if (candidate.doc_id != context.chunk.doc_id || candidate.doc_chunk_index < begin ||
          candidate.doc_chunk_index > end) {
        continue;
      }
      window_chunks.push_back(&candidate);
    }

    if (window_chunks.empty()) {
      expanded.push_back(context);
      continue;
    }

    RetrievedChunk out = context;
    out.chunk.text = joinWindowText(std::move(window_chunks));
    expanded.push_back(std::move(out));
  }

  return expanded;
}

}  // namespace rag
