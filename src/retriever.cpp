#include "retriever.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rag {

Retriever::Retriever(const EmbeddingModel& embedding_model, FaissIndex index, std::vector<Chunk> chunks)
    : embedding_model_(&embedding_model), index_(std::move(index)), chunks_(std::move(chunks)) {}

std::vector<RetrievedChunk> Retriever::retrieve(const std::string& query, const int top_k) const {
  if (!embedding_model_) {
    throw std::runtime_error("Retriever has no embedding model.");
  }
  if (top_k <= 0) {
    return {};
  }

  return retrieveByVector(embedding_model_->embed(query), top_k);
}

std::vector<float> Retriever::embed(const std::string& text) const {
  if (!embedding_model_) {
    throw std::runtime_error("Retriever has no embedding model.");
  }
  return embedding_model_->embed(text);
}

std::vector<float> Retriever::chunkEmbedding(const int64_t chunk_id) const {
  if (chunk_id < 0 || chunk_id >= static_cast<int64_t>(chunks_.size())) {
    throw std::runtime_error("chunkEmbedding: chunk_id out of range.");
  }
  // ingest embeds chunks in order and adds them to FAISS in that same order, so
  // a chunk's position in chunks_ is its FAISS id. Assert it rather than trust
  // it — if the two ever drift, MMR would silently score the wrong passages
  // against each other and still return a plausible-looking selection.
  if (chunks_[static_cast<size_t>(chunk_id)].chunk_id != chunk_id) {
    throw std::runtime_error("chunkEmbedding: chunk store order does not match FAISS ids.");
  }
  return index_.reconstruct(chunk_id);
}

std::vector<RetrievedChunk> Retriever::retrieveByVector(const std::vector<float>& embedding,
                                                        const int top_k) const {
  if (top_k <= 0 || embedding.empty()) {
    return {};
  }

  const auto hits = index_.search(embedding, top_k);

  std::vector<RetrievedChunk> out;
  out.reserve(hits.size());

  for (const auto& [idx, score] : hits) {
    if (idx < 0 || idx >= static_cast<int64_t>(chunks_.size())) {
      continue;
    }
    RetrievedChunk rc;
    rc.chunk = chunks_[static_cast<size_t>(idx)];
    rc.score = score;
    out.push_back(std::move(rc));
  }

  std::sort(out.begin(), out.end(), [](const RetrievedChunk& a, const RetrievedChunk& b) {
    return a.score > b.score;
  });

  return out;
}

}  // namespace rag
