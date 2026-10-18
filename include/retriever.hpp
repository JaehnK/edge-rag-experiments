#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "embedding_model.hpp"
#include "faiss_index.hpp"
#include "types.hpp"

namespace rag {

class Retriever {
 public:
  Retriever(const EmbeddingModel& embedding_model, FaissIndex index, std::vector<Chunk> chunks);

  std::vector<RetrievedChunk> retrieve(const std::string& query, int top_k) const;

  // HyDE searches with the mean of the query embedding and its hypothetical
  // documents' embeddings, so it needs to hand in a vector rather than text.
  std::vector<RetrievedChunk> retrieveByVector(const std::vector<float>& embedding, int top_k) const;

  // Exposed so callers can build that mean. embedQuery() returns the same
  // vector retrieve() computes for the same query; embed() is for passages
  // (HyDE drafts) and skips the embedder's query instruction.
  std::vector<float> embed(const std::string& text) const;
  std::vector<float> embedQuery(const std::string& query) const;

  // The indexed embedding of one chunk, read back from FAISS rather than
  // recomputed. MMR scores candidates against each other, and re-embedding
  // fetch_k passages per query would repeat work the index already holds —
  // on the Pi that is fetch_k extra ONNX passes for nothing.
  std::vector<float> chunkEmbedding(int64_t chunk_id) const;

  // The chunk of `doc_id` most similar to `embedding`, scored with the stored
  // vectors, or nullopt if the document is not in the chunk store. Used to
  // insert gold into a retrieved context set (ContextSource::OracleNoisy)
  // without re-embedding anything.
  std::optional<RetrievedChunk> bestChunkForDoc(const std::string& doc_id,
                                                const std::vector<float>& embedding) const;

 private:
  const EmbeddingModel* embedding_model_;
  FaissIndex index_;
  std::vector<Chunk> chunks_;
  // doc_id -> positions in chunks_ (== FAISS ids). Built once at construction.
  std::unordered_map<std::string, std::vector<int64_t>> chunks_by_doc_;
};

}  // namespace rag
