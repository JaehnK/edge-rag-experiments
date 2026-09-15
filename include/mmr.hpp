#pragma once

#include <vector>

#include "types.hpp"

namespace rag {

// Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998).
//
// Picks top_k passages from a wider candidate pool one at a time, each time
// taking the candidate that maximises
//
//     lambda * sim(query, candidate)
//         - (1 - lambda) * max sim(candidate, already selected)
//
// The first pick has nothing selected yet, so it is always the top retrieval
// hit; from the second on, a candidate that closely resembles what is already
// in the context gets penalised. Passing lambda = 1 reproduces plain retrieval
// order.
//
// `candidate_embeddings` must be parallel to `candidates`. Similarity is the
// inner product, which equals cosine here because EmbeddingModel L2-normalises
// every vector before it reaches the index.
std::vector<RetrievedChunk> selectByMmr(const std::vector<float>& query_embedding,
                                        const std::vector<RetrievedChunk>& candidates,
                                        const std::vector<std::vector<float>>& candidate_embeddings,
                                        float lambda,
                                        int top_k);

}  // namespace rag
