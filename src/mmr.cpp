#include "mmr.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace rag {

namespace {

float innerProduct(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    throw std::runtime_error("MMR: embedding dimension mismatch.");
  }
  float sum = 0.0F;
  for (size_t i = 0; i < a.size(); ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

}  // namespace

std::vector<RetrievedChunk> selectByMmr(const std::vector<float>& query_embedding,
                                        const std::vector<RetrievedChunk>& candidates,
                                        const std::vector<std::vector<float>>& candidate_embeddings,
                                        const float lambda,
                                        const int top_k) {
  if (candidates.size() != candidate_embeddings.size()) {
    throw std::runtime_error("MMR: candidate and embedding counts differ.");
  }
  if (top_k <= 0 || candidates.empty() || query_embedding.empty()) {
    return {};
  }

  const size_t wanted = std::min(static_cast<size_t>(top_k), candidates.size());

  // Relevance to the query. The retrieval score already holds this for plain
  // dense search, but HyDE searches with a mean vector and contexts can arrive
  // pre-sorted, so recompute against the vector actually used for the search.
  std::vector<float> relevance(candidates.size());
  for (size_t i = 0; i < candidates.size(); ++i) {
    relevance[i] = innerProduct(query_embedding, candidate_embeddings[i]);
  }

  // Running max similarity of each unselected candidate to the selected set.
  // Updated once per pick, which keeps the loop at O(wanted * candidates)
  // instead of rescanning the whole selection every time.
  std::vector<float> max_sim_to_selected(candidates.size(), -std::numeric_limits<float>::infinity());
  std::vector<bool> taken(candidates.size(), false);

  std::vector<RetrievedChunk> selected;
  selected.reserve(wanted);

  for (size_t picked = 0; picked < wanted; ++picked) {
    size_t best = candidates.size();
    float best_score = -std::numeric_limits<float>::infinity();

    for (size_t i = 0; i < candidates.size(); ++i) {
      if (taken[i]) {
        continue;
      }
      // Nothing selected yet: the penalty term is undefined, so the first pick
      // is pure relevance — the top retrieval hit.
      const float score = picked == 0
                              ? relevance[i]
                              : lambda * relevance[i] - (1.0F - lambda) * max_sim_to_selected[i];
      // Ties go to the earlier candidate, i.e. the better retrieval rank, so a
      // pool of equally-scored passages degrades to plain retrieval order
      // rather than to whatever the scan happened to reach last.
      if (score > best_score) {
        best_score = score;
        best = i;
      }
    }

    if (best == candidates.size()) {
      break;
    }

    taken[best] = true;
    selected.push_back(candidates[best]);

    for (size_t i = 0; i < candidates.size(); ++i) {
      if (taken[i]) {
        continue;
      }
      max_sim_to_selected[i] =
          std::max(max_sim_to_selected[i], innerProduct(candidate_embeddings[best], candidate_embeddings[i]));
    }
  }

  return selected;
}

}  // namespace rag
