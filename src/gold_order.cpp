#include "gold_order.hpp"

#include <algorithm>

namespace rag {

namespace {

std::vector<int> goldSlots(const std::vector<RetrievedChunk>& contexts,
                           const std::vector<std::string>& gold_doc_ids) {
  std::vector<int> slots;
  for (size_t i = 0; i < contexts.size(); ++i) {
    if (std::find(gold_doc_ids.begin(), gold_doc_ids.end(), contexts[i].chunk.doc_id) != gold_doc_ids.end()) {
      slots.push_back(static_cast<int>(i) + 1);
    }
  }
  return slots;
}

}  // namespace

GoldReorderResult reorderGoldBlock(std::vector<RetrievedChunk>& contexts,
                                   const std::vector<std::string>& gold_doc_ids,
                                   const bool gold_first) {
  GoldReorderResult result;
  result.positions_before = goldSlots(contexts, gold_doc_ids);
  const auto is_gold = [&](const RetrievedChunk& c) {
    return std::find(gold_doc_ids.begin(), gold_doc_ids.end(), c.chunk.doc_id) != gold_doc_ids.end();
  };
  if (gold_first) {
    std::stable_partition(contexts.begin(), contexts.end(), is_gold);
  } else {
    std::stable_partition(contexts.begin(), contexts.end(), [&](const RetrievedChunk& c) { return !is_gold(c); });
  }
  result.positions_after = goldSlots(contexts, gold_doc_ids);
  return result;
}

}  // namespace rag
