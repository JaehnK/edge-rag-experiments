#pragma once

#include <string>
#include <vector>

#include "types.hpp"

namespace rag {

// Moves every context chunk that comes from a gold document to the front
// (gold_first = true) or to the back (gold_first = false) as one block. The
// relative order inside the gold block and inside the rest is kept, so the only
// thing that changes between the two arrangements is where gold sits.
//
// This is the gold-position experiment (experiment_design.md B1): same three
// chunks, different order. Returns the 1-based slots gold occupied before and
// after the move.
struct GoldReorderResult {
  std::vector<int> positions_before;
  std::vector<int> positions_after;
};

GoldReorderResult reorderGoldBlock(std::vector<RetrievedChunk>& contexts,
                                   const std::vector<std::string>& gold_doc_ids,
                                   bool gold_first);

}  // namespace rag
