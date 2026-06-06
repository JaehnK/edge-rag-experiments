#pragma once

#include <vector>

#include "types.hpp"

namespace rag {

std::vector<RetrievedChunk> expandSentenceWindow(const std::vector<RetrievedChunk>& contexts,
                                                 const std::vector<Chunk>& chunks,
                                                 int window_size);

}  // namespace rag
