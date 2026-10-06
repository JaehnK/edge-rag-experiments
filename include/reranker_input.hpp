#pragma once

#include <string>
#include <unordered_map>

namespace rag {

// The passage a cross-encoder scores for one chunk. With a title this is the
// BEIR reranking input, (title + " " + text) with surrounding whitespace
// stripped; with an empty title it is the chunk text unchanged.
//
// Our chunk store keeps only body text. Scoring bare chunks cost bge-reranker-base
// most of its gain on SciFact (nDCG@10 0.665 bare vs 0.709 with titles, public
// 0.723 — reranker_sanity_results.md), so the reranker input is rebuilt here
// rather than changing the index.
std::string rerankerPassage(const std::string& title, const std::string& text);

// doc_id -> title from <data_dir>/corpus.jsonl (BEIR format). Only an explicit
// string "title" counts; a missing title stays empty instead of falling back to
// the file name the way DocumentLoader does for display.
std::unordered_map<std::string, std::string> loadCorpusTitles(const std::string& data_dir);

}  // namespace rag
