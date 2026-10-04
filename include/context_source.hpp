#pragma once

#include <string>
#include <vector>

namespace rag {

// Where the generator's context comes from. The advanced modes all try to
// improve that context, so their effect can only be read against the range the
// context can move in: `ClosedBook` is the floor, `Oracle` the ceiling, and
// `Retrieved` the system as built. A delta between two retrieved runs means
// nothing without knowing that range — if closed-book already scores what
// retrieved scores, no technique can help, and if retrieved already scores what
// oracle scores, there is nothing left to improve.
enum class ContextSource {
  Retrieved,   // live retrieval — the normal pipeline
  ClosedBook,  // no context at all
  Oracle,      // gold context supplied by the caller, retrieval skipped
  // Live retrieval, then the gold document is inserted if it is missing from
  // the top_k. It shows that better retrieval reaches the answer without any
  // technique — the positive control. It is not a ceiling: it leaves rows that
  // already held gold untouched, and techniques can still change those by
  // reordering (2026-09-27, research_proposal §4.2). Oracle stays the gate's
  // "does the model read evidence at all" check.
  OracleNoisy,
  // Live retrieval, then the chunks from gold documents are moved as a block to
  // the front (GoldFirst) or the back (GoldLast) of the top_k. Same chunks,
  // different order: the gold-position experiment (experiment_design.md B1).
  GoldFirst,
  GoldLast,
};

// Sources that take the gold document ids (qrels) with the request.
bool usesGoldDocIds(ContextSource source);
// GoldFirst / GoldLast.
bool isGoldReorder(ContextSource source);

ContextSource contextSourceFromString(const std::string& value);
std::string contextSourceToString(ContextSource source);

// Gold passage supplied with an Oracle request. `doc_id` is optional and only
// carries provenance so retrieval metrics stay computable — an oracle run
// should score perfect recall, which is a useful check that the path really
// delivered gold rather than silently falling back to retrieval.
struct OracleContext {
  std::string doc_id;
  std::string text;
};

}  // namespace rag
