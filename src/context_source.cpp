#include "context_source.hpp"

#include <stdexcept>

namespace rag {

ContextSource contextSourceFromString(const std::string& value) {
  if (value.empty() || value == "retrieved") {
    return ContextSource::Retrieved;
  }
  if (value == "closed_book") {
    return ContextSource::ClosedBook;
  }
  if (value == "oracle") {
    return ContextSource::Oracle;
  }
  if (value == "oracle_noisy") {
    return ContextSource::OracleNoisy;
  }
  if (value == "gold_first") {
    return ContextSource::GoldFirst;
  }
  if (value == "gold_last") {
    return ContextSource::GoldLast;
  }

  throw std::runtime_error("Unsupported context source: " + value);
}

std::string contextSourceToString(const ContextSource source) {
  switch (source) {
    case ContextSource::Retrieved:
      return "retrieved";
    case ContextSource::ClosedBook:
      return "closed_book";
    case ContextSource::Oracle:
      return "oracle";
    case ContextSource::OracleNoisy:
      return "oracle_noisy";
    case ContextSource::GoldFirst:
      return "gold_first";
    case ContextSource::GoldLast:
      return "gold_last";
  }

  throw std::runtime_error("Unknown context source enum value.");
}

bool usesGoldDocIds(const ContextSource source) {
  return source == ContextSource::OracleNoisy || isGoldReorder(source);
}

bool isGoldReorder(const ContextSource source) {
  return source == ContextSource::GoldFirst || source == ContextSource::GoldLast;
}

}  // namespace rag
