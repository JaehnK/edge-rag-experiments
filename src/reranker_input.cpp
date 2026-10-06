#include "reranker_input.hpp"

#include <cctype>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace rag {

std::string rerankerPassage(const std::string& title, const std::string& text) {
  const std::string joined = title + " " + text;
  size_t begin = 0;
  size_t end = joined.size();
  while (begin < end && std::isspace(static_cast<unsigned char>(joined[begin])) != 0) {
    ++begin;
  }
  while (end > begin && std::isspace(static_cast<unsigned char>(joined[end - 1])) != 0) {
    --end;
  }
  return joined.substr(begin, end - begin);
}

std::unordered_map<std::string, std::string> loadCorpusTitles(const std::string& data_dir) {
  const std::filesystem::path path = std::filesystem::path(data_dir) / "corpus.jsonl";
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("reranker.include_title needs " + path.string() + " (BEIR corpus with titles).");
  }
  std::unordered_map<std::string, std::string> titles;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    const auto j = nlohmann::json::parse(line, nullptr, false);
    if (j.is_discarded() || !j.contains("_id")) {
      continue;
    }
    const std::string id = j["_id"].is_string() ? j["_id"].get<std::string>() : j["_id"].dump();
    titles[id] = (j.contains("title") && j["title"].is_string()) ? j["title"].get<std::string>() : std::string();
  }
  return titles;
}

}  // namespace rag
