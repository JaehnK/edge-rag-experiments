// LLMLingua-2 C++ 포트를 공식 패키지 출력과 대조하는 도구.
//
//   rag_llmlingua2_check MODEL_DIR IN.jsonl OUT.jsonl
//
// IN 의 각 행 {"id", "text"} 를 압축해 {"id", "compressed", "words_in", "words_kept"} 로
// 쓴다. 기준 출력은 scripts/llmlingua2_reference.py 가 만든다.
#include <fstream>
#include <iostream>
#include <string>

#include <nlohmann/json.hpp>

#include "llmlingua2_compressor.hpp"

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: rag_llmlingua2_check MODEL_DIR IN.jsonl OUT.jsonl\n";
    return 2;
  }
  const std::string dir = argv[1];
  rag::Llmlingua2Config cfg;
  cfg.model_path = dir + "/model.onnx";
  cfg.tokenizer_json_path = dir + "/tokenizer.json";
  cfg.tiktoken_path = dir + "/cl100k_base.tiktoken";
  cfg.n_threads = 4;
  const rag::Llmlingua2Compressor compressor(cfg);
  std::ifstream in(argv[2]);
  std::ofstream out(argv[3]);
  std::string line;
  while (std::getline(in, line)) {
    const auto row = nlohmann::json::parse(line);
    const auto r = compressor.compress(row.at("text").get<std::string>());
    out << nlohmann::json{{"id", row.at("id")}, {"compressed", r.text}, {"words_in", r.words_in},
                          {"words_kept", r.words_kept}}
               .dump()
        << '\n';
  }
  return 0;
}
