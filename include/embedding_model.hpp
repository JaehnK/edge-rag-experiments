#pragma once

#include <memory>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace rag {

class BertWordPieceTokenizer;

// Only applies when the ONNX graph returns token states (rank 3). A graph that
// already returns a pooled `sentence_embedding` is used as is.
enum class EmbeddingPooling { Mean, Cls };

EmbeddingPooling parseEmbeddingPooling(const std::string& value);

class EmbeddingModel {
 public:
  EmbeddingModel(const std::string& onnx_model_path,
                 const std::string& tokenizer_json_path,
                 size_t max_length = 256,
                 int n_threads = 1,
                 EmbeddingPooling pooling = EmbeddingPooling::Mean,
                 std::string query_prefix = "");
  ~EmbeddingModel();

  // Passages (chunks, HyDE drafts) go through embed(); search queries through
  // embedQuery(), which adds the model's query instruction if it has one.
  std::vector<float> embed(const std::string& text) const;
  std::vector<float> embedQuery(const std::string& query) const;
  std::vector<std::vector<float>> embedBatch(const std::vector<std::string>& texts) const;

  int dimension() const;

 private:
  std::unique_ptr<BertWordPieceTokenizer> tokenizer_;
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_;

  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::string sentence_output_name_;
  EmbeddingPooling pooling_;
  std::string query_prefix_;

  mutable int embedding_dim_;
};

}  // namespace rag
