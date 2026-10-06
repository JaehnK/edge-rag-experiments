cmake_minimum_required(VERSION 3.20)
if(POLICY CMP0144)
  cmake_policy(SET CMP0144 NEW)
endif()
project(rag_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ONNX Runtime ships one archive per architecture and each unpacks to its own
# directory name. Hard-coding x64 meant every Raspberry Pi build had to pass
# -DONNXRUNTIME_ROOT by hand, and forgetting it produced a "not found" error
# that read as a missing dependency rather than a wrong path.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  set(ONNXRUNTIME_ARCH "aarch64")
else()
  set(ONNXRUNTIME_ARCH "x64")
endif()
set(ONNXRUNTIME_ROOT_DEFAULT
    "${CMAKE_SOURCE_DIR}/third_party/onnxruntime-linux-${ONNXRUNTIME_ARCH}-1.24.3")
set(ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT_DEFAULT}" CACHE PATH "Path to ONNX Runtime prefix")
if(DEFINED ENV{ONNXRUNTIME_ROOT} AND NOT "$ENV{ONNXRUNTIME_ROOT}" STREQUAL "")
  set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "Path to ONNX Runtime prefix" FORCE)
endif()

set(LLAMA_CPP_ROOT_DEFAULT "${CMAKE_SOURCE_DIR}/third_party/llama.cpp")
set(LLAMA_CPP_ROOT "${LLAMA_CPP_ROOT_DEFAULT}" CACHE PATH "Path to llama.cpp root")
if(DEFINED ENV{LLAMA_CPP_ROOT} AND NOT "$ENV{LLAMA_CPP_ROOT}" STREQUAL "")
  set(LLAMA_CPP_ROOT "$ENV{LLAMA_CPP_ROOT}" CACHE PATH "Path to llama.cpp root" FORCE)
endif()

set(FAISS_ROOT "" CACHE PATH "Optional FAISS install prefix")
if(DEFINED ENV{FAISS_ROOT} AND NOT "$ENV{FAISS_ROOT}" STREQUAL "")
  set(FAISS_ROOT "$ENV{FAISS_ROOT}" CACHE PATH "Optional FAISS install prefix" FORCE)
endif()
if(FAISS_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH
    "${FAISS_ROOT}"
    "${FAISS_ROOT}/lib/cmake/faiss"
    "${FAISS_ROOT}/share/faiss")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${ONNXRUNTIME_ROOT}")

set(SENTENCEPIECE_ROOT_DEFAULT "${CMAKE_SOURCE_DIR}/third_party/sentencepiece-install")
set(SENTENCEPIECE_ROOT "${SENTENCEPIECE_ROOT_DEFAULT}" CACHE PATH "Optional SentencePiece install prefix")
if(DEFINED ENV{SENTENCEPIECE_ROOT} AND NOT "$ENV{SENTENCEPIECE_ROOT}" STREQUAL "")
  set(SENTENCEPIECE_ROOT "$ENV{SENTENCEPIECE_ROOT}" CACHE PATH "Optional SentencePiece install prefix" FORCE)
endif()

find_package(OpenMP REQUIRED)
find_package(faiss CONFIG REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(onnxruntime CONFIG REQUIRED
  HINTS "${ONNXRUNTIME_ROOT}")

find_path(SENTENCEPIECE_INCLUDE_DIR
  NAMES sentencepiece_processor.h
  PATHS "${SENTENCEPIECE_ROOT}/include")
find_library(SENTENCEPIECE_LIBRARY
  NAMES sentencepiece
  PATHS "${SENTENCEPIECE_ROOT}/lib" "${SENTENCEPIECE_ROOT}/lib64")

if(SENTENCEPIECE_INCLUDE_DIR AND SENTENCEPIECE_LIBRARY)
  set(RAG_HAS_SENTENCEPIECE 1)
else()
  set(RAG_HAS_SENTENCEPIECE 0)
endif()

if(TARGET yaml-cpp::yaml-cpp)
  set(YAMLCPP_TARGET yaml-cpp::yaml-cpp)
else()
  set(YAMLCPP_TARGET yaml-cpp)
endif()

find_library(LLAMA_LIBRARY
  NAMES llama
  PATHS
    "${LLAMA_CPP_ROOT}/build/bin"
    "${LLAMA_CPP_ROOT}/build/src"
    "${LLAMA_CPP_ROOT}/build"
  NO_DEFAULT_PATH
  REQUIRED)

set(RAG_CORE_SOURCES
  src/advanced_mode.cpp
  src/technique_effect.cpp
  src/context_source.cpp
  src/gold_order.cpp
  src/reranker_input.cpp
  src/reasoning_output.cpp
  src/advanced_query_transformer.cpp
  src/hyde_transformer.cpp
  src/contextual_compressor.cpp
  src/config.cpp
  src/document_loader.cpp
  src/text_chunker.cpp
  src/bert_basic_tokenizer.cpp
  src/embedding_model.cpp
  src/faiss_index.cpp
  src/retriever.cpp
  src/mmr.cpp
  src/bge_reranker.cpp
  src/tiktoken_counter.cpp
  src/llmlingua2_compressor.cpp
  src/reranker.cpp
  src/sentence_window.cpp
  src/prompt_builder.cpp
  src/generator.cpp
  src/rag_pipeline.cpp
  src/query_request_io.cpp
  src/query_response_json.cpp
  src/beir_export.cpp)

add_library(rag_core ${RAG_CORE_SOURCES})

target_include_directories(rag_core
  PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${ONNXRUNTIME_ROOT}/include"
    "${LLAMA_CPP_ROOT}/include"
    "${LLAMA_CPP_ROOT}/ggml/include"
    "${LLAMA_CPP_ROOT}/vendor")

if(RAG_HAS_SENTENCEPIECE)
  target_include_directories(rag_core PUBLIC "${SENTENCEPIECE_INCLUDE_DIR}")
endif()

target_compile_definitions(rag_core PUBLIC RAG_HAS_SENTENCEPIECE=${RAG_HAS_SENTENCEPIECE})

target_compile_options(rag_core PRIVATE -Wall -Wextra -Wpedantic)

target_link_libraries(rag_core
  PUBLIC
    onnxruntime::onnxruntime
    faiss
    OpenMP::OpenMP_CXX
    ${YAMLCPP_TARGET}
    ${LLAMA_LIBRARY})

if(RAG_HAS_SENTENCEPIECE)
  target_link_libraries(rag_core PUBLIC "${SENTENCEPIECE_LIBRARY}")
endif()

set(RAG_LOCAL_RPATH
  "${LLAMA_CPP_ROOT}/build/bin;${LLAMA_CPP_ROOT}/build/src;${ONNXRUNTIME_ROOT}/lib;${ONNXRUNTIME_ROOT}/lib64")

add_executable(rag_ingest apps/ingest_main.cpp)
target_link_libraries(rag_ingest PRIVATE rag_core)
set_target_properties(rag_ingest PROPERTIES BUILD_RPATH "${RAG_LOCAL_RPATH}")

add_executable(rag_query apps/query_main.cpp)
target_link_libraries(rag_query PRIVATE rag_core)
set_target_properties(rag_query PROPERTIES BUILD_RPATH "${RAG_LOCAL_RPATH}")

# LLMLingua-2 포트를 공식 패키지 출력과 대조하는 도구 (scripts/llmlingua2_reference.py).
add_executable(rag_llmlingua2_check apps/llmlingua2_check_main.cpp)
target_link_libraries(rag_llmlingua2_check PRIVATE rag_core)
set_target_properties(rag_llmlingua2_check PROPERTIES BUILD_RPATH "${RAG_LOCAL_RPATH}")

option(BUILD_RAG_HTTP_SERVER "Build rag_http_server" OFF)

if(BUILD_RAG_HTTP_SERVER)
  add_executable(rag_http_server server/src/http_server_main.cpp)
  target_include_directories(rag_http_server PRIVATE
    "${CMAKE_SOURCE_DIR}/server/include"
    "${CMAKE_SOURCE_DIR}/server/third_party/cpp-httplib"
    "${LLAMA_CPP_ROOT}/vendor")
  set_target_properties(rag_http_server PROPERTIES BUILD_RPATH "${RAG_LOCAL_RPATH}")
endif()

option(BUILD_RAG_TESTS "Build RAG test executables" OFF)

if(BUILD_RAG_TESTS)
  enable_testing()

  add_executable(rag_contract_tests
    tests/advanced_contract_test.cpp
    src/advanced_mode.cpp
    src/technique_effect.cpp
  src/context_source.cpp
  src/gold_order.cpp
  src/reranker_input.cpp
  src/reasoning_output.cpp
    src/advanced_query_transformer.cpp
    src/hyde_transformer.cpp
    src/contextual_compressor.cpp
    src/sentence_window.cpp
    src/text_chunker.cpp
    src/bert_basic_tokenizer.cpp
    src/query_request_io.cpp
    src/reranker.cpp
    src/mmr.cpp)
  target_include_directories(rag_contract_tests PRIVATE
    "${CMAKE_SOURCE_DIR}/include"
    "${LLAMA_CPP_ROOT}/vendor")
  target_compile_options(rag_contract_tests PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME rag_contract_tests COMMAND rag_contract_tests)
endif()
