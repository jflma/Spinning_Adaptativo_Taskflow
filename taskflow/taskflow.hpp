#pragma once

// Versión de la librería
#define TF_VERSION "3.0.0"
#define TF_MAJOR_VERSION 3
#define TF_MINOR_VERSION 0
#define TF_PATCH_VERSION 0

#include <algorithm>
// Core components
#include "core/declarations.hpp"
#include "core/task.hpp"
#include "core/graph.hpp"
#include "core/taskflow.hpp"
#include "core/executor.hpp"

// CUDA support (conditional compilation)
#ifdef TF_ENABLE_CUDA
  #include "cuda/cuda_graph.hpp"
  #include "cuda/cuda_stream.hpp"
  #include "cuda/cudaflow.hpp"
#endif

namespace tf {
  // Versión como string
  inline const char* version() {
    return TF_VERSION;
  }
}