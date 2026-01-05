#pragma once

#ifdef TF_ENABLE_CUDA

#include "cuda_graph.hpp"
#include "cuda_stream.hpp"
#include <cuda_runtime.h>

namespace tf {

/**
 * @class cudaFlow
 * @brief API de alto nivel para crear grafos CUDA (Sección 4.5 del paper)
 */
class cudaFlow {
public:
  cudaFlow() = default;
  explicit cudaFlow(int device_id) : _device_id(device_id) {
    int old_device;
    cudaGetDevice(&old_device);
    if (_device_id != old_device) {
      cudaSetDevice(_device_id);
    }
  }
  
  ~cudaFlow() = default;
  
  template <typename T>
  cudaTask copy(T* dst, const T* src, size_t count) {
    return _graph.copy(dst, src, count);
  }
  
  template <typename F, typename... Args>
  cudaTask kernel(dim3 grid, dim3 block, size_t shm, F func, Args&&... args) {
    return _graph.kernel(grid, block, shm, func, std::forward<Args>(args)...);
  }
  
  cudaTask memset(void* ptr, int value, size_t count) {
    return _graph.memset(ptr, value, count);
  }
  
  void execute() {
    cudaGraphExec exec(_graph);
    cudaStream stream;
    stream.run(exec).synchronize();
  }
  
  cudaGraph& graph() { return _graph; }
  const cudaGraph& graph() const { return _graph; }

private:
  cudaGraph _graph;
  int _device_id{0};
};

/**
 * @class cudaFlowCapturer
 * @brief API para capturar operaciones CUDA implícitamente (Sección 5.1.2)
 */
class cudaFlowCapturer {
public:
  cudaFlowCapturer() = default;
  explicit cudaFlowCapturer(int device_id) : _device_id(device_id) {
    int old_device;
    cudaGetDevice(&old_device);
    if (_device_id != old_device) {
      cudaSetDevice(_device_id);
    }
  }
  
  ~cudaFlowCapturer() = default;
  
  // Placeholder methods - in full implementation these would use stream capture
  template <typename T>
  cudaTask copy(T* dst, const T* src, size_t count) {
    return _graph.copy(dst, src, count);
  }
  
  template <typename F, typename... Args>
  cudaTask kernel(dim3 grid, dim3 block, size_t shm, F func, Args&&... args) {
    return _graph.kernel(grid, block, shm, func, std::forward<Args>(args)...);
  }
  
  cudaTask memset(void* ptr, int value, size_t count) {
    return _graph.memset(ptr, value, count);
  }
  
  void execute() {
    cudaGraphExec exec(_graph);
    cudaStream stream;
    stream.run(exec).synchronize();
  }
  
  cudaGraph& graph() { return _graph; }
  const cudaGraph& graph() const { return _graph; }

private:
  cudaGraph _graph;
  int _device_id{0};
};

} // namespace tf

#endif // TF_ENABLE_CUDA