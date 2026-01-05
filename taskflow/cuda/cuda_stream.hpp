#pragma once

#ifdef TF_ENABLE_CUDA

#include "cuda_device.hpp"
#include <cuda_runtime.h>

namespace tf {

/**
 * @class cudaStream
 * @brief Wrapper RAII para cudaStream_t
 * 
 * Gestiona automáticamente la creación y destrucción de streams CUDA.
 */
class cudaStream {
public:

  /**
   * @brief Constructor - crea un stream CUDA
   */
  cudaStream() {
    TF_CHECK_CUDA(
      cudaStreamCreate(&_stream),
      "cudaStreamCreate"
    );
  }
  
  /**
   * @brief Constructor con flags
   */
  explicit cudaStream(unsigned int flags) {
    TF_CHECK_CUDA(
      cudaStreamCreateWithFlags(&_stream, flags),
      "cudaStreamCreateWithFlags"
    );
  }
  
  /**
   * @brief Destructor - destruye el stream
   */
  ~cudaStream() {
    if (_stream) {
      cudaStreamDestroy(_stream);
    }
  }
  
  // Movible pero no copiable
  cudaStream(cudaStream&& other) noexcept : _stream(other._stream) {
    other._stream = nullptr;
  }
  
  cudaStream& operator=(cudaStream&& other) noexcept {
    if (this != &other) {
      if (_stream) {
        cudaStreamDestroy(_stream);
      }
      _stream = other._stream;
      other._stream = nullptr;
    }
    return *this;
  }
  
  cudaStream(const cudaStream&) = delete;
  cudaStream& operator=(const cudaStream&) = delete;
  
  /**
   * @brief Obtiene el handle nativo del stream
   */
  cudaStream_t native_handle() const { return _stream; }
  
  /**
   * @brief Sincroniza el stream (espera a que termine)
   */
  cudaStream& synchronize() {
    TF_CHECK_CUDA(
      cudaStreamSynchronize(_stream),
      "cudaStreamSynchronize"
    );
    return *this;
  }
  
  /**
   * @brief Verifica si el stream ha terminado
   */
  bool query() const {
    auto error = cudaStreamQuery(_stream);
    if (error == cudaSuccess) {
      return true;
    } else if (error == cudaErrorNotReady) {
      return false;
    } else {
      TF_CHECK_CUDA_ERROR(error, "cudaStreamQuery");
      return false;
    }
  }
  
  /**
   * @brief Ejecuta un cudaGraphExec en este stream
   */
  template <typename GraphExec>
  cudaStream& run(GraphExec& exec);

private:
  cudaStream_t _stream{nullptr};
};

/**
 * @class cudaEvent
 * @brief Wrapper RAII para cudaEvent_t
 */
class cudaEvent {
public:

  cudaEvent() {
    TF_CHECK_CUDA(
      cudaEventCreate(&_event),
      "cudaEventCreate"
    );
  }
  
  explicit cudaEvent(unsigned int flags) {
    TF_CHECK_CUDA(
      cudaEventCreateWithFlags(&_event, flags),
      "cudaEventCreateWithFlags"
    );
  }
  
  ~cudaEvent() {
    if (_event) {
      cudaEventDestroy(_event);
    }
  }
  
  cudaEvent(cudaEvent&& other) noexcept : _event(other._event) {
    other._event = nullptr;
  }
  
  cudaEvent& operator=(cudaEvent&& other) noexcept {
    if (this != &other) {
      if (_event) {
        cudaEventDestroy(_event);
      }
      _event = other._event;
      other._event = nullptr;
    }
    return *this;
  }
  
  cudaEvent(const cudaEvent&) = delete;
  cudaEvent& operator=(const cudaEvent&) = delete;
  
  cudaEvent_t native_handle() const { return _event; }
  
  void record(cudaStream_t stream = 0) {
    TF_CHECK_CUDA(
      cudaEventRecord(_event, stream),
      "cudaEventRecord"
    );
  }
  
  void synchronize() {
    TF_CHECK_CUDA(
      cudaEventSynchronize(_event),
      "cudaEventSynchronize"
    );
  }
  
  bool query() const {
    auto error = cudaEventQuery(_event);
    if (error == cudaSuccess) {
      return true;
    } else if (error == cudaErrorNotReady) {
      return false;
    } else {
      TF_CHECK_CUDA_ERROR(error, "cudaEventQuery");
      return false;
    }
  }

private:
  cudaEvent_t _event{nullptr};
};

} // namespace tf

#endif // TF_ENABLE_CUDA