#pragma once

#ifdef TF_ENABLE_CUDA

#include <cuda_runtime.h>
#include <vector>
#include <stdexcept>
#include <sstream>

namespace tf {

/**
 * @brief Macro para verificar errores CUDA
 */
#define TF_CHECK_CUDA(call, msg)                                          \
  {                                                                       \
    cudaError_t error = call;                                            \
    if (error != cudaSuccess) {                                          \
      std::ostringstream oss;                                            \
      oss << "[" << __FILE__ << ":" << __LINE__ << "] "                 \
          << msg << " failed: " << cudaGetErrorString(error);            \
      throw std::runtime_error(oss.str());                               \
    }                                                                     \
  }

/**
 * @brief Macro para verificar un cudaError_t ya existente
 */
#define TF_CHECK_CUDA_ERROR(error, msg)                                   \
  {                                                                       \
    if (error != cudaSuccess) {                                          \
      std::ostringstream oss;                                            \
      oss << "[" << __FILE__ << ":" << __LINE__ << "] "                 \
          << msg << " failed: " << cudaGetErrorString(error);            \
      throw std::runtime_error(oss.str());                               \
    }                                                                     \
  }

/**
 * @class cudaScopedDevice
 * @brief RAII para cambiar el dispositivo CUDA actual
 */
class cudaScopedDevice {
public:
  explicit cudaScopedDevice(int dev) {
    TF_CHECK_CUDA(
      cudaGetDevice(&_prev_dev),
      "cudaGetDevice"
    );
    if (_prev_dev != dev) {
      TF_CHECK_CUDA(
        cudaSetDevice(dev),
        "cudaSetDevice"
      );
      _dev = dev;
    } else {
      _dev = _prev_dev;
    }
  }
  
  ~cudaScopedDevice() {
    if (_dev != _prev_dev) {
      cudaSetDevice(_prev_dev);
    }
  }

private:
  int _prev_dev{0};
  int _dev{0};
};

/**
 * @brief Obtiene el número de GPUs disponibles
 */
inline int cuda_num_devices() {
  int count = 0;
  auto error = cudaGetDeviceCount(&count);
  return (error == cudaSuccess) ? count : 0;
}

/**
 * @brief Obtiene las propiedades de un dispositivo
 */
inline cudaDeviceProp cuda_get_device_properties(int device) {
  cudaDeviceProp prop;
  TF_CHECK_CUDA(
    cudaGetDeviceProperties(&prop, device),
    "cudaGetDeviceProperties"
  );
  return prop;
}

} // namespace tf

#endif // TF_ENABLE_CUDA