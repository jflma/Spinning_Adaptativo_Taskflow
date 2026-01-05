// SAXPY example using Taskflow with CUDA Graph
#include <taskflow/taskflow.hpp>
#include <taskflow/cuda/cudaflow.hpp>
#include <iostream>
#include <vector>
#include <cmath>

// CUDA Kernel: y = alpha*x + y
__global__ void saxpy(size_t N, float alpha, float* dx, float* dy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    dy[i] = alpha * dx[i] + dy[i];
  }
}

int main() {
  
  const size_t N = 1 << 20;  // 1 million elements
  
  // Host vectors
  std::vector<float> hx(N, 1.0f);  // x = 1.0
  std::vector<float> hy(N, 2.0f);  // y = 2.0
  
  // Device pointers
  float* dx = nullptr;
  float* dy = nullptr;
  
  // Allocate device memory
  cudaMalloc(&dx, N * sizeof(float));
  cudaMalloc(&dy, N * sizeof(float));
  
  // Create Taskflow executor and taskflow
  tf::Executor executor;
  tf::Taskflow taskflow;
  
  // Create a CUDA Graph task
  tf::Task cudaflow_task = taskflow.emplace([&]() {
    tf::cudaGraph cg;
    
    // Copy host to device
    tf::cudaTask h2d_x = cg.copy(dx, hx.data(), N);
    tf::cudaTask h2d_y = cg.copy(dy, hy.data(), N);
    
    // Launch SAXPY kernel: y = 2.0*x + y
    tf::cudaTask kernel = cg.kernel(
      (N + 255) / 256,  // grid size
      256,              // block size
      0,                // shared memory
      saxpy, N, 2.0f, dx, dy
    );
    
    // Copy device to host
    tf::cudaTask d2h_x = cg.copy(hx.data(), dx, N);
    tf::cudaTask d2h_y = cg.copy(hy.data(), dy, N);
    
    // Set dependencies
    kernel.succeed(h2d_x, h2d_y)
          .precede(d2h_x, d2h_y);
    
    // Instantiate an executable CUDA graph and run it through a stream
    tf::cudaGraphExec exec(cg);
    tf::cudaStream stream;
    stream.run(exec).synchronize();
    
  }).name("CUDA Graph Task");
  
  // Execute the taskflow
  executor.run(taskflow).wait();
  
  // Verify results
  // Expected: x should still be 1.0, y should be 2.0*1.0 + 2.0 = 4.0
  float max_error = 0.0f;
  for (size_t i = 0; i < N; i++) {
    max_error = std::max(max_error, std::abs(hx[i] - 1.0f));
    max_error = std::max(max_error, std::abs(hy[i] - 4.0f));
  }
  
  std::cout << "SAXPY finished with max error: " << max_error << '\n';
  
  if (max_error < 1e-5f) {
    std::cout << "Test PASSED!\n";
  } else {
    std::cout << "Test FAILED!\n";
  }
  
  // Free device memory
  cudaFree(dx);
  cudaFree(dy);
  
  return 0;
}
