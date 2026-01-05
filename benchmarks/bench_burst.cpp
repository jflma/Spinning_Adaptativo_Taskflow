// Benchmark 2: Burst Workload
// Escenario: Períodos de alta actividad seguidos de baja actividad
// Objetivo: Adaptive reduce spinning durante períodos de baja actividad

#include <taskflow/taskflow.hpp>
#include <iostream>
#include <chrono>
#include <thread>

void cpu_intensive_work(size_t iterations) {
  volatile double result = 0.0;
  for (size_t i = 0; i < iterations; ++i) {
    result += std::sin(i) * std::cos(i);
  }
}

int main() {
  const size_t NUM_BURSTS = 10;
  const size_t TASKS_PER_BURST = 100;
  const size_t IDLE_MS = 50; // Tiempo entre bursts
  
  tf::Executor executor;
  
  auto start_total = std::chrono::high_resolution_clock::now();
  
  for (size_t burst = 0; burst < NUM_BURSTS; ++burst) {
    tf::Taskflow taskflow;
    
    // Crear burst de tareas
    for (size_t i = 0; i < TASKS_PER_BURST; ++i) {
      taskflow.emplace([i]() {
        cpu_intensive_work(10000 + i * 100);
      });
    }
    
    executor.run(taskflow).wait();
    
    // Período idle entre bursts
    if (burst < NUM_BURSTS - 1) {
      std::this_thread::sleep_for(std::chrono::milliseconds(IDLE_MS));
    }
  }
  
  auto end_total = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
    end_total - start_total
  ).count();
  
  std::cout << "Benchmark 2 - Burst Workload\n";
  std::cout << "=============================\n";
  std::cout << "Number of bursts: " << NUM_BURSTS << "\n";
  std::cout << "Tasks per burst: " << TASKS_PER_BURST << "\n";
  std::cout << "Idle time between bursts: " << IDLE_MS << " ms\n";
  std::cout << "Total execution time: " << duration << " ms\n";
  std::cout << "Expected idle time: " << (NUM_BURSTS - 1) * IDLE_MS << " ms\n";
  std::cout << "Actual work time: " << (duration - (NUM_BURSTS - 1) * IDLE_MS) << " ms\n";
  
  size_t total_tasks = NUM_BURSTS * TASKS_PER_BURST;
  size_t attempts = executor.get_total_steal_attempts();
  size_t successes = executor.get_total_successful_steals();
  size_t failed = attempts - successes;

  std::cout << "Throughput: " << (total_tasks * 1000.0 / duration) << " tasks/sec\n";
  std::cout << "Steal Attempts: " << attempts << "\n";
  std::cout << "Failed Steals: " << failed << " (" << (attempts > 0 ? (failed * 100.0 / attempts) : 0) << "%)\n";
  std::cout << "CPU Efficiency: " << (attempts / (double)total_tasks) << " att/task\n";
  
  return 0;
}
