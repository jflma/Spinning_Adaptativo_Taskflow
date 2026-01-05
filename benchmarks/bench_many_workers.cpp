// Benchmark 3: Many Workers, Few Tasks
// Escenario: Muchos workers compitiendo por pocas tareas
// Objetivo: Adaptive reduce tiempo de spinning inútil

#include <taskflow/taskflow.hpp>
#include <iostream>
#include <chrono>
#include <thread>

void compute_heavy_task() {
  volatile double result = 0.0;
  for (size_t i = 0; i < 1000000; ++i) {
    result += std::sqrt(i) * std::log(i + 1);
  }
}

int main() {
  // Configuración: muchos workers (hardware_concurrency)
  // pero pocas tareas (menos que workers)
  const size_t NUM_TASKS = std::thread::hardware_concurrency() / 2;
  const size_t NUM_ITERATIONS = 50;
  
  tf::Executor executor;  // Usa todos los cores disponibles
  
  auto start_total = std::chrono::high_resolution_clock::now();
  
  for (size_t iter = 0; iter < NUM_ITERATIONS; ++iter) {
    tf::Taskflow taskflow;
    
    // Crear pocas tareas (workers idle spinning esperando)
    for (size_t i = 0; i < NUM_TASKS; ++i) {
      taskflow.emplace([]() {
        compute_heavy_task();
      });
    }
    
    executor.run(taskflow).wait();
  }
  
  auto end_total = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(
    end_total - start_total
  ).count();
  
  size_t available_cores = std::thread::hardware_concurrency();
  
  std::cout << "Benchmark 3 - Many Workers, Few Tasks\n";
  std::cout << "======================================\n";
  std::cout << "Available cores: " << available_cores << "\n";
  std::cout << "Tasks per iteration: " << NUM_TASKS << " (ratio: " 
            << (double)available_cores / NUM_TASKS << "x workers)\n";
  std::cout << "Total iterations: " << NUM_ITERATIONS << "\n";
  std::cout << "Total tasks executed: " << (NUM_TASKS * NUM_ITERATIONS) << "\n";
  std::cout << "Execution time: " << duration << " ms\n";
  std::cout << "Avg time per iteration: " << (duration / (double)NUM_ITERATIONS) << " ms\n";
  
  size_t total_tasks = NUM_TASKS * NUM_ITERATIONS;
  size_t attempts = executor.get_total_steal_attempts();
  size_t successes = executor.get_total_successful_steals();
  size_t failed = attempts - successes;

  std::cout << "Throughput: " << (total_tasks * 1000.0 / duration) << " tasks/sec\n";
  std::cout << "Steal Attempts: " << attempts << "\n";
  std::cout << "Failed Steals: " << failed << " (" << (attempts > 0 ? (failed * 100.0 / attempts) : 0) << "%)\n";
  std::cout << "CPU Efficiency: " << (attempts / (double)total_tasks) << " att/task\n";
  
  return 0;
}
