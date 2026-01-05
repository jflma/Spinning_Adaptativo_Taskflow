// Benchmark 1: Heterogeneous Task Duration
// Escenario: Tareas con duraciones muy diferentes
// Objetivo: Mostrar cómo adaptive se ajusta a la variabilidad

#include <taskflow/taskflow.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include <random>
#include <thread>

void simulate_work(size_t microseconds) {
  auto start = std::chrono::high_resolution_clock::now();
  while (true) {
    auto now = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(now - start).count();
    if (elapsed >= microseconds) break;
  }
}

int main() {
  const size_t NUM_TASKS = 1000;
  
  std::random_device rd;
  std::mt19937 gen(42); // Seed fijo para reproducibilidad
  std::uniform_int_distribution<> short_task(10, 100);     // 10-100 μs
  std::uniform_int_distribution<> long_task(5000, 10000);  // 5-10 ms
  
  // Generar duración de tareas: 90% cortas, 10% largas (heterogéneo)
  std::vector<size_t> task_durations(NUM_TASKS);
  for (size_t i = 0; i < NUM_TASKS; ++i) {
    if (i % 10 == 0) {
      task_durations[i] = long_task(gen);
    } else {
      task_durations[i] = short_task(gen);
    }
  }
  
  tf::Executor executor;
  tf::Taskflow taskflow;
  
  // Crear tareas
  std::vector<tf::Task> tasks;
  for (size_t i = 0; i < NUM_TASKS; ++i) {
    tasks.push_back(taskflow.emplace([duration = task_durations[i]]() {
      simulate_work(duration);
    }));
  }
  
  // Medir tiempo de ejecución
  auto start = std::chrono::high_resolution_clock::now();
  
  executor.run(taskflow).wait();
  
  auto end = std::chrono::high_resolution_clock::now();
  auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
  
  std::cout << "Benchmark 1 - Heterogeneous Tasks\n";
  std::cout << "==================================\n";
  std::cout << "Total tasks: " << NUM_TASKS << "\n";
  std::cout << "Execution time: " << duration << " ms\n";
  std::cout << "Tasks/second: " << (NUM_TASKS * 1000.0 / duration) << "\n";
  
  size_t attempts = executor.get_total_steal_attempts();
  size_t successes = executor.get_total_successful_steals();
  size_t failed = attempts - successes;
  
  std::cout << "Throughput: " << (NUM_TASKS * 1000.0 / duration) << " tasks/sec\n";
  std::cout << "Steal Attempts: " << attempts << "\n";
  std::cout << "Failed Steals: " << failed << " (" << (attempts > 0 ? (failed * 100.0 / attempts) : 0) << "%)\n";
  std::cout << "CPU Efficiency: " << (attempts / (double)NUM_TASKS) << " att/task\n";
  
  return 0;
}
