#pragma once

#include "declarations.hpp"
#include "taskflow.hpp"
#include "worker.hpp"
#include "notifier.hpp"
#include <thread>
#include <future>
#include <cassert>
#include <chrono>

#ifdef TF_ENABLE_CUDA
  #include "../cuda/cudaflow.hpp"
#endif

namespace tf {

/**
 * @class AdaptiveExecutor
 * @brief Executor con Adaptive MAX_STEALS
 * 
 * Mejora sobre Executor estándar: ajusta dinámicamente MAX_STEALS
 * basado en el historial de éxito de robo de tareas.
 */
class AdaptiveExecutor {
  
  friend class Task;
  friend class Taskflow;
  friend class Subflow;
  
public:

  // Constructor con configuración adaptativa
  explicit AdaptiveExecutor(size_t num_cpu_workers = std::thread::hardware_concurrency(),
                           size_t num_gpu_workers = 0);
  
  ~AdaptiveExecutor();
  
  // No copiable, movible
  AdaptiveExecutor(AdaptiveExecutor&&) = default;
  AdaptiveExecutor& operator=(AdaptiveExecutor&&) = default;
  AdaptiveExecutor(const AdaptiveExecutor&) = delete;
  AdaptiveExecutor& operator=(const AdaptiveExecutor&) = delete;
  
  // Ejecutar taskflow
  std::future<void> run(Taskflow& taskflow);
  void wait_for_all();
  
  // Obtener estadísticas de adaptive spinning
  struct AdaptiveStats {
    size_t total_steals_attempted{0};
    size_t successful_steals{0};
    size_t avg_max_steals{0};
    size_t min_max_steals{0};
    size_t max_max_steals{0};
  };
  
  AdaptiveStats get_stats() const;
  void reset_stats();

private:

  // Estructuras de control adaptativo
  struct AdaptiveControl {
    std::atomic<size_t> max_steals{10};           // Valor dinámico
    std::atomic<size_t> recent_successes{0};      // Robos exitosos recientes
    std::atomic<size_t> recent_attempts{0};       // Intentos recientes
    std::chrono::steady_clock::time_point last_adjustment;
    
    AdaptiveControl() : last_adjustment(std::chrono::steady_clock::now()) {}
  };
  
  AdaptiveControl _adaptive_control;
  
  // Ajustar MAX_STEALS basado en historial
  void _adjust_max_steals();
  
  // Registrar intento de robo
  void _record_steal_attempt(bool success);
  
  // Estadísticas globales
  std::atomic<size_t> _total_steals_attempted{0};
  std::atomic<size_t> _successful_steals{0};
  
  struct Topology {
    Taskflow* taskflow{nullptr};
    std::promise<void> promise;
    std::atomic<size_t> num_outstanding{0};
    
    Topology(Taskflow* tf) : taskflow(tf) {
      for (size_t i = 0; i < tf->_graph.size(); ++i) {
        tf->_graph._nodes[i]->reset_dependents();
      }
    }
  };
  
  std::vector<Worker> _cpu_workers;
  std::vector<Worker> _gpu_workers;
  std::vector<std::thread> _threads;
  
  WorkStealingQueue<Node*> _shared_cpu_queue;
  WorkStealingQueue<Node*> _shared_gpu_queue;
  std::mutex _queue_mutex;
  
  Notifier _cpu_notifier;
  Notifier _gpu_notifier;
  
  std::atomic<size_t> _cpu_actives{0};
  std::atomic<size_t> _cpu_thieves{0};
  std::atomic<size_t> _gpu_actives{0};
  std::atomic<size_t> _gpu_thieves{0};
  
  std::atomic<bool> _stop{false};
  std::atomic<size_t> _num_topologies{0};
  
  inline static thread_local Worker* _this_worker = nullptr;
  
  void _spawn_workers();
  void _shutdown_workers();
  void _worker_loop(Worker* worker);
  void _exploit_task(Worker* worker, Node*& task);
  bool _wait_for_task(Worker* worker, Node*& task);
  void _explore_task(Worker* worker, Node*& task);
  void _submit_graph(Topology* topology);
  void _submit_task(Worker* worker, Node* task);
  void _execute_task(Worker* worker, Node* task);
  
  Node* _steal_task(Worker* worker, WorkerDomain domain);
  
  std::atomic<size_t>& _get_thieves(WorkerDomain domain);
  std::atomic<size_t>& _get_actives(WorkerDomain domain);
  Notifier& _get_notifier(WorkerDomain domain);
};

// Constructor
inline AdaptiveExecutor::AdaptiveExecutor(size_t num_cpu_workers, size_t num_gpu_workers) {
  _cpu_workers.reserve(num_cpu_workers);
  for (size_t i = 0; i < num_cpu_workers; ++i) {
    _cpu_workers.emplace_back(i, WorkerDomain::CPU);
  }
  
  _gpu_workers.reserve(num_gpu_workers);
  for (size_t i = 0; i < num_gpu_workers; ++i) {
    _gpu_workers.emplace_back(i, WorkerDomain::GPU);
  }
  
  // Inicializar con valor recomendado del paper
  size_t total_workers = num_cpu_workers + num_gpu_workers;
  _adaptive_control.max_steals.store(10 * total_workers, std::memory_order_relaxed);
  
  _spawn_workers();
}

inline AdaptiveExecutor::~AdaptiveExecutor() {
  wait_for_all();
  _shutdown_workers();
}

// Ajuste adaptativo del MAX_STEALS
inline void AdaptiveExecutor::_adjust_max_steals() {
  auto now = std::chrono::steady_clock::now();
  auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
    now - _adaptive_control.last_adjustment
  ).count();
  
  // Ajustar cada 100ms
  if (elapsed < 100) return;
  
  size_t attempts = _adaptive_control.recent_attempts.exchange(0, std::memory_order_relaxed);
  size_t successes = _adaptive_control.recent_successes.exchange(0, std::memory_order_relaxed);
  
  if (attempts == 0) return;
  
  double success_rate = static_cast<double>(successes) / attempts;
  size_t current = _adaptive_control.max_steals.load(std::memory_order_relaxed);
  
  // Heurística adaptativa:
  // - Alta tasa de éxito (>50%): aumentar MAX_STEALS (hay trabajo)
  // - Baja tasa de éxito (<20%): reducir MAX_STEALS (poco trabajo)
  if (success_rate > 0.5 && current < 1000) {
    _adaptive_control.max_steals.store(current + 5, std::memory_order_relaxed);
  } else if (success_rate < 0.2 && current > 5) {
    _adaptive_control.max_steals.store(current - 3, std::memory_order_relaxed);
  }
  
  _adaptive_control.last_adjustment = now;
}

inline void AdaptiveExecutor::_record_steal_attempt(bool success) {
  _adaptive_control.recent_attempts.fetch_add(1, std::memory_order_relaxed);
  _total_steals_attempted.fetch_add(1, std::memory_order_relaxed);
  
  if (success) {
    _adaptive_control.recent_successes.fetch_add(1, std::memory_order_relaxed);
    _successful_steals.fetch_add(1, std::memory_order_relaxed);
  }
}

inline AdaptiveExecutor::AdaptiveStats AdaptiveExecutor::get_stats() const {
  AdaptiveStats stats;
  stats.total_steals_attempted = _total_steals_attempted.load();
  stats.successful_steals = _successful_steals.load();
  stats.avg_max_steals = _adaptive_control.max_steals.load();
  stats.min_max_steals = 5;   // Mínimo permitido
  stats.max_max_steals = 1000; // Máximo permitido
  return stats;
}

inline void AdaptiveExecutor::reset_stats() {
  _total_steals_attempted.store(0);
  _successful_steals.store(0);
  _adaptive_control.recent_attempts.store(0);
  _adaptive_control.recent_successes.store(0);
}

// explore_task con adaptive MAX_STEALS
inline void AdaptiveExecutor::_explore_task(Worker* worker, Node*& task) {
  task = nullptr;
  
  size_t num_steals = 0;
  size_t max_steals = _adaptive_control.max_steals.load(std::memory_order_relaxed);
  
  while (task == nullptr && ++num_steals <= max_steals) {
    std::this_thread::yield();
    task = _steal_task(worker, worker->domain());
    _record_steal_attempt(task != nullptr);
  }
  
  // Ajustar periódicamente
  if (num_steals % 10 == 0) {
    _adjust_max_steals();
  }
}

} 
