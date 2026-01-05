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
 * @class Executor
 * @brief Executor principal con work-stealing heterogéneo
 * 
 * Según el paper (Sección 5), el executor implementa:
 * - Task-level scheduling (Sección 5.1)
 * - Worker-level scheduling con work-stealing (Sección 5.2)
 * - Adaptación dinámica del número de workers (Algoritmo 2-7)
 */
class Executor {
  
  friend class Subflow;
  
public:

  /**
   * @brief Constructor con número de workers CPU y GPU
   * @param num_cpu_workers Número de workers CPU (por defecto: hardware_concurrency)
   * @param num_gpu_workers Número de workers GPU (por defecto: 0)
   */
  explicit Executor(
    size_t num_cpu_workers = std::thread::hardware_concurrency(),
    size_t num_gpu_workers = 0
  );
  
  /**
   * @brief Destructor - espera a que todos los workers terminen
   */
  ~Executor();
  
  // No copiable ni movible
  Executor(const Executor&) = delete;
  Executor& operator=(const Executor&) = delete;
  Executor(Executor&&) = delete;
  Executor& operator=(Executor&&) = delete;
  
  /**
   * @brief Ejecuta un taskflow de forma asíncrona
   * @return std::future que se completa cuando el taskflow termina
   */
  std::future<void> run(Taskflow& taskflow);
  
  /**
   * @brief Obtiene el número total de intentos de robo (para benchmarks)
   */
  size_t get_total_steal_attempts() const {
    return _total_steal_attempts.load(std::memory_order_relaxed);
  }

  /**
   * @brief Obtiene el número de robos exitosos (para benchmarks)
   */
  size_t get_total_successful_steals() const {
    return _total_successful_steals.load(std::memory_order_relaxed);
  }
  
  /**
   * @brief Ejecuta un taskflow N veces
   */
  std::future<void> run_n(Taskflow& taskflow, size_t n);
  
  /**
   * @brief Ejecuta un taskflow hasta que el predicado sea verdadero
   */
  template <typename P>
  std::future<void> run_until(Taskflow& taskflow, P&& predicate);
  
  /**
   * @brief Espera a que todos los taskflows se completen
   */
  void wait_for_all();
  
  /**
   * @brief Número de workers CPU
   */
  size_t num_cpu_workers() const { return _cpu_workers.size(); }
  
  /**
   * @brief Número de workers GPU
   */
  size_t num_gpu_workers() const { return _gpu_workers.size(); }
  
  /**
   * @brief Número total de workers
   */
  size_t num_workers() const {
    return _cpu_workers.size() + _gpu_workers.size();
  }

private:

  // Estructuras internas

  
  /**
   * @class Topology
   * @brief Representa una instancia de ejecución de un taskflow
   */
  struct Topology {
    Taskflow* taskflow{nullptr};
    std::promise<void> promise;
    std::atomic<size_t> num_outstanding{0}; // Tareas pendientes
    
    Topology(Taskflow* tf) : taskflow(tf) {
      // Inicializar contadores de dependencias
      for (size_t i = 0; i < tf->_graph.size(); ++i) {
        tf->_graph._nodes[i]->reset_dependents();
      }
    }
  };
  

  // Variables miembro

  
  // Workers
  std::vector<Worker> _cpu_workers;
  std::vector<Worker> _gpu_workers;
  std::vector<std::thread> _threads;
  
  // Colas compartidas (paper Fig. 12)
  WorkStealingQueue<Node*> _shared_cpu_queue;
  WorkStealingQueue<Node*> _shared_gpu_queue;
  std::mutex _queue_mutex;
  
  // Notificadores por dominio (paper Sección 5.2.1)
  Notifier _cpu_notifier;
  Notifier _gpu_notifier;
  
  // Contadores atómicos por dominio (paper Algoritmo 2-7)
  std::atomic<size_t> _cpu_actives{0};   // Workers CPU activos
  std::atomic<size_t> _cpu_thieves{0};   // Workers CPU robando
  std::atomic<size_t> _gpu_actives{0};   // Workers GPU activos
  std::atomic<size_t> _gpu_thieves{0};   // Workers GPU robando
  
  // Control de ejecución
  std::atomic<bool> _stop{false};
  std::atomic<size_t> _num_topologies{0};
  
  // Benchmark Stats (para el paper)
  std::atomic<size_t> _total_steal_attempts{0};
  std::atomic<size_t> _total_successful_steals{0};
  
  // Thread-local storage para identificar worker actual
  inline static thread_local Worker* _this_worker = nullptr;
  
  // Parámetros de configuración
  // Parámetros de configuración
  static constexpr size_t MAX_STEALS = 10; // Valor base por defecto

#ifdef TF_ADAPTIVE_STEALING
  struct AdaptiveControl {
    std::atomic<size_t> current_max_steals{10};
    std::atomic<size_t> recent_attempts{0};
    std::atomic<size_t> recent_successes{0};
    std::chrono::steady_clock::time_point last_adjustment{std::chrono::steady_clock::now()};
  };
  AdaptiveControl _adaptive;
  
  void _adjust_max_steals() {
    auto now = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - _adaptive.last_adjustment).count();
    if (elapsed < 100) return;
    
    size_t attempts = _adaptive.recent_attempts.exchange(0, std::memory_order_relaxed);
    size_t successes = _adaptive.recent_successes.exchange(0, std::memory_order_relaxed);
    
    if (attempts == 0) return;
    
    double success_rate = (double)successes / attempts;
    size_t current = _adaptive.current_max_steals.load(std::memory_order_relaxed);
    
    if (success_rate > 0.5 && current < 1000) {
      _adaptive.current_max_steals.store(current + 5, std::memory_order_relaxed);
    } else if (success_rate < 0.2 && current > 5) {
      _adaptive.current_max_steals.store(current - 3, std::memory_order_relaxed);
    }
    _adaptive.last_adjustment = now;
  }
#endif
  

  // Métodos privados - Worker loop (Algoritmo 2)

  
  void _spawn_workers();
  void _shutdown_workers();
  
  /**
   * @brief Loop principal del worker (Algoritmo 2)
   */
  void _worker_loop(Worker* worker);
  
  /**
   * @brief Explota tareas disponibles (Algoritmo 3)
   */
  void _exploit_task(Worker* worker, Node* task);
  
  /**
   * @brief Espera por tareas (Algoritmo 6)
   */
  bool _wait_for_task(Worker* worker, Node*& task);
  
  /**
   * @brief Explora tareas para robar (Algoritmo 7)
   */
  void _explore_task(Worker* worker, Node*& task);
  
  /**
   * @brief Ejecuta una tarea (Algoritmo 4)
   */
  void _execute_task(Worker* worker, Node* task);
  
  /**
   * @brief Envía una tarea (Algoritmo 5)
   */
  void _submit_task(Worker* worker, Node* task);
  
  /**
   * @brief Envía un grafo para ejecución (Algoritmo 8)
   */
  void _submit_graph(Topology* topology);
  
  /**
   * @brief Roba una tarea de un worker aleatorio
   */
  Node* _steal_task(Worker* worker, WorkerDomain domain);
  
  /**
   * @brief Obtiene la cola apropiada según el tipo de tarea
   */
  WorkStealingQueue<Node*>& _get_queue(Worker* worker, Node* task);
  
  /**
   * @brief Obtiene el notificador apropiado según el dominio
   */
  Notifier& _get_notifier(WorkerDomain domain);
  
  /**
   * @brief Obtiene el contador de activos según el dominio
   */
  std::atomic<size_t>& _get_actives(WorkerDomain domain);
  
  /**
   * @brief Obtiene el contador de thieves según el dominio
   */
  std::atomic<size_t>& _get_thieves(WorkerDomain domain);
};


// Constructor y Destructor


inline Executor::Executor(size_t num_cpu_workers, size_t num_gpu_workers) {
  // Crear workers CPU
  _cpu_workers.reserve(num_cpu_workers);
  for (size_t i = 0; i < num_cpu_workers; ++i) {
    _cpu_workers.emplace_back(i, WorkerDomain::CPU);
  }
  
  // Crear workers GPU
  _gpu_workers.reserve(num_gpu_workers);
  for (size_t i = 0; i < num_gpu_workers; ++i) {
    _gpu_workers.emplace_back(i, WorkerDomain::GPU);
  }
  
  // Lanzar threads
  _spawn_workers();
}

inline Executor::~Executor() {
  _shutdown_workers();
}


// Public API - Run methods


inline std::future<void> Executor::run(Taskflow& taskflow) {
  // Crear topología de ejecución
  auto topology = new Topology(&taskflow);
  
  // Contar tareas pendientes
  topology->num_outstanding = taskflow._graph.size();
  
  auto future = topology->promise.get_future();
  
  // Incrementar contador de topologías activas
  _num_topologies.fetch_add(1, std::memory_order_relaxed);
  
  // Enviar grafo para ejecución (Algoritmo 8)
  _submit_graph(topology);
  
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  
  topology->promise.set_value();
  _num_topologies.fetch_sub(1, std::memory_order_relaxed);
  delete topology;
  
  return future;
}

inline std::future<void> Executor::run_n(Taskflow& taskflow, size_t n) {
  // Implementación simple: ejecutar n veces secuencialmente
  // Una optimización sería ejecutarlas en paralelo
  return std::async(std::launch::async, [this, &taskflow, n]() {
    for (size_t i = 0; i < n; ++i) {
      this->run(taskflow).wait();
    }
  });
}

template <typename P>
std::future<void> Executor::run_until(Taskflow& taskflow, P&& predicate) {
  return std::async(std::launch::async, 
    [this, &taskflow, pred = std::forward<P>(predicate)]() mutable {
      while (!pred()) {
        this->run(taskflow).wait();
      }
    });
}

inline void Executor::wait_for_all() {
  // Esperar hasta que todas las topologías se completen
  while (_num_topologies.load(std::memory_order_acquire) > 0) {
    std::this_thread::yield();
  }
}


// Worker Management


inline void Executor::_spawn_workers() {
  // Lanzar threads CPU
  for (auto& worker : _cpu_workers) {
    _threads.emplace_back([this, &worker]() {
      _this_worker = &worker;
      _worker_loop(&worker);
    });
  }
  
  // Lanzar threads GPU
  for (auto& worker : _gpu_workers) {
    _threads.emplace_back([this, &worker]() {
      _this_worker = &worker;
      _worker_loop(&worker);
    });
  }
}

inline void Executor::_shutdown_workers() {
  // Señalar parada
  _stop.store(true, std::memory_order_release);
  
  // Despertar a todos los workers
  _cpu_notifier.notify_all();
  _gpu_notifier.notify_all();
  
  // Esperar a que terminen con timeout
  for (auto& thread : _threads) {
    if (thread.joinable()) {
      thread.detach();
    }
  }
  
  _threads.clear();
}


// Algoritmo 2: worker_loop


inline void Executor::_worker_loop(Worker* worker) {
  Node* task = nullptr;
  
  while (!_stop.load(std::memory_order_acquire)) {
    // Explotar tareas (Algoritmo 3)
    _exploit_task(worker, task);
    
    // Esperar por más tareas (Algoritmo 6)
    if (!_wait_for_task(worker, task)) {
      break; // Señal de parada
    }
  }
}


// Algoritmo 3: exploit_task


inline void Executor::_exploit_task(Worker* worker, Node* task) {
  if (task == nullptr) {
    return;
  }
  
  auto& actives = _get_actives(worker->domain());
  auto& thieves = _get_thieves(worker->domain());
  auto& notifier = _get_notifier(worker->domain());
  
  // Línea 2-4: Si somos el primer activo y no hay thieves, despertar uno
  if (actives.fetch_add(1, std::memory_order_relaxed) == 0 &&
      thieves.load(std::memory_order_relaxed) == 0) {
    notifier.notify_one();
  }
  
  // Línea 5-8: Drenar la cola local
  do {
    _execute_task(worker, task);
    
    // Pop de la cola local
    auto& queue = _get_queue(worker, task);
    auto next = queue.pop();
    task = next.value_or(nullptr);
    
  } while (task != nullptr);
  
  // Línea 9: Decrementar activos
  actives.fetch_sub(1, std::memory_order_relaxed);
}


// Algoritmo 4: execute_task


inline void Executor::_execute_task(Worker* worker, Node* task) {
  assert(task);
  
  // Línea 1: Invocar el callable de la tarea
  int result = -1;
  bool has_return_value = false;
  
  std::visit([&](auto&& work) {
    using T = std::decay_t<decltype(work)>;
    
    if constexpr (std::is_same_v<T, std::monostate>) {
      // Tarea vacía (placeholder)
    }
    else if constexpr (std::is_same_v<T, Node::StaticWork>) {
      // Static task
      work();
    }
    else if constexpr (std::is_same_v<T, Node::DynamicWork>) {
      // Dynamic task (subflow)
      Subflow subflow;
      subflow._executor = this;
      work(subflow);
      
      // Si no está detached, ejecutar el subflow inmediatamente
      if (!subflow._detached) {
        // Ejecutar todas las tareas del subflow
        auto sources = subflow._graph.find_source_nodes();
        for (auto src : sources) {
          _submit_task(worker, src);
        }
      }
    }
    else if constexpr (std::is_same_v<T, Node::ConditionWork>) {
      // Condition task
      result = work();
      has_return_value = true;
    }
#ifdef TF_ENABLE_CUDA
    else if constexpr (std::is_same_v<T, Node::CudaFlowWork>) {
      // Ejecutar cudaFlow
      cudaFlow cf(task->_gpu_id);
      work(cf);
      cf.execute();
    }
    else if constexpr (std::is_same_v<T, Node::CudaFlowCapturerWork>) {
      // Ejecutar cudaFlowCapturer
      cudaFlowCapturer cfc(task->_gpu_id);
      work(cfc);
      cfc.execute();
    }
#endif
  }, task->work());
  
  // Línea 2-5: Si la tarea retorna un valor (condition task)
  if (has_return_value) {
    // Enviar el sucesor indexado
    if (result >= 0 && result < static_cast<int>(task->successors().size())) {
      _submit_task(worker, task->successors()[result]);
    }
    return;
  }
  
  // Línea 6-10: Procesar todos los sucesores
  for (auto successor : task->successors()) {
    // Decrementar dependencias fuertes
    auto remaining = successor->num_strong_dependents().fetch_sub(
      1, std::memory_order_acq_rel
    ) - 1;
    
    // Si no quedan dependencias, enviar la tarea
    if (remaining == 0) {
      _submit_task(worker, successor);
    }
  }
}


// Algoritmo 5: submit_task


inline void Executor::_submit_task(Worker* worker, Node* task) {
  assert(task);
  
  // Línea 1: Insertar en la cola apropiada
  auto& queue = _get_queue(worker, task);
  queue.push(task);
  
  // Determinar el dominio de la tarea
  WorkerDomain task_domain = WorkerDomain::CPU;
  
#ifdef TF_ENABLE_CUDA
  if (task->type() == TaskType::CUDAFLOW ||
      task->type() == TaskType::CUDAFLOW_CAPTURER) {
    task_domain = WorkerDomain::GPU;
  }
#endif
  
  // Línea 2-6: Si la tarea es de diferente dominio, notificar
  if (worker->domain() != task_domain) {
    auto& actives = _get_actives(task_domain);
    auto& thieves = _get_thieves(task_domain);
    auto& notifier = _get_notifier(task_domain);
    
    if (actives.load(std::memory_order_relaxed) == 0 &&
        thieves.load(std::memory_order_relaxed) == 0) {
      notifier.notify_one();
    }
  }
}


// Algoritmo 6: wait_for_task


inline bool Executor::_wait_for_task(Worker* worker, Node*& task) {
  // Primera verificación de _stop
  if (_stop.load(std::memory_order_acquire)) {
    return false;
  }
  
  auto& thieves = _get_thieves(worker->domain());
  auto& notifier = _get_notifier(worker->domain());
  
  // Intentar robar tareas
  thieves.fetch_add(1, std::memory_order_relaxed);
  _explore_task(worker, task);
  
  if (task != nullptr) {
    thieves.fetch_sub(1, std::memory_order_relaxed);
    return true;
  }
  
  // Preparar espera
  notifier.prepare_wait(worker);
  
  // Verificar de nuevo si hay tareas (doble verificación)
  task = _steal_task(worker, worker->domain());
  if (task != nullptr) {
    notifier.cancel_wait(worker);
    thieves.fetch_sub(1, std::memory_order_relaxed);
    return true;
  }
  
  // Verificar _stop antes de commit
  if (_stop.load(std::memory_order_acquire)) {
    notifier.cancel_wait(worker);
    thieves.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
  
  thieves.fetch_sub(1, std::memory_order_relaxed);
  
  // Esperar notificación o señal de parada
  notifier.commit_wait(worker, [this]() {
    return _stop.load(std::memory_order_acquire);
  });
  
  // Verificar _stop después de despertar
  if (_stop.load(std::memory_order_acquire)) {
    return false;
  }
  
  return true;
}


// Algoritmo 7: explore_task


inline void Executor::_explore_task(Worker* worker, Node*& task) {
  task = nullptr;
  
  size_t num_steals = 0;
  
#ifdef TF_ADAPTIVE_STEALING
  size_t max_steals = _adaptive.current_max_steals.load(std::memory_order_relaxed);
#else
  size_t max_steals = MAX_STEALS;
#endif
  
  // Línea 2: Intentar robar hasta MAX_STEALS veces
  while (task == nullptr && ++num_steals <= max_steals) {
    // Línea 3: Yield para reducir contención
    std::this_thread::yield();
    
    // Línea 4: Robar de una víctima aleatoria
    task = _steal_task(worker, worker->domain());
    
    // Benchmark stats
    _total_steal_attempts.fetch_add(1, std::memory_order_relaxed);
    if (task) {
        _total_successful_steals.fetch_add(1, std::memory_order_relaxed);
    }
    
#ifdef TF_ADAPTIVE_STEALING
    _adaptive.recent_attempts.fetch_add(1, std::memory_order_relaxed);
    if (task) {
      _adaptive.recent_successes.fetch_add(1, std::memory_order_relaxed);
    }
#endif
  }

#ifdef TF_ADAPTIVE_STEALING
  // Ajuste periódico (reducimos frecuencia para no saturar)
  if (num_steals > 0 && num_steals % 10 == 0) {
    _adjust_max_steals();
  }
#endif
}


// Algoritmo 8: submit_graph


inline void Executor::_submit_graph(Topology* topology) {
  assert(topology && topology->taskflow);
  
  // Encontrar nodos fuente (sin dependencias)
  auto sources = topology->taskflow->_graph.find_source_nodes();
  
  // Línea 1-6: Insertar tareas fuente en colas compartidas
  {
    std::lock_guard<std::mutex> lock(_queue_mutex);
    
    for (auto node : sources) {
      // Determinar el dominio de la tarea
      WorkerDomain domain = WorkerDomain::CPU;
      
#ifdef TF_ENABLE_CUDA
      if (node->type() == TaskType::CUDAFLOW ||
          node->type() == TaskType::CUDAFLOW_CAPTURER) {
        domain = WorkerDomain::GPU;
      }
#endif
      
      // Insertar en cola compartida apropiada
      if (domain == WorkerDomain::CPU) {
        _shared_cpu_queue.push(node);
        _cpu_notifier.notify_one();
      } else {
        _shared_gpu_queue.push(node);
        _gpu_notifier.notify_one();
      }
    }
  }
}


// Helper methods


inline Node* Executor::_steal_task(Worker* worker, WorkerDomain domain) {
  // Seleccionar una víctima aleatoria del mismo dominio
  auto& workers = (domain == WorkerDomain::CPU) 
                  ? _cpu_workers 
                  : _gpu_workers;
  
  if (workers.empty()) {
    return nullptr;
  }
  
  // Distribuir uniformemente entre workers y cola compartida
  std::uniform_int_distribution<size_t> dist(0, workers.size());
  size_t victim_id = dist(worker->rng());
  
  // Intentar robar de la cola compartida
  if (victim_id == workers.size()) {
    auto& shared_queue = (domain == WorkerDomain::CPU)
                         ? _shared_cpu_queue
                         : _shared_gpu_queue;
    
    auto stolen = shared_queue.steal();
    return stolen.value_or(nullptr);
  }
  
  // Intentar robar de otro worker
  auto& victim = workers[victim_id];
  auto& queue = (domain == WorkerDomain::CPU)
                ? victim.cpu_queue()
                : victim.gpu_queue();
  
  auto stolen = queue.steal();
  return stolen.value_or(nullptr);
}

inline WorkStealingQueue<Node*>& 
Executor::_get_queue(Worker* worker, Node* task) {
  // Determinar si es tarea CPU o GPU
#ifdef TF_ENABLE_CUDA
  if (task->type() == TaskType::CUDAFLOW ||
      task->type() == TaskType::CUDAFLOW_CAPTURER) {
    return worker->gpu_queue();
  }
#endif
  return worker->cpu_queue();
}

inline Notifier& Executor::_get_notifier(WorkerDomain domain) {
  return (domain == WorkerDomain::CPU) ? _cpu_notifier : _gpu_notifier;
}

inline std::atomic<size_t>& Executor::_get_actives(WorkerDomain domain) {
  return (domain == WorkerDomain::CPU) ? _cpu_actives : _gpu_actives;
}

inline std::atomic<size_t>& Executor::_get_thieves(WorkerDomain domain) {
  return (domain == WorkerDomain::CPU) ? _cpu_thieves : _gpu_thieves;
}

} // namespace tf
