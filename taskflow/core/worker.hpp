#pragma once

#include "declarations.hpp"
#include "notifier.hpp"
#include <thread>
#include <deque>
#include <random>
#include <atomic>
#include <cassert>

namespace tf {

/**
 * @class WorkStealingQueue
 * @brief Cola lock-free para work-stealing (basada en Chase-Lev)
 * 
 * Según el paper (Sección 5.2), usamos el algoritmo de [36] (Chase-Lev).
 * Solo el dueño puede push/pop desde un extremo, múltiples threads
 * pueden steal desde el otro extremo.
 */
template <typename T>
class WorkStealingQueue {
public:
  
  WorkStealingQueue(size_t capacity = 1024) 
    : _capacity(capacity)
    , _mask(capacity - 1)
    , _buffer(new T[capacity]) {
    assert((capacity & (capacity - 1)) == 0); // debe ser potencia de 2
  }
  
  ~WorkStealingQueue() {
    delete[] _buffer;
  }
  WorkStealingQueue(WorkStealingQueue&& other) noexcept
    : _top(other._top.load())
    , _bottom(other._bottom.load())
    , _capacity(other._capacity)
    , _mask(other._mask)
    , _buffer(other._buffer) {
    other._buffer = nullptr;
    other._capacity = 0;
  }
  WorkStealingQueue& operator=(WorkStealingQueue&& other) noexcept {
    if (this != &other) {
      delete[] _buffer;
      
      _top.store(other._top.load());
      _bottom.store(other._bottom.load());
      _capacity = other._capacity;
      _mask = other._mask;
      _buffer = other._buffer;
      
      other._buffer = nullptr;
      other._capacity = 0;
    }
    return *this;
  }
  
  // NO copiable
  WorkStealingQueue(const WorkStealingQueue&) = delete;
  WorkStealingQueue& operator=(const WorkStealingQueue&) = delete;
  /**
   * @brief Push (solo el dueño)
   */
  void push(T item) {
    auto b = _bottom.load(std::memory_order_relaxed);
    auto t = _top.load(std::memory_order_acquire);
    
    // Expandir si es necesario
    if (b - t >= _capacity) {
      resize(2 * _capacity);
    }
    
    _buffer[b & _mask] = item;
    _bottom.store(b + 1, std::memory_order_release);
  }
  
  /**
   * @brief Pop (solo el dueño)
   */
  std::optional<T> pop() {
    auto b = _bottom.load(std::memory_order_relaxed) - 1;
    _bottom.store(b, std::memory_order_relaxed);
    
    std::atomic_thread_fence(std::memory_order_seq_cst);
    
    auto t = _top.load(std::memory_order_relaxed);
    
    std::optional<T> item;
    
    if (t <= b) {
      // Cola no vacía
      item = _buffer[b & _mask];
      
      if (t == b) {
        // Última tarea, competir con thieves
        if (!_top.compare_exchange_strong(t, t + 1,
                                          std::memory_order_seq_cst,
                                          std::memory_order_relaxed)) {
          // Perdimos la competencia
          item = std::nullopt;
        }
        _bottom.store(b + 1, std::memory_order_relaxed);
      }
    } else {
      // Cola vacía
      _bottom.store(b + 1, std::memory_order_relaxed);
    }
    
    return item;
  }
  
  /**
   * @brief Steal (múltiples ladrones)
   */
  std::optional<T> steal() {
    auto t = _top.load(std::memory_order_acquire);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto b = _bottom.load(std::memory_order_acquire);
    
    std::optional<T> item;
    
    if (t < b) {
      // Cola no vacía
      item = _buffer[t & _mask];
      
      if (!_top.compare_exchange_strong(t, t + 1,
                                        std::memory_order_seq_cst,
                                        std::memory_order_relaxed)) {
        // Otro ladrón ganó
        return std::nullopt;
      }
    }
    
    return item;
  }
  
  /**
   * @brief Verifica si está vacía (aproximado)
   */
  bool empty() const {
    auto b = _bottom.load(std::memory_order_relaxed);
    auto t = _top.load(std::memory_order_relaxed);
    return t >= b;
  }
  
  /**
   * @brief Tamaño aproximado
   */
  size_t size() const {
    auto b = _bottom.load(std::memory_order_relaxed);
    auto t = _top.load(std::memory_order_relaxed);
    return b >= t ? b - t : 0;
  }

private:
  
  void resize(size_t new_capacity) {
    auto new_buffer = new T[new_capacity];
    auto new_mask = new_capacity - 1;
    
    auto b = _bottom.load(std::memory_order_relaxed);
    auto t = _top.load(std::memory_order_relaxed);
    
    for (size_t i = t; i < b; ++i) {
      new_buffer[i & new_mask] = _buffer[i & _mask];
    }
    
    delete[] _buffer;
    _buffer = new_buffer;
    _capacity = new_capacity;
    _mask = new_mask;
  }
  
  std::atomic<int64_t> _top{0};
  std::atomic<int64_t> _bottom{0};
  size_t _capacity;
  size_t _mask;
  T* _buffer;
};

/**
 * @enum WorkerDomain
 * @brief Dominio del worker (CPU o GPU)
 * Según el paper (Sección 5.2.1), separamos workers por dominio
 */
enum class WorkerDomain : int {
  CPU = 0,
  GPU = 1
};

/**
 * @class Worker
 * @brief Worker thread que ejecuta tareas
 * 
 * Según el paper (Sección 5.2), cada worker tiene:
 * - Una cola de tareas CPU (CTQ)
 * - Una cola de tareas GPU (GTQ)
 * - Capacidad de robar tareas de otros workers
 */
class Worker {
  
  friend class Executor;
  
public:

  Worker() = default;
  
  explicit Worker(size_t id, WorkerDomain domain = WorkerDomain::CPU)
    : _id(id)
    , _domain(domain)
    , _rng(std::random_device{}()) {
  }
  
  /**
   * @brief ID del worker
   */
  size_t id() const { return _id; }
  
  /**
   * @brief Dominio del worker (CPU/GPU)
   */
  WorkerDomain domain() const { return _domain; }
  
  /**
   * @brief Cola de tareas CPU
   */
  WorkStealingQueue<Node*>& cpu_queue() { return _cpu_queue; }
  
  /**
   * @brief Cola de tareas GPU
   */
  WorkStealingQueue<Node*>& gpu_queue() { return _gpu_queue; }
  
  /**
   * @brief Generador de números aleatorios (para seleccionar víctima)
   */
  std::mt19937& rng() { return _rng; }

private:
  
  size_t _id{0};
  WorkerDomain _domain{WorkerDomain::CPU};
  
  // Colas de trabajo (paper Fig. 12)
  WorkStealingQueue<Node*> _cpu_queue;
  WorkStealingQueue<Node*> _gpu_queue;
  
  // RNG para work stealing
  std::mt19937 _rng;
};

} // namespace tf