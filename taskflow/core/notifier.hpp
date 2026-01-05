#pragma once

#include <atomic>
#include <mutex>
#include <condition_variable>
#include <vector>
#include <algorithm>
#include <chrono>
namespace tf {

/**
 * @class Notifier
 * @brief Event notifier usando protocolo 2PC (Two-Phase Commit)
 * 
 * Según el paper (Sección 5.2.1)
 * 
 * El worker esperando:
 * 1. Verifica predicado
 * 2. prepare_wait() si es falso
 * 3. Verifica predicado de nuevo
 * 4. commit_wait() si sigue falso, o cancel_wait() si es verdadero
 * 
 * El worker notificando:
 * 1. Cambia predicado a verdadero
 * 2. notify_one() o notify_all()
 */
class Notifier {
public:

  Notifier() = default;
  ~Notifier() = default;
  
  Notifier(const Notifier&) = delete;
  Notifier& operator=(const Notifier&) = delete;
  
  /**
   * @brief Prepara una espera (fase 1 de 2PC)
   */
  template <typename Worker>
  void prepare_wait(Worker* worker) {
    // Registrar que este worker quiere esperar
    std::unique_lock<std::mutex> lock(_mutex);
    _waiters.push_back(reinterpret_cast<void*>(worker));
  }
  
  /**
   * @brief Cancela una espera (aborta 2PC)
   */
  template <typename Worker>
  void cancel_wait(Worker* worker) {
    std::unique_lock<std::mutex> lock(_mutex);
    auto ptr = reinterpret_cast<void*>(worker);
    auto it = std::find(_waiters.begin(), _waiters.end(), ptr);
    if (it != _waiters.end()) {
      _waiters.erase(it);
    }
  }
  
  /**
   * @brief Confirma la espera (fase 2 de 2PC)
   * @param predicate Predicado adicional para despertar (ej: verificar _stop)
   */
  template <typename Worker, typename Predicate>
  void commit_wait(Worker* worker, Predicate&& predicate) {
    std::unique_lock<std::mutex> lock(_mutex);
    
    // Esperar con timeout para verificar periódicamente el predicado
    _cv.wait_for(lock, std::chrono::milliseconds(100), [this, &predicate]() {
      return _notified.load(std::memory_order_acquire) > 0 || predicate();
    });
    
    // Si fue despertado por notificación, decrementar
    if (_notified.load(std::memory_order_acquire) > 0) {
      _notified.fetch_sub(1, std::memory_order_release);
    }
    
    // Remover de la lista de waiters
    auto ptr = reinterpret_cast<void*>(worker);
    auto it = std::find(_waiters.begin(), _waiters.end(), ptr);
    if (it != _waiters.end()) {
      _waiters.erase(it);
    }
  }
  
  /**
   * @brief Notifica un worker
   */
  void notify_one() {
    {
      std::unique_lock<std::mutex> lock(_mutex);
      if (_waiters.empty()) {
        return;
      }
      _notified.fetch_add(1, std::memory_order_release);
    }
    _cv.notify_one();
  }
  
  /**
   * @brief Notifica todos los workers
   */
  void notify_all() {
    {
      std::unique_lock<std::mutex> lock(_mutex);
      if (_waiters.empty()) {
        return;
      }
      _notified.store(_waiters.size(), std::memory_order_release);
    }
    _cv.notify_all();
  }
  
  /**
   * @brief Número de workers esperando
   */
  size_t num_waiters() const {
    std::unique_lock<std::mutex> lock(_mutex);
    return _waiters.size();
  }

private:
  
  mutable std::mutex _mutex;
  std::condition_variable _cv;
  std::vector<void*> _waiters; // Lista de workers esperando
  std::atomic<size_t> _notified{0};
};

} // namespace tf