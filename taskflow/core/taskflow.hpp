#pragma once

#include "declarations.hpp"
#include "task.hpp"
#include "graph.hpp"
#include <tuple>
#include <cassert>
#include <algorithm>
#include <iostream>

namespace tf {

/**
 * @class Taskflow
 * @brief Contenedor principal para construir grafos de tareas.
 */
class Taskflow {
  
  friend class Executor;
  friend class Subflow;
  
public:

  Taskflow() = default;
  explicit Taskflow(const std::string& name) : _name(name) {}
  
  ~Taskflow() = default;
  
  // Movible pero no copiable
  Taskflow(Taskflow&&) = default;
  Taskflow& operator=(Taskflow&&) = default;
  Taskflow(const Taskflow&) = delete;
  Taskflow& operator=(const Taskflow&) = delete;
  
  template <typename... C>
  auto emplace(C&&... callables);
  
  template <typename C>
  Task emplace(C&& callable, const std::string& name);
  
  Task composed_of(Taskflow& taskflow);
  Task placeholder();
  
#ifdef TF_ENABLE_CUDA
  template <typename C>
  Task emplace_on(C&& callable, int gpu_id);
#endif
  
  Taskflow& name(const std::string& n) {
    _name = n;
    return *this;
  }
  
  const std::string& name() const { return _name; }
  size_t num_tasks() const { return _graph.size(); }
  bool empty() const { return _graph.empty(); }
  void clear() { _graph.clear(); }
  
  void dump(std::ostream& os) const;
  
  template <typename V>
  void for_each_task(V&& visitor) const;

private:

  std::string _name;
  Graph _graph;
  
  Node* _emplace_node();
  
  template <typename C>
  Node* _emplace_node(C&& callable);
};


// Implementación de métodos template


template <typename C>
Node* Taskflow::_emplace_node(C&& callable) {
  auto node = _graph.emplace_back();
  node->set_work(std::forward<C>(callable));
  
  using callable_t = std::decay_t<C>;
  
  if constexpr (std::is_invocable_r_v<void, callable_t>) {
    node->set_type(TaskType::STATIC);
  }
  else if constexpr (std::is_invocable_r_v<void, callable_t, Subflow&>) {
    node->set_type(TaskType::DYNAMIC);
  }
  else if constexpr (std::is_invocable_r_v<int, callable_t>) {
    node->set_type(TaskType::CONDITION);
  }
#ifdef TF_ENABLE_CUDA
  else if constexpr (std::is_invocable_r_v<void, callable_t, cudaFlow&>) {
    node->set_type(TaskType::CUDAFLOW);
  }
  else if constexpr (std::is_invocable_r_v<void, callable_t, cudaFlowCapturer&>) {
    node->set_type(TaskType::CUDAFLOW_CAPTURER);
  }
#endif
  else {
    static_assert(sizeof(C) == 0, "Invalid task callable signature");
  }
  
  return node;
}

inline Node* Taskflow::_emplace_node() {
  return _graph.emplace_back();
}

template <typename... C>
auto Taskflow::emplace(C&&... callables) {
  if constexpr (sizeof...(C) == 0) {
    return Task();
  }
  else if constexpr (sizeof...(C) == 1) {
    return Task(_emplace_node(std::forward<C>(callables)...));
  }
  else {
    return std::make_tuple(
      Task(_emplace_node(std::forward<C>(callables)))...
    );
  }
}

template <typename C>
Task Taskflow::emplace(C&& callable, const std::string& name) {
  auto node = _emplace_node(std::forward<C>(callable));
  node->set_name(name);
  return Task(node);
}

inline Task Taskflow::placeholder() {
  auto node = _emplace_node();
  node->set_type(TaskType::STATIC);
  return Task(node);
}

inline Task Taskflow::composed_of(Taskflow& taskflow) {
  auto node = _emplace_node();
  node->set_type(TaskType::MODULE);
  node->_module = &taskflow;
  return Task(node);
}

#ifdef TF_ENABLE_CUDA
template <typename C>
Task Taskflow::emplace_on(C&& callable, int gpu_id) {
  auto node = _emplace_node(std::forward<C>(callable));
  node->_gpu_id = gpu_id;
  return Task(node);
}
#endif

template <typename V>
void Taskflow::for_each_task(V&& visitor) const {
  for (size_t i = 0; i < _graph.size(); ++i) {
    visitor(Task(_graph._nodes[i]));
  }
}

inline void Taskflow::dump(std::ostream& os) const {
  os << "digraph Taskflow {\n";
  
  for (size_t i = 0; i < _graph.size(); ++i) {
    auto node = _graph._nodes[i];
    os << "  \"" << node << "\" [label=\"";
    
    if (!node->name().empty()) {
      os << node->name();
    } else {
      os << "task_" << i;
    }
    
    switch (node->type()) {
      case TaskType::CONDITION:
        os << "\" shape=diamond";
        break;
      case TaskType::CUDAFLOW:
      case TaskType::CUDAFLOW_CAPTURER:
        os << "\" shape=box3d color=purple";
        break;
      case TaskType::MODULE:
        os << "\" shape=box color=blue";
        break;
      default:
        os << "\" shape=ellipse";
        break;
    }
    
    os << "];\n";
  }
  
  for (size_t i = 0; i < _graph.size(); ++i) {
    auto node = _graph._nodes[i];
    for (auto succ : node->successors()) {
      os << "  \"" << node << "\" -> \"" << succ << "\"";
      
      if (node->type() == TaskType::CONDITION) {
        auto& succs = node->successors();
        auto it = std::find(succs.begin(), succs.end(), succ);
        if (it != succs.end()) {
          int idx = std::distance(succs.begin(), it);
          os << " [label=\"" << idx << "\"]";
        }
      }
      
      os << ";\n";
    }
  }
  
  os << "}\n";
}

/**
 * @class Subflow
 * @brief Grafo de tareas dinámico (Sección 4.2 del paper)
 */
class Subflow : public Taskflow {
  
  friend class Executor;
  
public:

  void detach() {
    _detached = true;
  }
  
  bool detached() const {
    return _detached;
  }
  
  void join();

private:

  Subflow() = default;
  explicit Subflow(Executor& executor) : _executor(&executor) {}
  
  Executor* _executor{nullptr};
  bool _detached{false};
};

} // namespace tf