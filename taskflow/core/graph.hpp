#pragma once

#include "declarations.hpp"
#include "task.hpp"
#include <vector>
#include <variant>
#include <atomic>
#include <cassert>

namespace tf {

/**
 * @class Node
 * @brief Nodo interno del grafo
 */
class Node {
  
  friend class Task;
  friend class Taskflow;
  friend class Executor;
  friend class Graph;
  friend class Subflow;
  
public:

  using StaticWork = std::function<void()>;
  using DynamicWork = std::function<void(Subflow&)>;
  using ConditionWork = std::function<int()>;
  
#ifdef TF_ENABLE_CUDA
  using CudaFlowWork = std::function<void(cudaFlow&)>;
  using CudaFlowCapturerWork = std::function<void(cudaFlowCapturer&)>;
#endif
  
  using Work = std::variant<std::monostate, StaticWork, DynamicWork, ConditionWork
#ifdef TF_ENABLE_CUDA
    , CudaFlowWork, CudaFlowCapturerWork
#endif
  >;
  
  Node() = default;
  ~Node() = default;
  
  // Acceso al callable
  template <typename C>
  void set_work(C&& c);
  
  Work& work() { return _work; }
  const Work& work() const { return _work; }
  
  // Tipo de tarea
  TaskType type() const { return _type; }
  void set_type(TaskType t) { _type = t; }
  
  // Nombre
  void set_name(const std::string& n) { _name = n; }
  const std::string& name() const { return _name; }
  
  // Dependencias
  std::vector<Node*>& successors() { return _successors; }
  const std::vector<Node*>& successors() const { return _successors; }
  
  std::vector<Node*>& dependents() { return _dependents; }
  const std::vector<Node*>& dependents() const { return _dependents; }
  
  // Contadores atómicos
  std::atomic<int>& num_strong_dependents() { return _num_strong_dependents; }
  std::atomic<int>& num_weak_dependents() { return _num_weak_dependents; }
  
  // Estado de la tarea
  void reset_dependents();
  
private:
  
  std::string _name;
  TaskType _type{TaskType::STATIC};
  Work _work;
  
  std::vector<Node*> _successors;
  std::vector<Node*> _dependents;
  
  std::atomic<int> _num_strong_dependents{0};
  std::atomic<int> _num_weak_dependents{0};
  
  Graph* _subgraph{nullptr};
  Taskflow* _module{nullptr};

#ifdef TF_ENABLE_CUDA
  int _gpu_id{0};
#endif
  
};

/**
 * @class Graph
 * @brief Contenedor interno de nodos
 */
class Graph {
  
  friend class Taskflow;
  friend class Executor;
  
public:

  Graph() = default;
  ~Graph();
  
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;
  
  Graph(Graph&&);
  Graph& operator=(Graph&&);
  
  template <typename... Args>
  Node* emplace_back(Args&&... args);
  
  Node* emplace_back();
  
  bool empty() const { return _nodes.empty(); }
  size_t size() const { return _nodes.size(); }
  
  void clear();
  
  std::vector<Node*> find_source_nodes() const;
  
  // ← AGREGAR ACCESO A _nodes
  std::vector<Node*>& nodes() { return _nodes; }
  const std::vector<Node*>& nodes() const { return _nodes; }

private:
  
  std::vector<Node*> _nodes;
};


// Node implementation (DESPUÉS de la definición de Graph)


template <typename C>
void Node::set_work(C&& c) {
  using callable_t = std::decay_t<C>;
  
  if constexpr (std::is_invocable_r_v<void, callable_t>) {
    _work = StaticWork(std::forward<C>(c));
  }
  else if constexpr (std::is_invocable_r_v<void, callable_t, Subflow&>) {
    _work = DynamicWork(std::forward<C>(c));
  }
  else if constexpr (std::is_invocable_r_v<int, callable_t>) {
    _work = ConditionWork(std::forward<C>(c));
  }
#ifdef TF_ENABLE_CUDA
  else if constexpr (std::is_invocable_r_v<void, callable_t, cudaFlow&>) {
    _work = CudaFlowWork(std::forward<C>(c));
  }
  else if constexpr (std::is_invocable_r_v<void, callable_t, cudaFlowCapturer&>) {
    _work = CudaFlowCapturerWork(std::forward<C>(c));
  }
#endif
}

inline void Node::reset_dependents() {
  int strong_count = 0;
  int weak_count = 0;
  
  for (auto dep : _dependents) {
    if (dep->type() == TaskType::CONDITION) {
      ++weak_count;
    } else {
      ++strong_count;
    }
  }
  
  _num_strong_dependents.store(strong_count, std::memory_order_relaxed);
  _num_weak_dependents.store(weak_count, std::memory_order_relaxed);
}


// Graph implementation


inline Graph::~Graph() {
  clear();
}

inline Graph::Graph(Graph&& rhs) 
  : _nodes(std::move(rhs._nodes)) {
}

inline Graph& Graph::operator=(Graph&& rhs) {
  if (this != &rhs) {
    clear();
    _nodes = std::move(rhs._nodes);
  }
  return *this;
}

template <typename... Args>
Node* Graph::emplace_back(Args&&... args) {
  auto node = new Node(std::forward<Args>(args)...);
  _nodes.push_back(node);
  return node;
}

inline Node* Graph::emplace_back() {
  auto node = new Node();
  _nodes.push_back(node);
  return node;
}

inline void Graph::clear() {
  for (auto node : _nodes) {
    delete node;
  }
  _nodes.clear();
}

inline std::vector<Node*> Graph::find_source_nodes() const {
  std::vector<Node*> sources;
  
  for (auto node : _nodes) {
    if (node->num_strong_dependents().load() == 0 &&
        node->num_weak_dependents().load() == 0) {
      sources.push_back(node);
    }
  }
  
  return sources;
}


// Task implementation (DEBE IR AL FINAL, después de Node completo)


template <typename... Ts>
Task& Task::precede(Ts&&... tasks) {
  (_add_successor(tasks), ...);
  return *this;
}

template <typename... Ts>
Task& Task::succeed(Ts&&... tasks) {
  (tasks._add_successor(*this), ...);
  return *this;
}

inline Task& Task::name(const std::string& n) {
  assert(_node);
  _node->set_name(n);
  return *this;
}

inline const std::string& Task::name() const {
  assert(_node);
  return _node->name();
}

inline size_t Task::num_strong_dependents() const {
  return _node ? _node->num_strong_dependents().load() : 0;
}

inline size_t Task::num_weak_dependents() const {
  return _node ? _node->num_weak_dependents().load() : 0;
}

inline size_t Task::num_successors() const {
  return _node ? _node->successors().size() : 0;
}

inline void Task::_add_successor(Task task) {
  assert(_node && task._node);
  
  _node->successors().push_back(task._node);
  task._node->dependents().push_back(_node);
  
  if (_node->type() == TaskType::CONDITION) {
    task._node->num_weak_dependents().fetch_add(1, std::memory_order_relaxed);
  } else {
    task._node->num_strong_dependents().fetch_add(1, std::memory_order_relaxed);
  }
}

inline bool Task::empty() const {
  return _node == nullptr;
}

inline bool Task::operator==(const Task& rhs) const {
  return _node == rhs._node;
}

inline bool Task::operator!=(const Task& rhs) const {
  return _node != rhs._node;
}

} // namespace tf