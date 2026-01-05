#pragma once

#include "declarations.hpp"
#include <string>

namespace tf {

// Forward declaration
class Node;

/**
 * @class Task
 * @brief Representa una tarea en el grafo (handle ligero a un Node).
 */
class Task {
  
  friend class Taskflow;
  friend class Executor;
  friend class Subflow;
  
public:

  Task() = default;
  Task(const Task&) = default;
  Task(Task&&) = default;
  Task& operator=(const Task&) = default;
  Task& operator=(Task&&) = default;
  
  template <typename... Ts>
  Task& precede(Ts&&... tasks);
  
  template <typename... Ts>
  Task& succeed(Ts&&... tasks);
  
  Task& name(const std::string& n);
  const std::string& name() const;
  
  size_t num_strong_dependents() const;
  size_t num_weak_dependents() const;
  size_t num_successors() const;
  
  bool empty() const;
  bool operator==(const Task& rhs) const;
  bool operator!=(const Task& rhs) const;

private:
  
  explicit Task(Node* node) : _node(node) {}
  
  void _add_successor(Task task);
  
  Node* _node{nullptr};
};

} // namespace tf