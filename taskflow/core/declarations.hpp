#pragma once

#include <functional>
#include <vector>
#include <memory>
#include <future>
#include <atomic>
#include <optional>
#include <variant>

namespace tf {

// Forward declarations
class Executor;
class Taskflow;
class Task;
class Node;
class Graph;
class Topology;
class Subflow;
class Worker;

#ifdef TF_ENABLE_CUDA
class cudaFlow;
class cudaFlowCapturer;
class cudaTask;
class cudaGraph;
class cudaStream;
#endif

// Type aliases
using TaskHandle = Task;
using TaskParams = std::tuple<>;

// Enums para tipos de nodos (según paper, Sección 4)
enum class TaskType : int {
  STATIC = 0,      // Static task (Sección 4.1)
  DYNAMIC,         // Dynamic task/Subflow (Sección 4.2)
  MODULE,          // Module/Composed task (Sección 4.3)
  CONDITION,       // Condition task (Sección 4.4)
  CUDAFLOW,        // cudaFlow task (Sección 4.5)
  CUDAFLOW_CAPTURER
};

// Callable types
template <typename C>
using static_task_t = std::function<void()>;

template <typename C>
using dynamic_task_t = std::function<void(Subflow&)>;

template <typename C>
using condition_task_t = std::function<int()>;

#ifdef TF_ENABLE_CUDA
template <typename C>
using cudaflow_task_t = std::function<void(cudaFlow&)>;

template <typename C>
using cudaflow_capturer_task_t = std::function<void(cudaFlowCapturer&)>;
#endif

} // namespace tf