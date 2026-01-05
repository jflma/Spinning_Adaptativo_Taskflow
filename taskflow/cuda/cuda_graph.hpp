#pragma once

#ifdef TF_ENABLE_CUDA

#include "cuda_device.hpp"
#include "cuda_stream.hpp"
#include <cuda_runtime.h>
#include <vector>
#include <variant>
#include <memory>
#include <iostream>

namespace tf {

// Forward declarations
class cudaNode;
class cudaGraph;
class cudaGraphExec;

/**
 * @brief RAII wrapper for cudaNode (handle ligero)
 */
class cudaTask {
public:
  cudaTask() = default;
  cudaTask(cudaNode* node) : _node(node) {}
  
  template <typename... Nodes>
  cudaTask& precede(Nodes&&... nodes);
  
  template <typename... Nodes>
  cudaTask& succeed(Nodes&&... nodes);
  
  cudaTask& name(const std::string& n);
  const std::string& name() const;
  
  cudaNode* _node{nullptr};
};

/**
 * @class cudaNode
 * @brief Nodo interno en un grafo CUDA
 */
class cudaNode {
  friend class cudaGraph;
  friend class cudaGraphExec;
  friend class cudaTask;
  
public:
  cudaNode() = default;
  explicit cudaNode(cudaGraph* graph) : _graph(graph) {}
  
  cudaNode& name(const std::string& n) {
    _name = n;
    return *this;
  }
  
  const std::string& name() const { return _name; }
  cudaGraphNode_t native_handle() const { return _native_handle; }
  
private:
  void _add_successor(cudaNode* node);
  
  cudaGraph* _graph{nullptr};
  cudaGraphNode_t _native_handle{nullptr};
  std::string _name;
  std::vector<cudaNode*> _successors;
  std::vector<cudaNode*> _dependents;
};

/**
 * @class cudaGraph
 * @brief Grafo de operaciones CUDA
 */
class cudaGraph {
  friend class cudaGraphExec;
  friend class cudaNode;
  
public:
  cudaGraph() {
    TF_CHECK_CUDA(
      cudaGraphCreate(&_native_handle, 0),
      "cudaGraphCreate"
    );
  }
  
  ~cudaGraph() {
    if (_native_handle) {
      cudaGraphDestroy(_native_handle);
    }
    for (auto node : _nodes) {
      delete node;
    }
  }
  
  cudaGraph(cudaGraph&& other) noexcept
    : _native_handle(other._native_handle)
    , _nodes(std::move(other._nodes)) {
    other._native_handle = nullptr;
  }
  
  cudaGraph& operator=(cudaGraph&& other) noexcept {
    if (this != &other) {
      if (_native_handle) {
        cudaGraphDestroy(_native_handle);
      }
      for (auto node : _nodes) {
        delete node;
      }
      _native_handle = other._native_handle;
      _nodes = std::move(other._nodes);
      other._native_handle = nullptr;
    }
    return *this;
  }
  
  cudaGraph(const cudaGraph&) = delete;
  cudaGraph& operator=(const cudaGraph&) = delete;
  
  template <typename T>
  cudaTask copy(T* dst, const T* src, size_t count);
  
  template <typename F, typename... Args>
  cudaTask kernel(dim3 grid, dim3 block, size_t shm, F kernel_func, Args&&... args);
  
  cudaTask memset(void* ptr, int value, size_t count);
  cudaTask empty_node();
  
  cudaGraph_t native_handle() const { return _native_handle; }
  size_t size() const { return _nodes.size(); }
  
  void dump(std::ostream& os) const;

private:
  cudaGraph_t _native_handle{nullptr};
  std::vector<cudaNode*> _nodes;
  
  cudaNode* _emplace_node();
};

/**
 * @class cudaGraphExec
 * @brief Instancia ejecutable de un cudaGraph
 */
class cudaGraphExec {
  friend class cudaStream;
  
public:
  cudaGraphExec() = default;
  
  explicit cudaGraphExec(cudaGraph& graph) {
    instantiate(graph);
  }
  
  ~cudaGraphExec() {
    if (_native_handle) {
      cudaGraphExecDestroy(_native_handle);
    }
  }
  
  cudaGraphExec(cudaGraphExec&& other) noexcept
    : _native_handle(other._native_handle) {
    other._native_handle = nullptr;
  }
  
  cudaGraphExec& operator=(cudaGraphExec&& other) noexcept {
    if (this != &other) {
      if (_native_handle) {
        cudaGraphExecDestroy(_native_handle);
      }
      _native_handle = other._native_handle;
      other._native_handle = nullptr;
    }
    return *this;
  }
  
  cudaGraphExec(const cudaGraphExec&) = delete;
  cudaGraphExec& operator=(const cudaGraphExec&) = delete;
  
  void instantiate(cudaGraph& graph) {
    if (_native_handle) {
      cudaGraphExecDestroy(_native_handle);
    }
    
    TF_CHECK_CUDA(
      cudaGraphInstantiate(&_native_handle, graph.native_handle(), 
                          nullptr, nullptr, 0),
      "cudaGraphInstantiate"
    );
  }
  
  void launch(cudaStream_t stream = 0) {
    TF_CHECK_CUDA(
      cudaGraphLaunch(_native_handle, stream),
      "cudaGraphLaunch"
    );
  }
  
  // Update methods for modifying graph parameters without recreating
  template <typename T>
  void copy(cudaTask& node, T* dst, const T* src, size_t count);
  
  template <typename F, typename... Args>
  void kernel(cudaTask& node, dim3 grid, dim3 block, size_t shm, 
              F kernel_func, Args&&... args);
  
  cudaGraphExec_t native_handle() const { return _native_handle; }

private:
  cudaGraphExec_t _native_handle{nullptr};
};


// Implementations


inline void cudaNode::_add_successor(cudaNode* node) {
  _successors.push_back(node);
  node->_dependents.push_back(this);
  
  // Add dependency to native CUDA graph
  if (_native_handle && node->_native_handle && _graph) {
    TF_CHECK_CUDA(
      cudaGraphAddDependencies(_graph->native_handle(),
                               &_native_handle, &node->_native_handle, 
                               nullptr, 1),  // edgeData is nullptr for CUDA 13.1+
      "cudaGraphAddDependencies"
    );
  }
}

template <typename... Nodes>
cudaTask& cudaTask::precede(Nodes&&... nodes) {
  if (_node) {
    ((_node->_add_successor(nodes._node)), ...);
  }
  return *this;
}

template <typename... Nodes>
cudaTask& cudaTask::succeed(Nodes&&... nodes) {
  if (_node) {
    ((nodes._node->_add_successor(_node)), ...);
  }
  return *this;
}

inline cudaTask& cudaTask::name(const std::string& n) {
  if (_node) {
    _node->_name = n;
  }
  return *this;
}

inline const std::string& cudaTask::name() const {
  static const std::string empty;
  return _node ? _node->_name : empty;
}

inline cudaNode* cudaGraph::_emplace_node() {
  auto node = new cudaNode(this);
  _nodes.push_back(node);
  return node;
}

template <typename T>
cudaTask cudaGraph::copy(T* dst, const T* src, size_t count) {
  auto node = _emplace_node();
  
  cudaMemcpy3DParms params = {0};
  params.srcPtr = make_cudaPitchedPtr(const_cast<T*>(src), 
                                      count * sizeof(T), count, 1);
  params.dstPtr = make_cudaPitchedPtr(dst, count * sizeof(T), count, 1);
  params.extent = make_cudaExtent(count * sizeof(T), 1, 1);
  params.kind = cudaMemcpyDefault;
  
  TF_CHECK_CUDA(
    cudaGraphAddMemcpyNode(&node->_native_handle, _native_handle,
                          nullptr, 0, &params),
    "cudaGraphAddMemcpyNode"
  );
  
  return cudaTask(node);
}

template <typename F, typename... Args>
cudaTask cudaGraph::kernel(dim3 grid, dim3 block, size_t shm, 
                          F kernel_func, Args&&... args) {
  auto node = _emplace_node();
  
  cudaKernelNodeParams params = {0};
  params.func = (void*)kernel_func;
  params.gridDim = grid;
  params.blockDim = block;
  params.sharedMemBytes = shm;
  
  void* kernel_args[] = { (void*)&args... };
  params.kernelParams = kernel_args;
  
  TF_CHECK_CUDA(
    cudaGraphAddKernelNode(&node->_native_handle, _native_handle,
                          nullptr, 0, &params),
    "cudaGraphAddKernelNode"
  );
  
  return cudaTask(node);
}

inline cudaTask cudaGraph::memset(void* ptr, int value, size_t count) {
  auto node = _emplace_node();
  
  cudaMemsetParams params = {0};
  params.dst = ptr;
  params.value = value;
  params.pitch = 0;
  params.elementSize = 1;
  params.width = count;
  params.height = 1;
  
  TF_CHECK_CUDA(
    cudaGraphAddMemsetNode(&node->_native_handle, _native_handle,
                          nullptr, 0, &params),
    "cudaGraphAddMemsetNode"
  );
  
  return cudaTask(node);
}

inline cudaTask cudaGraph::empty_node() {
  auto node = _emplace_node();
  
  TF_CHECK_CUDA(
    cudaGraphAddEmptyNode(&node->_native_handle, _native_handle,
                         nullptr, 0),
    "cudaGraphAddEmptyNode"
  );
  
  return cudaTask(node);
}

inline void cudaGraph::dump(std::ostream& os) const {
  os << "digraph cudaGraph {\n";
  
  for (size_t i = 0; i < _nodes.size(); ++i) {
    auto node = _nodes[i];
    os << "  \"" << node << "\" [label=\"";
    
    if (!node->name().empty()) {
      os << node->name();
    } else {
      os << "cuda_node_" << i;
    }
    
    os << "\"];\n";
  }
  
  for (auto node : _nodes) {
    for (auto succ : node->_successors) {
      os << "  \"" << node << "\" -> \"" << succ << "\";\n";
    }
  }
  
  os << "}\n";
}

template <typename GraphExec>
cudaStream& cudaStream::run(GraphExec& exec) {
  exec.launch(_stream);
  return *this;
}


// cudaGraphExec update implementations


template <typename T>
void cudaGraphExec::copy(cudaTask& node, T* dst, const T* src, size_t count) {
  if (!node._node) return;
  
  cudaMemcpy3DParms params = {0};
  params.srcPtr = make_cudaPitchedPtr(const_cast<T*>(src),
                                      count * sizeof(T), count, 1);
  params.dstPtr = make_cudaPitchedPtr(dst, count * sizeof(T), count, 1);
  params.extent = make_cudaExtent(count * sizeof(T), 1, 1);
  params.kind = cudaMemcpyDefault;
  
  TF_CHECK_CUDA(
    cudaGraphExecMemcpyNodeSetParams(_native_handle, 
                                     node._node->native_handle(), &params),
    "cudaGraphExecMemcpyNodeSetParams"
  );
}

template <typename F, typename... Args>
void cudaGraphExec::kernel(cudaTask& node, dim3 grid, dim3 block, size_t shm,
                          F kernel_func, Args&&... args) {
  if (!node._node) return;
  
  cudaKernelNodeParams params = {0};
  params.func = (void*)kernel_func;
  params.gridDim = grid;
  params.blockDim = block;
  params.sharedMemBytes = shm;
  
  void* kernel_args[] = { (void*)&args... };
  params.kernelParams = kernel_args;
  
  TF_CHECK_CUDA(
    cudaGraphExecKernelNodeSetParams(_native_handle,
                                     node._node->native_handle(), &params),
    "cudaGraphExecKernelNodeSetParams"
  );
}

} // namespace tf

#endif // TF_ENABLE_CUDA