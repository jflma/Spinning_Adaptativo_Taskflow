# Spinning Adaptativo en Work-Stealing de Taskflow: Un Enfoque Dinámico para la Optimización de MAX_STEALS

Este proyecto implementa una mejora en el planificador (scheduler) de la librería **Taskflow**, introduciendo un mecanismo de **spinning adaptativo**.

## 📌 El Problema

Los algoritmos de *work-stealing* (robo de trabajo) utilizan un parámetro llamado `MAX_STEALS` para decidir cuántas veces un hilo intenta robar trabajo antes de dormirse. 
- **Enfoque actual (Estático):** Taskflow usa un valor fijo (`MAX_STEALS=10`). 
- **Desventaja:** Esto es ineficiente en cargas de trabajo irregulares. Si el valor es muy alto, se desperdicia CPU haciendo "spinning" inútil; si es muy bajo, los hilos se duermen demasiado pronto, aumentando la latencia.

## 🚀 La Solución: Spinning Adaptivo

Hemos modificado el núcleo de Taskflow (`executor.hpp`) para que `MAX_STEALS` se ajuste **dinámicamente** en tiempo de ejecución basándose en la tasa de éxito de los robos recientes. Si hay mucho trabajo disponible, los hilos buscan agresivamente; si no, reducen su actividad para ahorrar energía y ciclos de CPU.

## 🛠️ Instrucciones de Uso

Simplemente clona el repositorio. La librería es *header-only*, por lo que no necesitas instalar nada más que un compilador C++ moderno.

### Ejemplo: `simple.cpp`

Este es un ejemplo básico de cómo definir y ejecutar tareas dependientes.

```cpp
#include <taskflow/taskflow.hpp>
#include <iostream>

int main() {
  
  tf::Executor executor;
  tf::Taskflow taskflow;

  auto [A, B, C, D] = taskflow.emplace(
    [] () { std::cout << "TaskA\n"; },
    [] () { std::cout << "TaskB\n"; },
    [] () { std::cout << "TaskC\n"; },
    [] () { std::cout << "TaskD\n"; }
  );

  A.precede(B, C);  // A se ejecuta antes que B y C
  D.succeed(B, C);  // D se ejecuta después de B y C

  executor.run(taskflow).wait();

  return 0;
}
```

### 💻 Compilación y Ejecución

Para compilar el ejemplo usando `g++` (requiere soporte C++17):

```bash
g++ -std=c++17 -O2 -I. -lpthread simple.cpp -o simple
./simple
```

> **Nota:** La bandera `-I.` es importante para incluir los headers de la carpeta `taskflow` ubicada en la raíz.

## 📊 Benchmarks

El repositorio incluye una suite de benchmarks en la carpeta `benchmarks/` diseñados para medir la eficiencia (intentos de robo por tarea) y demostrar las ventajas del enfoque adaptativo frente al estático.
