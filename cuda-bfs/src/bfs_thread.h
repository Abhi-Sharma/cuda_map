
#ifndef BFS_THREAD_H
#define BFS_THREAD_H

#include "../include/graph.h"
#include <vector>

std::vector<int> bfs_thread(
    const Graph& graph,
    int source,
    double* gpu_time_ms = nullptr
);

#endif
