
#ifndef BFS_FRONTIER_H
#define BFS_FRONTIER_H

#include "../include/graph.h"
#include <vector>

std::vector<int> bfs_frontier(
    const Graph& graph,
    int source,
    double* gpu_time_ms = nullptr
);

#endif
