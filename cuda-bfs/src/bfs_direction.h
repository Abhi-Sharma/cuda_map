#ifndef BFS_DIRECTION_H
#define BFS_DIRECTION_H

#include "../include/graph.h"
#include <vector>

std::vector<int> bfs_direction(
    const Graph& graph,
    int source,
    double* gpu_time_ms = nullptr
);

#endif
