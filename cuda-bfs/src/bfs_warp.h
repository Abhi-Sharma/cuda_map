
#ifndef BFS_WARP_H
#define BFS_WARP_H

#include "../include/graph.h"
#include <vector>

std::vector<int> bfs_warp(
    const Graph& graph,
    int source,
    double* gpu_time_ms = nullptr
);

#endif
