
#ifndef GRAPH_H
#define GRAPH_H

#include <vector>
#include <string>

struct Graph {
    int num_vertices;
    int num_edges;

    std::vector<int> row_offsets;
    std::vector<int> col_indices;
};

// Load SNAP edge-list dataset into CSR format
Graph load_graph(const std::string& filename);

#endif
