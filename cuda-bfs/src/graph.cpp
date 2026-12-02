
#include "../include/graph.h"

#include <iostream>
#include <fstream>
#include <sstream>
#include <algorithm>
#include <utility>
#include <unordered_map>
#include <stdexcept>

Graph load_graph(const std::string& filename) {

    std::ifstream file(filename);

    if (!file.is_open()) {
        throw std::runtime_error("Cannot open dataset: " + filename);
    }

    std::vector<std::pair<int, int>> edges;
    std::vector<int> original_ids;

    int u, v;
    std::string line;

    // Read edge list
    while (std::getline(file, line)) {

        if (line.empty() || line[0] == '#')
            continue;

        std::istringstream iss(line);

        if (!(iss >> u >> v))
            continue;

        if (u < 0 || v < 0)
            throw std::runtime_error("Negative vertex ID");

        edges.push_back({u, v});

        original_ids.push_back(u);
        original_ids.push_back(v);
    }

    file.close();

    // Sort and identify unique original vertex IDs
    std::sort(original_ids.begin(), original_ids.end());

    original_ids.erase(
        std::unique(original_ids.begin(), original_ids.end()),
        original_ids.end()
    );

    // Create compact vertex mapping
    std::unordered_map<int, int> vertex_map;

    for (int i = 0; i < (int)original_ids.size(); i++) {
        vertex_map[original_ids[i]] = i;
    }

    // Remap original edges
    for (auto& edge : edges) {

        edge.first = vertex_map.at(edge.first);
        edge.second = vertex_map.at(edge.second);
    }

    // Remove duplicate directed edges
    std::sort(edges.begin(), edges.end());

    edges.erase(
        std::unique(edges.begin(), edges.end()),
        edges.end()
    );

    Graph graph;

    graph.num_vertices = (int)original_ids.size();
    graph.num_edges = (int)edges.size();

    // Allocate CSR arrays
    graph.row_offsets.assign(graph.num_vertices + 1, 0);

    graph.col_indices.resize(graph.num_edges);

    // Calculate degrees
    for (const auto& edge : edges) {
        graph.row_offsets[edge.first + 1]++;
    }

    // Prefix sum
    for (int i = 0; i < graph.num_vertices; i++) {
        graph.row_offsets[i + 1] += graph.row_offsets[i];
    }

    // Fill adjacency list
    std::vector<int> cursor = graph.row_offsets;

    for (const auto& edge : edges) {

        int src = edge.first;
        int dst = edge.second;

        graph.col_indices[cursor[src]++] = dst;
    }

    std::cout << "\n========== GRAPH LOADED ==========\n";

    std::cout << "Dataset: " << filename << "\n";
    std::cout << "Unique vertices: " << graph.num_vertices << "\n";
    std::cout << "Directed edges: " << graph.num_edges << "\n";

    return graph;
}
