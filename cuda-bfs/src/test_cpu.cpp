
#include "../include/graph.h"
#include "bfs_cpu.h"

#include <iostream>
#include <chrono>
#include <algorithm>

int main(int argc, char* argv[]) {

    if (argc < 2) {
        std::cout << "Usage: ./test_cpu <dataset_path>\n";
        return 1;
    }

    try {
        Graph graph = load_graph(argv[1]);

        int source = 0;

        auto start = std::chrono::high_resolution_clock::now();

        std::vector<int> distance = bfs_cpu(graph, source);

        auto end = std::chrono::high_resolution_clock::now();

        double time_ms =
            std::chrono::duration<double, std::milli>(end - start).count();

        int reachable = 0;
        int max_distance = 0;

        for (int d : distance) {
            if (d != -1) {
                reachable++;
                max_distance = std::max(max_distance, d);
            }
        }

        std::cout << "\n========== CPU BFS RESULTS ==========\n";
        std::cout << "Source vertex: " << source << "\n";
        std::cout << "Total vertices: " << graph.num_vertices << "\n";
        std::cout << "Reachable vertices: " << reachable << "\n";
        std::cout << "Unreachable vertices: "
                  << graph.num_vertices - reachable << "\n";
        std::cout << "Maximum BFS distance: " << max_distance << "\n";
        std::cout << "Execution time: " << time_ms << " ms\n";

        std::cout << "\nFirst 20 BFS distances:\n";

        for (int i = 0; i < std::min(20, graph.num_vertices); i++) {
            std::cout << "Vertex " << i
                      << " -> Distance " << distance[i] << "\n";
        }

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
