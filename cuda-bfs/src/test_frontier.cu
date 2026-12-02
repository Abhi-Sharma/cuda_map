
#include "../include/graph.h"
#include "bfs_cpu.h"
#include "bfs_frontier.h"

#include <iostream>
#include <chrono>
#include <vector>

int main(int argc, char* argv[]) {

    if (argc < 2) {
        std::cout << "Usage: ./test_frontier <dataset_path>\n";
        return 1;
    }

    try {
        Graph graph = load_graph(argv[1]);

        int source = 0;

        auto cpu_start = std::chrono::high_resolution_clock::now();
        std::vector<int> cpu_distance = bfs_cpu(graph, source);
        auto cpu_end = std::chrono::high_resolution_clock::now();

        double cpu_ms =
            std::chrono::duration<double, std::milli>(
                cpu_end - cpu_start
            ).count();

        double gpu_ms = 0.0;

        std::vector<int> gpu_distance =
            bfs_frontier(graph, source, &gpu_ms);

        int mismatches = 0;

        for (int i = 0; i < graph.num_vertices; i++) {
            if (cpu_distance[i] != gpu_distance[i]) {
                mismatches++;

                if (mismatches <= 10) {
                    std::cout << "Mismatch at vertex " << i
                              << " | CPU: " << cpu_distance[i]
                              << " | GPU: " << gpu_distance[i] << "\n";
                }
            }
        }

        std::cout << "\n========== FRONTIER-QUEUE BFS RESULTS ==========\n";
        std::cout << "Vertices: " << graph.num_vertices << "\n";
        std::cout << "Edges: " << graph.num_edges << "\n";
        std::cout << "Source: " << source << "\n";
        std::cout << "CPU time: " << cpu_ms << " ms\n";
        std::cout << "GPU time: " << gpu_ms << " ms\n";
        std::cout << "Mismatches: " << mismatches << "\n";

        std::cout << "Correctness: "
                  << (mismatches == 0 ? "PASSED" : "FAILED")
                  << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
