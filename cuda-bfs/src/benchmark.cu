#include "../include/graph.h"
#include "bfs_cpu.h"
#include "bfs_thread.h"
#include "bfs_frontier.h"
#include "bfs_warp.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <functional>
#include <iomanip>
#include <string>

struct Result {
    std::string algorithm;
    double avg, min, max, teps;
    int mismatches;
};

int main(int argc, char* argv[]) {

    if (argc < 2) {
        std::cout << "Usage: ./benchmark <dataset_path>\n";
        return 1;
    }

    try {
        Graph graph = load_graph(argv[1]);
        int source = 0;

        std::cout << "\nLoading dataset: " << argv[1] << "\n";
        std::cout << "Vertices: " << graph.num_vertices << "\n";
        std::cout << "Edges: " << graph.num_edges << "\n";

        // CPU reference
        auto cpu_start = std::chrono::high_resolution_clock::now();
        std::vector<int> cpu_distance = bfs_cpu(graph, source);
        auto cpu_end = std::chrono::high_resolution_clock::now();

        double cpu_ms =
            std::chrono::duration<double, std::milli>(
                cpu_end - cpu_start).count();

        // Count reachable vertices and traversed edges
        long long traversed_edges = 0;
        int reachable_vertices = 0;

        for (int u = 0; u < graph.num_vertices; u++) {
            if (cpu_distance[u] != -1) {
                reachable_vertices++;
                traversed_edges +=
                    graph.row_offsets[u + 1] - graph.row_offsets[u];
            }
        }

        using BFSFunction =
            std::function<std::vector<int>(const Graph&, int, double*)>;

        std::vector<std::pair<std::string, BFSFunction>> algorithms = {
            {"Thread-per-vertex", bfs_thread},
            {"Frontier-queue", bfs_frontier},
            {"Warp-centric", bfs_warp}
        };

        std::vector<Result> results;

        const int WARMUP = 1;
        const int RUNS = 10;

        for (auto& algorithm : algorithms) {

            std::cout << "\nTesting: " << algorithm.first << "\n";

            // Warm-up
            for (int i = 0; i < WARMUP; i++) {
                double warmup_time = 0;
                algorithm.second(graph, source, &warmup_time);
            }

            std::vector<double> times;
            int mismatches = 0;

            for (int i = 0; i < RUNS; i++) {

                double gpu_ms = 0;

                std::vector<int> gpu_distance =
                    algorithm.second(graph, source, &gpu_ms);

                times.push_back(gpu_ms);

                if (i == 0) {
                    for (int v = 0; v < graph.num_vertices; v++) {
                        if (cpu_distance[v] != gpu_distance[v]) {
                            mismatches++;
                        }
                    }
                }

                std::cout << "Run " << i + 1
                          << ": " << gpu_ms << " ms\n";
            }

            double avg = 0;
            for (double t : times) avg += t;
            avg /= RUNS;

            double min_time =
                *std::min_element(times.begin(), times.end());

            double max_time =
                *std::max_element(times.begin(), times.end());

            double teps =
                avg > 0 ? traversed_edges / (avg / 1000.0) : 0;

            results.push_back({
                algorithm.first,
                avg,
                min_time,
                max_time,
                teps,
                mismatches
            });

            std::cout << "Average: " << avg << " ms\n";
            std::cout << "Correctness: "
                      << (mismatches == 0 ? "PASSED" : "FAILED")
                      << "\n";
        }

        // Display final comparison
        std::cout << "\n========== FINAL BENCHMARK ==========\n";
        std::cout << std::fixed << std::setprecision(3);

        for (const auto& r : results) {
            std::cout << "\n" << r.algorithm
                      << "\nAverage GPU time: " << r.avg << " ms"
                      << "\nMin GPU time: " << r.min << " ms"
                      << "\nMax GPU time: " << r.max << " ms"
                      << "\nTEPS: " << std::scientific << r.teps
                      << std::fixed
                      << "\nMismatches: " << r.mismatches
                      << "\n";
        }

        std::cout << "\nCPU time: " << cpu_ms << " ms\n";
        std::cout << "Reachable vertices: " << reachable_vertices << "\n";
        std::cout << "Traversed edges: " << traversed_edges << "\n";

        // Save CSV
        std::string csv_path = "results/benchmark_results.csv";
        std::ifstream check(csv_path);
        bool write_header = !check.good();
        check.close();

        std::ofstream csv(csv_path, std::ios::app);

        if (write_header) {
            csv << "dataset,algorithm,vertices,edges,reachable_vertices,"
                   "traversed_edges,cpu_ms,avg_gpu_ms,min_gpu_ms,max_gpu_ms,"
                   "TEPS,mismatches\n";
        }

        for (const auto& r : results) {
            csv << argv[1] << ","
                << r.algorithm << ","
                << graph.num_vertices << ","
                << graph.num_edges << ","
                << reachable_vertices << ","
                << traversed_edges << ","
                << cpu_ms << ","
                << r.avg << ","
                << r.min << ","
                << r.max << ","
                << r.teps << ","
                << r.mismatches << "\n";
        }

        csv.close();

        std::cout << "\nCSV saved: " << csv_path << "\n";

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }

    return 0;
}
