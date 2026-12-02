
#include "../include/graph.h"

#include <iostream>
#include <algorithm>

int main(int argc, char* argv[]) {

    if (argc < 2) {
        std::cout << "Usage: ./test_graph <dataset_path>\n";
        return 1;
    }

    try {

        Graph graph = load_graph(argv[1]);

        std::cout << "\nFirst 10 vertices:\n";

        for (int v = 0; v < std::min(10, graph.num_vertices); v++) {

            int start = graph.row_offsets[v];
            int end = graph.row_offsets[v + 1];

            std::cout << "Vertex " << v
                      << " | Degree: " << end - start
                      << " | Neighbours: ";

            for (int i = start; i < std::min(end, start + 10); i++) {
                std::cout << graph.col_indices[i] << " ";
            }

            std::cout << "\n";
        }

        std::cout << "\nCSR validation: ";

        if (graph.row_offsets.front() == 0 &&
            graph.row_offsets.back() == graph.num_edges) {
            std::cout << "PASSED\n";
        } else {
            std::cout << "FAILED\n";
        }

    }
    catch (const std::exception& e) {

        std::cerr << e.what() << "\n";
        return 1;
    }

    return 0;
}
