#include "bfs_cpu.h"
#include <queue>
#include <stdexcept>

std::vector<int> bfs_cpu(const Graph& graph, int source) {

    if (source < 0 || source >= graph.num_vertices) {
        throw std::invalid_argument("Invalid BFS source vertex");
    }

    std::vector<int> distance(graph.num_vertices, -1);
    std::queue<int> q;

    distance[source] = 0;
    q.push(source);

    while (!q.empty()) {
        int u = q.front();
        q.pop();

        for (int i = graph.row_offsets[u];
             i < graph.row_offsets[u + 1]; i++) {

            int v = graph.col_indices[i];

            if (distance[v] == -1) {
                distance[v] = distance[u] + 1;
                q.push(v);
            }
        }
    }

    return distance;
}
