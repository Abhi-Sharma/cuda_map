#include "bfs_direction.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
#include <algorithm>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        throw std::runtime_error(cudaGetErrorString(error));  \
    }                                                         \
} while (0)

// Top-down: one thread processes one current-frontier vertex.
__global__ void direction_top_down(
    const int* row_offsets,
    const int* col_indices,
    int* distance,
    const int* current_frontier,
    int* next_frontier,
    int frontier_size,
    int* next_count,
    int current_level
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid >= frontier_size) return;

    int u = current_frontier[tid];

    for (int i = row_offsets[u]; i < row_offsets[u + 1]; i++) {
        int v = col_indices[i];

        if (atomicCAS(&distance[v], -1, current_level + 1) == -1) {
            int pos = atomicAdd(next_count, 1);
            next_frontier[pos] = v;
        }
    }
}

// Mark all vertices in the current frontier.
__global__ void mark_frontier(
    const int* frontier,
    int frontier_size,
    int* frontier_bitmap
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (tid < frontier_size) {
        atomicExch(&frontier_bitmap[frontier[tid]], 1);
    }
}

// Bottom-up: one thread checks one unvisited vertex.
// It searches its incoming neighbours for a frontier vertex.
__global__ void direction_bottom_up(
    const int* reverse_row_offsets,
    const int* reverse_col_indices,
    int* distance,
    const int* frontier_bitmap,
    int* next_frontier,
    int num_vertices,
    int* next_count,
    int current_level
) {
    int v = blockIdx.x * blockDim.x + threadIdx.x;

    if (v >= num_vertices) return;

    if (distance[v] != -1) return;

    for (int i = reverse_row_offsets[v];
         i < reverse_row_offsets[v + 1]; i++) {

        int u = reverse_col_indices[i];

        if (frontier_bitmap[u]) {
            if (atomicCAS(&distance[v], -1, current_level + 1) == -1) {
                int pos = atomicAdd(next_count, 1);
                next_frontier[pos] = v;
            }

            // One frontier neighbour is sufficient.
            break;
        }
    }
}

std::vector<int> bfs_direction(
    const Graph& graph,
    int source,
    double* gpu_time_ms
) {
    if (source < 0 || source >= graph.num_vertices) {
        throw std::invalid_argument("Invalid BFS source");
    }

    int n = graph.num_vertices;
    int m = graph.num_edges;

    // Build reverse CSR for bottom-up traversal.
    std::vector<int> reverse_offsets(n + 1, 0);
    std::vector<int> reverse_edges(m);

    for (int u = 0; u < n; u++) {
        for (int i = graph.row_offsets[u];
             i < graph.row_offsets[u + 1]; i++) {
            int v = graph.col_indices[i];
            reverse_offsets[v + 1]++;
        }
    }

    for (int i = 1; i <= n; i++) {
        reverse_offsets[i] += reverse_offsets[i - 1];
    }

    std::vector<int> cursor = reverse_offsets;

    for (int u = 0; u < n; u++) {
        for (int i = graph.row_offsets[u];
             i < graph.row_offsets[u + 1]; i++) {
            int v = graph.col_indices[i];
            reverse_edges[cursor[v]++] = u;
        }
    }

    int *d_row = nullptr, *d_col = nullptr;
    int *d_reverse_row = nullptr, *d_reverse_col = nullptr;
    int *d_distance = nullptr;
    int *d_current = nullptr, *d_next = nullptr;
    int *d_next_count = nullptr, *d_bitmap = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col, m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_reverse_row, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_reverse_col, m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_distance, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_current, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_count, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_bitmap, n * sizeof(int)));

    CUDA_CHECK(cudaMemcpy(d_row, graph.row_offsets.data(),
        (n + 1) * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_col, graph.col_indices.data(),
        m * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_reverse_row, reverse_offsets.data(),
        (n + 1) * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_reverse_col, reverse_edges.data(),
        m * sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_distance, 0xff, n * sizeof(int)));

    int zero = 0;

    CUDA_CHECK(cudaMemcpy(d_distance + source, &zero,
        sizeof(int), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_current, &source,
        sizeof(int), cudaMemcpyHostToDevice));

    int frontier_size = 1;
    int current_level = 0;

    bool bottom_up = false;

    const int threads = 256;
    const int switch_to_bottom_up = std::max(1, n / 20);
    const int switch_to_top_down = std::max(1, n / 40);

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    while (frontier_size > 0) {

        // Switch traversal direction using frontier-size thresholds.
        if (!bottom_up && frontier_size > switch_to_bottom_up) {
            bottom_up = true;
        } else if (bottom_up && frontier_size < switch_to_top_down) {
            bottom_up = false;
        }

        CUDA_CHECK(cudaMemset(d_next_count, 0, sizeof(int)));

        if (bottom_up) {

            CUDA_CHECK(cudaMemset(d_bitmap, 0, n * sizeof(int)));

            int frontier_blocks =
                (frontier_size + threads - 1) / threads;

            mark_frontier<<<frontier_blocks, threads>>>(
                d_current, frontier_size, d_bitmap
            );

            CUDA_CHECK(cudaGetLastError());

            int blocks = (n + threads - 1) / threads;

            direction_bottom_up<<<blocks, threads>>>(
                d_reverse_row,
                d_reverse_col,
                d_distance,
                d_bitmap,
                d_next,
                n,
                d_next_count,
                current_level
            );

        } else {

            int blocks =
                (frontier_size + threads - 1) / threads;

            direction_top_down<<<blocks, threads>>>(
                d_row,
                d_col,
                d_distance,
                d_current,
                d_next,
                frontier_size,
                d_next_count,
                current_level
            );
        }

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            &frontier_size,
            d_next_count,
            sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        int* temp = d_current;
        d_current = d_next;
        d_next = temp;

        current_level++;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));

    if (gpu_time_ms != nullptr) {
        *gpu_time_ms = elapsed;
    }

    std::vector<int> result(n);

    CUDA_CHECK(cudaMemcpy(result.data(), d_distance,
        n * sizeof(int), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_row));
    CUDA_CHECK(cudaFree(d_col));
    CUDA_CHECK(cudaFree(d_reverse_row));
    CUDA_CHECK(cudaFree(d_reverse_col));
    CUDA_CHECK(cudaFree(d_distance));
    CUDA_CHECK(cudaFree(d_current));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_next_count));
    CUDA_CHECK(cudaFree(d_bitmap));

    return result;
}
