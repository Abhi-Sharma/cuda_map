
#include "bfs_frontier.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        throw std::runtime_error(cudaGetErrorString(error));  \
    }                                                         \
} while (0)

// One CUDA thread processes one vertex from the current frontier.
__global__ void bfs_frontier_kernel(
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

        // Atomically claim an unvisited neighbour.
        if (atomicCAS(&distance[v], -1, current_level + 1) == -1) {

            // Append newly discovered vertex to next frontier.
            int position = atomicAdd(next_count, 1);
            next_frontier[position] = v;
        }
    }
}

std::vector<int> bfs_frontier(
    const Graph& graph,
    int source,
    double* gpu_time_ms
) {
    if (source < 0 || source >= graph.num_vertices) {
        throw std::invalid_argument("Invalid BFS source");
    }

    int n = graph.num_vertices;
    int m = graph.num_edges;

    int *d_row_offsets = nullptr;
    int *d_col_indices = nullptr;
    int *d_distance = nullptr;
    int *d_current = nullptr;
    int *d_next = nullptr;
    int *d_next_count = nullptr;

    CUDA_CHECK(cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_indices, m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_distance, n * sizeof(int)));

    CUDA_CHECK(cudaMalloc(&d_current, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_next_count, sizeof(int)));

    // Copy graph to GPU.
    CUDA_CHECK(cudaMemcpy(
        d_row_offsets, graph.row_offsets.data(),
        (n + 1) * sizeof(int), cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_col_indices, graph.col_indices.data(),
        m * sizeof(int), cudaMemcpyHostToDevice
    ));

    // Initialize distances.
    CUDA_CHECK(cudaMemset(d_distance, 0xff, n * sizeof(int)));

    int zero = 0;
    int one = 1;

    CUDA_CHECK(cudaMemcpy(
        d_distance + source, &zero,
        sizeof(int), cudaMemcpyHostToDevice
    ));

    // Initial frontier contains only the source.
    CUDA_CHECK(cudaMemcpy(
        d_current, &source,
        sizeof(int), cudaMemcpyHostToDevice
    ));

    int frontier_size = 1;
    int current_level = 0;

    const int threads = 256;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    while (frontier_size > 0) {

        // Reset next frontier counter.
        CUDA_CHECK(cudaMemset(d_next_count, 0, sizeof(int)));

        int blocks = (frontier_size + threads - 1) / threads;

        bfs_frontier_kernel<<<blocks, threads>>>(
            d_row_offsets,
            d_col_indices,
            d_distance,
            d_current,
            d_next,
            frontier_size,
            d_next_count,
            current_level
        );

        CUDA_CHECK(cudaGetLastError());

        // Retrieve the number of discovered vertices.
        CUDA_CHECK(cudaMemcpy(
            &frontier_size,
            d_next_count,
            sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        // Swap current and next frontier buffers.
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

    std::vector<int> distance(n);

    CUDA_CHECK(cudaMemcpy(
        distance.data(), d_distance,
        n * sizeof(int), cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_row_offsets));
    CUDA_CHECK(cudaFree(d_col_indices));
    CUDA_CHECK(cudaFree(d_distance));
    CUDA_CHECK(cudaFree(d_current));
    CUDA_CHECK(cudaFree(d_next));
    CUDA_CHECK(cudaFree(d_next_count));

    return distance;
}
