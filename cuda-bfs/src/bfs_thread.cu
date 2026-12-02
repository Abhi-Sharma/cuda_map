
#include "bfs_thread.h"

#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call)                                      \
do {                                                          \
    cudaError_t error = call;                                 \
    if (error != cudaSuccess) {                               \
        throw std::runtime_error(cudaGetErrorString(error));  \
    }                                                         \
} while (0)

// One CUDA thread is assigned to each vertex.
__global__ void bfs_thread_kernel(
    int num_vertices,
    const int* row_offsets,
    const int* col_indices,
    int* distance,
    int current_level,
    int* changed
) {
    int u = blockIdx.x * blockDim.x + threadIdx.x;

    if (u >= num_vertices) return;

    // Only vertices in the current BFS level explore neighbours.
    if (distance[u] == current_level) {

        int start = row_offsets[u];
        int end = row_offsets[u + 1];

        for (int i = start; i < end; i++) {

            int v = col_indices[i];

            // Discover the vertex only if it is still unvisited.
            if (atomicCAS(&distance[v], -1, current_level + 1) == -1) {
                atomicExch(changed, 1);
            }
        }
    }
}

std::vector<int> bfs_thread(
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
    int *d_changed = nullptr;

    // Allocate GPU memory.
    CUDA_CHECK(cudaMalloc(&d_row_offsets, (n + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_col_indices, m * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_distance, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_changed, sizeof(int)));

    // Transfer graph data to GPU.
    CUDA_CHECK(cudaMemcpy(
        d_row_offsets,
        graph.row_offsets.data(),
        (n + 1) * sizeof(int),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_col_indices,
        graph.col_indices.data(),
        m * sizeof(int),
        cudaMemcpyHostToDevice
    ));

    // Initialize all distances to -1 (unvisited).
    CUDA_CHECK(cudaMemset(d_distance, 0xff, n * sizeof(int)));

    int initial_distance = 0;

    CUDA_CHECK(cudaMemcpy(
        d_distance + source,
        &initial_distance,
        sizeof(int),
        cudaMemcpyHostToDevice
    ));

    const int threads = 256;
    const int blocks = (n + threads - 1) / threads;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    int current_level = 0;
    int changed = 1;

    while (changed) {

        changed = 0;

        CUDA_CHECK(cudaMemcpy(
            d_changed,
            &changed,
            sizeof(int),
            cudaMemcpyHostToDevice
        ));

        bfs_thread_kernel<<<blocks, threads>>>(
            n,
            d_row_offsets,
            d_col_indices,
            d_distance,
            current_level,
            d_changed
        );

        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaMemcpy(
            &changed,
            d_changed,
            sizeof(int),
            cudaMemcpyDeviceToHost
        ));

        current_level++;
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, start, stop));

    if (gpu_time_ms != nullptr) {
        *gpu_time_ms = elapsed;
    }

    // Copy final BFS distances back to CPU.
    std::vector<int> distance(n);

    CUDA_CHECK(cudaMemcpy(
        distance.data(),
        d_distance,
        n * sizeof(int),
        cudaMemcpyDeviceToHost
    ));

    // Cleanup.
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_row_offsets));
    CUDA_CHECK(cudaFree(d_col_indices));
    CUDA_CHECK(cudaFree(d_distance));
    CUDA_CHECK(cudaFree(d_changed));

    return distance;
}
