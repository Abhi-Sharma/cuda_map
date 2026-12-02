
#include "bfs_warp.h"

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

#define WARP_SIZE 32

// One warp processes one vertex from the frontier.
__global__ void bfs_warp_kernel(
    const int* row_offsets,
    const int* col_indices,
    int* distance,
    const int* current_frontier,
    int* next_frontier,
    int frontier_size,
    int* next_count,
    int current_level
) {
    int lane = threadIdx.x % WARP_SIZE;

    int warp_id =
        blockIdx.x * (blockDim.x / WARP_SIZE)
        + threadIdx.x / WARP_SIZE;

    if (warp_id >= frontier_size) return;

    // All 32 lanes cooperate on the same vertex.
    int u = current_frontier[warp_id];

    int start = row_offsets[u];
    int end = row_offsets[u + 1];

    // Each lane processes different neighbours.
    for (int i = start + lane; i < end; i += WARP_SIZE) {

        int v = col_indices[i];

        if (atomicCAS(&distance[v], -1, current_level + 1) == -1) {

            int position = atomicAdd(next_count, 1);
            next_frontier[position] = v;
        }
    }
}

std::vector<int> bfs_warp(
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

    CUDA_CHECK(cudaMemcpy(
        d_distance + source, &zero,
        sizeof(int), cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_current, &source,
        sizeof(int), cudaMemcpyHostToDevice
    ));

    int frontier_size = 1;
    int current_level = 0;

    const int threads = 256;
    const int warps_per_block = threads / WARP_SIZE;

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    while (frontier_size > 0) {

        CUDA_CHECK(cudaMemset(d_next_count, 0, sizeof(int)));

        int blocks =
            (frontier_size + warps_per_block - 1)
            / warps_per_block;

        bfs_warp_kernel<<<blocks, threads>>>(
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
