#pragma once

#include "csr_graph.h"
#include "../core/include/ml_queue.cuh"

// Queue host API takes int bytes; INT_MAX avoids 2 GiB float overflow.
#define GPU_MEMORY INT_MAX

//------------------------------------------------------//
// Controlled single-GPU HPDC ablation & diagnostic flags
// (All diagnostic flags default to false so timing builds have zero overhead.)
//------------------------------------------------------//

#ifndef WORK_COUNT
#define WORK_COUNT false
#endif

#ifndef WORK_CLOCK
#define WORK_CLOCK false
#endif

// Explicit switch replacing L3's implicit last_processed dedup:
// When true, skips popping/expanding entries whose queued dist > current node_data[u].
#ifndef ENABLE_STALE_FILTER
#define ENABLE_STALE_FILTER false
#endif

// Optional worker micro-variants (isolated from hierarchy ablations)
#ifndef L0_DIRECT_SMALL
#define L0_DIRECT_SMALL false
#endif

#ifndef L0_SOURCE_SNAPSHOT
#define L0_SOURCE_SNAPSHOT false
#endif

// Unified single-kernel persistent launch:
// Merges Manager Block (blockIdx.x == 0) and Worker Blocks (blockIdx.x >= 1)
// into a single CUDA kernel launch. Required for NVIDIA Nsight Compute (ncu)
// profiling (E3) because ncu serializes concurrent multi-stream kernels and
// deadlocks the two-stream manager/worker launch.
#ifndef UNIFIED_PERSISTENT_KERNEL
#define UNIFIED_PERSISTENT_KERNEL false
#endif

// E2: Redundant Wavefront & Cascade Depth (RCD) diagnostic build.
// Requires exact shortest-path oracle distances on device; accumulates in
// warp-local registers and reduces once at kernel exit (zero per-edge atomics).
#ifndef RCD_DIAG
#define RCD_DIAG false
#endif

// E2: Time-series sampling of active warps / processed vertices / RCD (NY -> USA)
#ifndef TIME_SERIES_DIAG
#define TIME_SERIES_DIAG false
#endif
#ifndef TIME_SERIES_SLOTS
#define TIME_SERIES_SLOTS 4096
#endif

// Degree threshold for warp-cooperative vs. warp-scan edge-centric traversal
#ifndef LARGEV
#define LARGEV 16
#endif

class node_struct
{
public:
    int id = 0;
#if (USE_DIST_IN_STRUCT == true)
    VALUE_TYPE dist;
#endif

    __device__ bool operator<(const node_struct &b);
    __device__ bool operator>(const node_struct &b);
    __device__ bool operator<=(const node_struct &b);
    __device__ bool operator>=(const node_struct &b);

    __host__ __device__ node_struct &operator=(const int id_in);
    __device__ bool filter();
    __device__ VALUE_TYPE get_data();

    __host__ __device__ node_struct(int id_in, VALUE_TYPE dist_in);
    __host__ __device__ node_struct();
};

#define NODE_TYPE node_struct

// E2 diagnostic summary structure
struct rcd_diag_summary
{
    unsigned long long pop_total;
    unsigned long long pop_stale;       // queued dist > current node_data[u]
    unsigned long long pop_suboptimal;  // queued dist == node_data[u] && > dist_opt[u]
    unsigned long long pop_optimal;     // queued dist == dist_opt[u]

    unsigned long long relax_total;
    unsigned long long relax_optimal;   // new_dist == dist_opt[v] (rcd reset to 0)
    unsigned long long relax_rcd_1;     // isolated suboptimal update (rcd == 1)
    unsigned long long relax_rcd_2_5;   // cascade depth 2..5
    unsigned long long relax_rcd_6_20;  // cascade depth 6..20
    unsigned long long relax_rcd_21_100;// cascade depth 21..100
    unsigned long long relax_rcd_gt100; // cascade depth > 100
    unsigned long long rcd_sum;         // sum of rcd over all suboptimal relaxations
    unsigned long long max_rcd;         // maximum observed cascade depth
};

struct time_series_sample
{
    unsigned long long cycle;
    unsigned int active_warps;
    unsigned int processed_vertices;
    unsigned int cascade_relax;
};
