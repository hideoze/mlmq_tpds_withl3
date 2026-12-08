#pragma once

#include "GPU_setup.h"
#include "graph_info.h"
#include "adaptive.h"
#include "warp_primitive.h"
#include "common.h"
#include "l1_queue.cuh"
#include "l2_queue.cuh"

// Optional E3 5-stage clock64() cycle breakdown record (per sampled warp)
#ifndef CYCLE_BREAKDOWN
#define CYCLE_BREAKDOWN false
#endif

struct cycle_breakdown_record
{
    unsigned long long relax_cycles;     // Stage 1: Graph edge relaxation & atomicMin
    unsigned long long l0_l1_cycles;     // Stage 2: On-chip L0/L1 queue read/write/filter
    unsigned long long transfer_cycles;  // Stage 3: Inter-level L1 <-> L2 batch spill/refill
    unsigned long long l2_cycles;        // Stage 4: Global L2 queue access & contention
    unsigned long long idle_cycles;      // Stage 5: Idle read / termination polling
};

template <typename eletype, typename l1_queue_type, typename l2_queue_type>
struct ml_queue
{
    // l1 queue is warp-private in dynamic shared memory: q1[local_wid]
    // l2 queue is globally shared across the grid
    l2_queue_type q2;

    // Shared memory layout metadata
    mlmq_mdata mdata;

    // Flag indicating source insertion is done and execution can begin
    int *run_begin;

    // Sentinel maximum priority element
    eletype init_limits;

    // Minimum number of read elements per read() call
    int min_read_gra;

    init_status init_host(int max_size, eletype init_limits_in, mlmq_setup setup);
    init_status reinit_host(int max_size, eletype init_limits_in, mlmq_setup setup);

    __device__ init_status init_device(int bid, int wid, int lane_id, mlmq_setup setup);

    // Unified Read primitive
    __device__ read_status read(eletype *node_in, int &read_num, int &on_the_fly_num,
                                int bid, int wid, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
                                , cycle_breakdown_record *cb = nullptr
#endif
    );

    // Unified Write primitive
    __device__ write_status write(eletype *node_out, int &write_num,
                                  int bid, int wid, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
                                  , cycle_breakdown_record *cb = nullptr
#endif
    );

    __device__ write_status write_through(eletype *node_out, int &write_num,
                                          int bid, int wid, int lane_id, unsigned *debug_time);

    int get_shm_size();
    __device__ int get_global_queue_size();
    __device__ int get_available_queue_size();
    __device__ int get_local_queue_size(int wid);
    __device__ void update_done(int on_the_fly_num);
    __device__ void l2_manager(int wid, int lane_id);
    __device__ void update_local_info(int lane_id);
    __host__ __device__ int manage_warp_num();
};

#include "../src/ml_queue.cu"
