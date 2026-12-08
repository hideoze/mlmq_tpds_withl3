#include "sssp.cuh"
#include "ml_queue.cuh"
#include "benchmark.h"
#include <cub/cub.cuh>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>

mlmq_benchmark g_benchmark;

// Global runtime configuration overrides (set by main.cu)
int g_delta_override = -1;
int g_queue_override = -1;
int g_adaptive_mode = 0; // 0 = fixed/override, 1 = adaptive (RF/heuristic), 2 = heuristic
int g_l1_wb_override = -1;
int g_l1_cap_override = -1;
int g_l2_batch_override = -1;
int g_bnum_override = -1;
int g_bmax_override = -1;
int g_stickiness_override = -1;
int g_mq_num_override = -1;
int g_multi_source_quiet = 0;

// Timing metrics populated by kernel_adaptive for main.cu E2E reporting
double g_last_selector_infer_ms = 0.0;
double g_last_reinit_ms = 0.0;
double g_last_solve_ms = 0.0;
mlmq_type g_last_selected_type = MLMQ_TYPE;
double g_last_selected_delta = 0.0;
unsigned long long g_last_work_count = 0;
unsigned long long g_last_comp_count = 0;

#if (DQ_CLAMP_DIAG == true)
__device__ unsigned long long g_dq_clamp = 0;
#endif
#if (DQ_QUEUE_DIAG == true)
__device__ dq_queue_diag_metrics g_dq_queue_diag = {};
#endif

// ---------------------------------------------------------------------------
// node_struct device/host methods
// ---------------------------------------------------------------------------
__device__ bool node_struct::operator<(const node_struct &b)
{
#if (USE_DIST_IN_STRUCT == true)
    return this->dist < b.dist;
#else
    return this->id < b.id;
#endif
}

__device__ bool node_struct::operator>(const node_struct &b)
{
#if (USE_DIST_IN_STRUCT == true)
    return this->dist > b.dist;
#else
    return this->id > b.id;
#endif
}

__device__ bool node_struct::operator<=(const node_struct &b)
{
#if (USE_DIST_IN_STRUCT == true)
    return this->dist <= b.dist;
#else
    return this->id <= b.id;
#endif
}

__device__ bool node_struct::operator>=(const node_struct &b)
{
#if (USE_DIST_IN_STRUCT == true)
    return this->dist >= b.dist;
#else
    return this->id >= b.id;
#endif
}

__host__ __device__ node_struct &node_struct::operator=(const int id_in)
{
    id = id_in;
#if (USE_DIST_IN_STRUCT == true)
    dist = DIST_MAX;
#endif
    return *this;
}

__device__ bool node_struct::filter()
{
    return true;
}

__device__ VALUE_TYPE node_struct::get_data()
{
#if (USE_DIST_IN_STRUCT == true)
    return this->dist;
#else
    return 0;
#endif
}

__host__ __device__ node_struct::node_struct(int id_in, VALUE_TYPE dist_in)
{
    id = id_in;
#if (USE_DIST_IN_STRUCT == true)
    dist = dist_in;
#endif
}

__host__ __device__ node_struct::node_struct() {}

// ---------------------------------------------------------------------------
// Single-GPU persistent context
// ---------------------------------------------------------------------------
struct single_gpu_ctx
{
    int m = 0;
    int nnz = 0;
    int *RowPtr = nullptr;
    int *ColIdx = nullptr;
    VALUE_TYPE *edge_data = nullptr;
    VALUE_TYPE *node_data = nullptr; // 1-based: node_data[v + 1] for 0-based vertex v
    int *global_exit = nullptr;

#if (RCD_DIAG == true)
    VALUE_TYPE *d_dist_opt = nullptr; // 1-based oracle shortest distances
    int *d_rcd = nullptr;             // 1-based per-vertex current cascade depth
    rcd_diag_summary *d_rcd_summary = nullptr;
#endif

#if (CYCLE_BREAKDOWN == true)
    cycle_breakdown_record *d_cb_records = nullptr;
    int cb_capacity = 0;
#endif

#if (TIME_SERIES_DIAG == true)
    time_series_sample *d_ts_samples = nullptr;
    unsigned int *d_ts_count = nullptr;
    unsigned int *d_active_warps = nullptr;
    unsigned int *d_ts_proc = nullptr;
    unsigned int *d_ts_casc = nullptr;
#endif
};

static single_gpu_ctx g_ctx;

// Persistent per-queue-type workspace (avoids repeated cudaMalloc across repeats/sources)
template <typename QUEUE_TYPE>
struct query_workspace
{
    bool initialized = false;
    QUEUE_TYPE mlmq;
    cudaStream_t manage_stream = nullptr;
    cudaStream_t work_stream = nullptr;
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    unsigned long long *global_work_count = nullptr;
    unsigned long long *global_comp_count = nullptr;

    bool ensure(NODE_TYPE init_limits, mlmq_setup setup)
    {
        if (initialized) return true;
        if (mlmq.init_host(GPU_MEMORY, init_limits, setup) != INIT_SUCCESS)
            return false;
        cudaStreamCreate(&manage_stream);
        cudaStreamCreate(&work_stream);
        cudaEventCreate(&ev_start);
        cudaEventCreate(&ev_stop);
        cudaMalloc(&global_work_count, sizeof(unsigned long long));
        cudaMalloc(&global_comp_count, sizeof(unsigned long long));
        initialized = true;
        return true;
    }
};

template <typename QUEUE_TYPE>
static query_workspace<QUEUE_TYPE> g_workspace;

// Helper to configure SRMW distributor active warp count without affecting other L2 types
template <typename L2T>
static inline void configure_l2_warps(L2T &, int) {}

template <typename E>
static inline void configure_l2_warps(l2_srmw_delta_queue<E> &q, int n_warps)
{
    q.set_active_work_warps(n_warps);
}

// ---------------------------------------------------------------------------
// Device helpers: atomicMin + RCD tracking + L0 output flush
// ---------------------------------------------------------------------------
__device__ __forceinline__ VALUE_TYPE atomicMin_val(VALUE_TYPE *addr, VALUE_TYPE val)
{
#ifdef TYPE_FLOAT
    return atomicMin_float(addr, val);
#else
    return atomicMin(addr, val);
#endif
}

// L0-Stage flush helper (L0_MODE == 1)
template <typename QUEUE_TYPE>
__device__ __forceinline__ void check_out_buffer(
    NODE_TYPE *node_out, int &node_out_num,
    QUEUE_TYPE &mlmq, int block_id, int warp_id, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *cb
#endif
)
{
    const int thresh = node_size;
    while (node_out_num > thresh)
    {
        int fill_num = mlq_min(thresh / 2, node_out_num);
        int write_s = mlmq.write(node_out + node_out_num - fill_num, fill_num,
                                 block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                 , cb
#endif
        );
        if (write_s == WRITE_SUCCESS)
            node_out_num -= fill_num;
        __syncwarp();
    }
}

#if (L0_MODE == 2)
// L0-Reg: spill all thread-private register slots across the warp into node_out -> L1/L2
template <typename QUEUE_TYPE>
__device__ __forceinline__ void l0_reg_spill_all(
    NODE_TYPE l0_reg[L0_REG_CAP], int &l0_reg_cnt,
    NODE_TYPE *node_out, QUEUE_TYPE &mlmq,
    int block_id, int warp_id, int lane_id, unsigned *debug_time
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *cb
#endif
)
{
    #pragma unroll
    for (int s = 0; s < L0_REG_CAP; ++s)
    {
        bool has_item = (s < l0_reg_cnt);
        unsigned mask = __ballot_sync(FULL_MASK, has_item);
        if (mask != 0u)
        {
            int cnt = count_bit(mask);
            int pos = count_bit(set_bits(mask, 0, lane_id, 32));
            if (has_item) node_out[pos] = l0_reg[s];
            __syncwarp();
            mlmq.write(node_out, cnt, block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                       , cb
#endif
            );
            __syncwarp();
        }
    }
    l0_reg_cnt = 0;
}

// L0-Reg: pop up to one element per non-empty lane directly from registers into node_in
__device__ __forceinline__ int l0_reg_pop_warp(
    NODE_TYPE l0_reg[L0_REG_CAP], int &l0_reg_cnt,
    NODE_TYPE *node_in, int lane_id)
{
    bool has_item = (l0_reg_cnt > 0);
    unsigned mask = __ballot_sync(FULL_MASK, has_item);
    if (mask == 0u) return 0;
    int cnt = count_bit(mask);
    int pos = count_bit(set_bits(mask, 0, lane_id, 32));
    if (has_item)
    {
        NODE_TYPE elem;
        // Static unrolled read of top element keeps l0_reg strictly in registers
        #pragma unroll
        for (int s = 0; s < L0_REG_CAP; ++s)
        {
            if (s == l0_reg_cnt - 1) elem = l0_reg[s];
        }
        l0_reg_cnt--;
        node_in[pos] = elem;
    }
    __syncwarp();
    return cnt;
}

__device__ __forceinline__ void l0_reg_push_lane(
    NODE_TYPE l0_reg[L0_REG_CAP], int &l0_reg_cnt, NODE_TYPE item)
{
    #pragma unroll
    for (int s = 0; s < L0_REG_CAP; ++s)
    {
        if (s == l0_reg_cnt) l0_reg[s] = item;
    }
    l0_reg_cnt++;
}
#endif

#if (RCD_DIAG == true)
struct warp_rcd_local
{
    unsigned long long pop_total = 0;
    unsigned long long pop_stale = 0;
    unsigned long long pop_suboptimal = 0;
    unsigned long long pop_optimal = 0;
    unsigned long long relax_total = 0;
    unsigned long long relax_optimal = 0;
    unsigned long long relax_rcd_1 = 0;
    unsigned long long relax_rcd_2_5 = 0;
    unsigned long long relax_rcd_6_20 = 0;
    unsigned long long relax_rcd_21_100 = 0;
    unsigned long long relax_rcd_gt100 = 0;
    unsigned long long rcd_sum = 0;
    unsigned long long max_rcd = 0;
};

__device__ __forceinline__ void rcd_record_relax(
    int src_v, VALUE_TYPE src_dist, int dst_v, VALUE_TYPE new_dist,
    const VALUE_TYPE *d_dist_opt, int *d_rcd, warp_rcd_local &loc)
{
    loc.relax_total++;
    const VALUE_TYPE opt_dst = d_dist_opt[dst_v];
    if (new_dist <= opt_dst)
    {
        d_rcd[dst_v] = 0;
        loc.relax_optimal++;
    }
    else
    {
        const VALUE_TYPE opt_src = d_dist_opt[src_v];
        int depth = 1;
        if (src_dist > opt_src)
        {
            int prev = *((volatile int *)&d_rcd[src_v]);
            depth = (prev > 0 ? prev : 1) + 1;
        }
        d_rcd[dst_v] = depth;
        loc.rcd_sum += (unsigned long long)depth;
        if ((unsigned long long)depth > loc.max_rcd)
            loc.max_rcd = (unsigned long long)depth;
        if (depth == 1) loc.relax_rcd_1++;
        else if (depth <= 5) loc.relax_rcd_2_5++;
        else if (depth <= 20) loc.relax_rcd_6_20++;
        else if (depth <= 100) loc.relax_rcd_21_100++;
        else loc.relax_rcd_gt100++;
    }
}
#endif

// ---------------------------------------------------------------------------
// Locked Persistent SSSP Worker Relaxation Routine (shared across M0-M6!)
// ---------------------------------------------------------------------------
template <typename QUEUE_TYPE>
__device__ void simple_process(
    int m, int nnz, const int *RowPtr, const int *ColIdx,
    const VALUE_TYPE *edge_data, VALUE_TYPE *node_data,
    NODE_TYPE *node_in, NODE_TYPE *node_out, int &node_in_num,
    QUEUE_TYPE &mlmq, int edge_buf_offset_bytes,
    int block_id, int warp_id, int lane_id, unsigned *debug_time
#if (L0_MODE == 2)
    , NODE_TYPE l0_reg[L0_REG_CAP], int &l0_reg_cnt
#endif
#if (WORK_COUNT == true)
    , unsigned long long &total_work, unsigned long long &total_comp
#endif
#if (RCD_DIAG == true)
    , const VALUE_TYPE *d_dist_opt, int *d_rcd, warp_rcd_local &rcd_loc
#endif
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *cb
#endif
#if (TIME_SERIES_DIAG == true)
    , unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    int node_out_num = 0;

    for (int i = 0; i < node_in_num; i += WARP_SIZE)
    {
        int src_v = 0;
        int i_idx = i + lane_id;
        VALUE_TYPE cur_dist = DIST_MAX;

        if (i_idx < node_in_num)
        {
            int input_id = node_in[i_idx].id;
            VALUE_TYPE queued_dist = node_in[i_idx].get_data();
            cur_dist = *((volatile VALUE_TYPE *)&node_data[input_id]);

#if (RCD_DIAG == true)
            rcd_loc.pop_total++;
            if (queued_dist > cur_dist)
                rcd_loc.pop_stale++;
            else if (cur_dist > d_dist_opt[input_id])
                rcd_loc.pop_suboptimal++;
            else
                rcd_loc.pop_optimal++;
#endif

#if (ENABLE_STALE_FILTER == true)
            if (queued_dist <= cur_dist)
                src_v = input_id;
#else
            src_v = input_id;
#endif
        }

        int node_len = 0;
        int first_edge = 0;
#if (L0_SOURCE_SNAPSHOT == true || RCD_DIAG == true)
        VALUE_TYPE source_snapshot = cur_dist;
#endif

        if (src_v)
        {
            first_edge = RowPtr[src_v - 1];
            node_len = RowPtr[src_v] - first_edge;
        }

#if (WORK_COUNT == true)
        total_comp += (unsigned long long)node_len;
#endif
#if (TIME_SERIES_DIAG == true)
        unsigned active_v_mask = __ballot_sync(FULL_MASK, src_v != 0);
        if (!lane_id && active_v_mask)
            atomicAdd(d_ts_proc, count_bit(active_v_mask));
#endif
        __syncwarp();

        // 1) High-degree vertices (degree >= LARGEV): warp-cooperative edge relaxation
        unsigned large_mask = __ballot_sync(FULL_MASK, node_len >= LARGEV);
        while (large_mask != 0u)
        {
            unsigned large_lane = find_ms_bit(large_mask);
            int large_st = __shfl_sync(FULL_MASK, first_edge, large_lane);
            int large_len = __shfl_sync(FULL_MASK, node_len, large_lane);
            int large_v = __shfl_sync(FULL_MASK, src_v, large_lane);
#if (L0_SOURCE_SNAPSHOT == true || RCD_DIAG == true)
            VALUE_TYPE large_snap = __shfl_sync(FULL_MASK, source_snapshot, large_lane);
#endif

            for (int iter_idx = 0; iter_idx < large_len; iter_idx += WARP_SIZE)
            {
#if (CYCLE_BREAKDOWN == true)
                unsigned long long t_rel = (cb && !lane_id) ? clock64() : 0ull;
#endif
                bool coop_update = false;
                int coop_idx = iter_idx + lane_id;
                int dst_v = 0;
                VALUE_TYPE new_dist = 0;

                if (coop_idx < large_len)
                {
                    dst_v = ColIdx[large_st + coop_idx] + 1;
#if (L0_SOURCE_SNAPSHOT == true)
                    VALUE_TYPE s_dist = large_snap;
#else
                    VALUE_TYPE s_dist = *((volatile VALUE_TYPE *)&node_data[large_v]);
#endif
                    new_dist = s_dist + edge_data[large_st + coop_idx];
                    VALUE_TYPE old_dist = *((volatile VALUE_TYPE *)&node_data[dst_v]);
                    if (new_dist < old_dist)
                    {
                        VALUE_TYPE prev = atomicMin_val(&node_data[dst_v], new_dist);
                        if (new_dist < prev)
                        {
                            coop_update = true;
#if (WORK_COUNT == true)
                            total_work++;
#endif
#if (RCD_DIAG == true)
                            rcd_record_relax(large_v, s_dist, dst_v, new_dist, d_dist_opt, d_rcd, rcd_loc);
#if (TIME_SERIES_DIAG == true)
                            if (new_dist > d_dist_opt[dst_v] && s_dist > d_dist_opt[large_v])
                                atomicAdd(d_ts_casc, 1u);
#endif
#endif
                        }
                    }
                }
                __syncwarp();
#if (CYCLE_BREAKDOWN == true)
                if (cb && !lane_id) cb->relax_cycles += clock64() - t_rel;
#endif

#if (L0_MODE == 2)
                // L0-Reg: keep in thread-private registers; spill warp batch when any lane fills
                if (coop_update)
                    l0_reg_push_lane(l0_reg, l0_reg_cnt, node_struct(dst_v, new_dist));
                if (__any_sync(FULL_MASK, l0_reg_cnt >= L0_REG_CAP))
                {
                    l0_reg_spill_all<QUEUE_TYPE>(l0_reg, l0_reg_cnt, node_out, mlmq,
                                                 block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                                 , cb
#endif
                    );
                }
#else
                unsigned update_mask = __ballot_sync(FULL_MASK, coop_update);
                int update_num = count_bit(update_mask);
                if (update_num > 0)
                {
                    int update_pos = node_out_num + count_bit(set_bits(update_mask, 0, lane_id, 32));
                    node_out_num += update_num;
                    if (coop_update)
                        node_out[update_pos] = node_struct(dst_v, new_dist);
                    __syncwarp();

#if (L0_MODE == 0)
                    // L0 Bypass: flush immediately every warp-step without staging
                    int fill_num = node_out_num;
                    mlmq.write(node_out, fill_num, block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                               , cb
#endif
                    );
                    node_out_num = 0;
                    __syncwarp();
#else
                    // L0-Stage: flush when staging buffer exceeds node_size
                    check_out_buffer<QUEUE_TYPE>(node_out, node_out_num, mlmq,
                                                 block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                                 , cb
#endif
                    );
#endif
                }
#endif
            }
            large_mask = set_bits(large_mask, 0, large_lane, 1);
        }
        if (node_len >= LARGEV) node_len = 0;
        __syncwarp();

        // 2) Low-degree vertices (degree < LARGEV): WarpScan edge-centric load balancing
#if (L0_DIRECT_SMALL == true)
        int total_edges = __reduce_max_sync(FULL_MASK, (unsigned)node_len);
#else
        extern __shared__ int s[];
        int *edge_lane_buffer = s + edge_buf_offset_bytes / (int)sizeof(int);
        int nl_st = warp_id * LARGEV * WARP_SIZE;

        typedef cub::WarpScan<int> WarpScan;
        __shared__ typename WarpScan::TempStorage temp_storage[WARP_NUM_PER_BLOCK];
        int edge_offset = 0, total_edges = 0;
        WarpScan(temp_storage[warp_id]).ExclusiveSum(node_len, edge_offset, total_edges);

        int edge_idx = edge_offset;
        while (edge_idx < edge_offset + node_len)
        {
            edge_lane_buffer[nl_st + edge_idx] = lane_id;
            edge_idx++;
        }
        __syncwarp();
#endif

        for (int iter_idx = 0; iter_idx < total_edges;
#if (L0_DIRECT_SMALL == true)
             ++iter_idx)
        {
            bool edge_active = iter_idx < node_len;
#else
             iter_idx += WARP_SIZE)
        {
            edge_idx = iter_idx + lane_id;
            int leader = (edge_idx < total_edges) ? edge_lane_buffer[nl_st + edge_idx] : 0;
            int leader_edge_offset = __shfl_sync(FULL_MASK, edge_offset, leader);
            int leader_first_edge = __shfl_sync(FULL_MASK, first_edge, leader);
            int leader_vertex = __shfl_sync(FULL_MASK, src_v, leader);
#if (L0_SOURCE_SNAPSHOT == true || RCD_DIAG == true)
            VALUE_TYPE leader_snap = __shfl_sync(FULL_MASK, source_snapshot, leader);
#endif
            bool edge_active = edge_idx < total_edges;
#endif
#if (CYCLE_BREAKDOWN == true)
            unsigned long long t_rel = (cb && !lane_id) ? clock64() : 0ull;
#endif
            bool coop_update = false;
            int dst_v = 0;
            VALUE_TYPE new_dist = 0;

            if (edge_active)
            {
#if (L0_DIRECT_SMALL == true)
                int global_idx = first_edge + iter_idx;
                int leader_vertex = src_v;
#else
                int global_idx = edge_idx - leader_edge_offset + leader_first_edge;
#endif
                dst_v = ColIdx[global_idx] + 1;
#if (L0_SOURCE_SNAPSHOT == true && L0_DIRECT_SMALL == true)
                VALUE_TYPE s_dist = source_snapshot;
#elif (L0_SOURCE_SNAPSHOT == true)
                VALUE_TYPE s_dist = leader_snap;
#else
                VALUE_TYPE s_dist = *((volatile VALUE_TYPE *)&node_data[leader_vertex]);
#endif
                new_dist = s_dist + edge_data[global_idx];
                VALUE_TYPE old_dist = *((volatile VALUE_TYPE *)&node_data[dst_v]);
                if (new_dist < old_dist)
                {
                    VALUE_TYPE prev = atomicMin_val(&node_data[dst_v], new_dist);
                    if (new_dist < prev)
                    {
                        coop_update = true;
#if (WORK_COUNT == true)
                        total_work++;
#endif
#if (RCD_DIAG == true)
                        rcd_record_relax(leader_vertex, s_dist, dst_v, new_dist, d_dist_opt, d_rcd, rcd_loc);
#if (TIME_SERIES_DIAG == true)
                        if (new_dist > d_dist_opt[dst_v] && s_dist > d_dist_opt[leader_vertex])
                            atomicAdd(d_ts_casc, 1u);
#endif
#endif
                    }
                }
            }
            __syncwarp();
#if (CYCLE_BREAKDOWN == true)
            if (cb && !lane_id) cb->relax_cycles += clock64() - t_rel;
#endif

#if (L0_MODE == 2)
            if (coop_update)
                l0_reg_push_lane(l0_reg, l0_reg_cnt, node_struct(dst_v, new_dist));
            if (__any_sync(FULL_MASK, l0_reg_cnt >= L0_REG_CAP))
            {
                l0_reg_spill_all<QUEUE_TYPE>(l0_reg, l0_reg_cnt, node_out, mlmq,
                                             block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                             , cb
#endif
                );
            }
#else
            unsigned update_mask = __ballot_sync(FULL_MASK, coop_update);
            int update_num = count_bit(update_mask);
            if (update_num > 0)
            {
                int update_pos = node_out_num + count_bit(set_bits(update_mask, 0, lane_id, 32));
                node_out_num += update_num;
                if (coop_update)
                    node_out[update_pos] = node_struct(dst_v, new_dist);
                __syncwarp();

#if (L0_MODE == 0)
                int fill_num = node_out_num;
                mlmq.write(node_out, fill_num, block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                           , cb
#endif
                );
                node_out_num = 0;
                __syncwarp();
#else
                check_out_buffer<QUEUE_TYPE>(node_out, node_out_num, mlmq,
                                             block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                             , cb
#endif
                );
#endif
            }
#endif
        }
    }

#if (L0_MODE != 2)
    while (node_out_num > 0)
    {
        int fill_num = node_out_num;
        int write_s = mlmq.write(node_out, fill_num, block_id, warp_id, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                                 , cb
#endif
        );
        if (write_s == WRITE_SUCCESS)
            node_out_num -= fill_num;
        __syncwarp();
    }
#endif
    node_in_num = 0;
}

// ---------------------------------------------------------------------------
// Core device bodies shared between two-stream and unified single-kernel modes
// ---------------------------------------------------------------------------
template <typename QUEUE_TYPE>
__device__ void run_manager_block(
    QUEUE_TYPE &mlmq, int *global_exit, int local_wid, int lane_id
#if (TIME_SERIES_DIAG == true)
    , time_series_sample *d_ts_samples, unsigned int *d_ts_count,
    unsigned int *d_active_warps, unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    __shared__ int manager_end;
    if (!local_wid && !lane_id)
    {
        manager_end = 0;
        while (!*((volatile int *)mlmq.run_begin))
            __threadfence();
    }
    __syncthreads();

    const int n_l2_mgr = mlmq.manage_warp_num();
    if (local_wid == 0)
    {
#if (TIME_SERIES_DIAG == true)
        unsigned long long ts_start = (!lane_id) ? clock64() : 0ull;
        unsigned long long ts_next = ts_start;
        const unsigned long long TS_INTERVAL = 200000ull; // ~0.14 ms on A100
#endif
        while (!*((volatile int *)&manager_end))
        {
            if (!lane_id)
            {
#if (TIME_SERIES_DIAG == true)
                unsigned long long now = clock64();
                if (now >= ts_next)
                {
                    unsigned int slot = atomicAdd(d_ts_count, 1u);
                    if (slot < TIME_SERIES_SLOTS)
                    {
                        d_ts_samples[slot].cycle = now - ts_start;
                        d_ts_samples[slot].active_warps = atomicAdd(d_active_warps, 0u);
                        d_ts_samples[slot].processed_vertices = atomicExch(d_ts_proc, 0u);
                        d_ts_samples[slot].cascade_relax = atomicExch(d_ts_casc, 0u);
                    }
                    ts_next = now + TS_INTERVAL;
                }
#endif
                if (mlmq.get_global_queue_size() == 0)
                {
                    manager_end = 1;
                    *global_exit = 1;
                    __threadfence();
                }
            }
            __syncwarp();
        }
    }
    else if (local_wid <= n_l2_mgr)
    {
        while (!*((volatile int *)&manager_end))
        {
            mlmq.l2_manager(local_wid - 1, lane_id);
        }
    }
}

template <typename QUEUE_TYPE>
__device__ void run_worker_block(
    int bid, int m, int nnz, const int *RowPtr, const int *ColIdx,
    const VALUE_TYPE *edge_data, VALUE_TYPE *node_data, int src,
    QUEUE_TYPE &mlmq, mlmq_setup setup, int qshm_size, int nshm_size,
    int *global_exit, unsigned long long *global_work_count, unsigned long long *global_comp_count
#if (RCD_DIAG == true)
    , const VALUE_TYPE *d_dist_opt, int *d_rcd, rcd_diag_summary *d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
    , unsigned int *d_active_warps, unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    int tid = threadIdx.x;
    int wid = tid / WARP_SIZE;
    int global_wid = bid * WARP_NUM_PER_BLOCK + wid;
    int lane_id = tid % WARP_SIZE;

    __shared__ volatile bool local_exit;

    extern __shared__ int s[];
    NODE_TYPE *node_buf = (NODE_TYPE *)(s + qshm_size / (int)sizeof(int));
    NODE_TYPE *node_in = node_buf + 2 * node_size * wid;
    NODE_TYPE *node_out = node_buf + 2 * node_size * WARP_NUM_PER_BLOCK + wid * node_size * 2;

    if (tid < THREAD_NUM_PER_BLOCK)
    {
        mlmq.init_device(bid, wid, lane_id, setup);
    }
    else if (tid == THREAD_NUM_PER_BLOCK)
    {
        local_exit = false;
    }
    __syncthreads();

    if (tid >= THREAD_NUM_PER_BLOCK + WARP_SIZE)
        return;

    // Dedicated per-block local info updater warp (copies global read_pos -> shared memory)
    if (tid >= THREAD_NUM_PER_BLOCK)
    {
        while (*((volatile int *)global_exit) == 0)
        {
            mlmq.update_local_info(lane_id);
            __threadfence_block();
        }
        if (!lane_id) local_exit = true;
        __threadfence_block();
        return;
    }

    unsigned debug_time[3] = {0, 0, 0};

    // Warp 0 seeds the source vertex and releases all other warps + manager
    if (global_wid == 0)
    {
        if (!lane_id) node_data[src + 1] = 0;
        node_in[0] = node_struct(src + 1, 0);
        int write_num = 1;
        __syncwarp();
        mlmq.write_through(node_in, write_num, bid, wid, lane_id, debug_time);
        __threadfence();
        if (!lane_id) *(mlmq.run_begin) = 1;
        __threadfence();
    }
    else
    {
        while (!*((volatile int *)mlmq.run_begin))
            __threadfence();
    }

    int node_in_num = 0;
    int on_the_fly_num = 0;

#if (L0_MODE == 2)
    NODE_TYPE l0_reg[L0_REG_CAP];
    int l0_reg_cnt = 0;
#endif
#if (WORK_COUNT == true)
    unsigned long long total_work = 0;
    unsigned long long total_comp = 0;
#endif
#if (RCD_DIAG == true)
    warp_rcd_local rcd_loc;
#endif
#if (CYCLE_BREAKDOWN == true)
    const bool sample_cb = (wid == (bid % WARP_NUM_PER_BLOCK));
    cycle_breakdown_record cb_local = {0, 0, 0, 0, 0};
    cycle_breakdown_record *cb_ptr = sample_cb ? &cb_local : nullptr;
#endif

    while (!local_exit)
    {
        if (node_in_num == 0)
        {
#if (L0_MODE == 2)
            // First try to refill directly from thread-private L0 registers
#if (CYCLE_BREAKDOWN == true)
            unsigned long long t_l0 = (cb_ptr && !lane_id) ? clock64() : 0ull;
#endif
            node_in_num = l0_reg_pop_warp(l0_reg, l0_reg_cnt, node_in, lane_id);
#if (CYCLE_BREAKDOWN == true)
            if (cb_ptr && !lane_id && node_in_num > 0) cb_ptr->l0_l1_cycles += clock64() - t_l0;
#endif
#endif
            if (node_in_num == 0)
            {
                mlmq.read(node_in, node_in_num, on_the_fly_num, bid, wid, lane_id, debug_time
#if (CYCLE_BREAKDOWN == true)
                          , cb_ptr
#endif
                );
                __syncwarp();
                on_the_fly_num = __shfl_sync(FULL_MASK, on_the_fly_num, 0);
            }
        }

        if (node_in_num > 0)
        {
#if (TIME_SERIES_DIAG == true)
            if (!lane_id) atomicAdd(d_active_warps, 1u);
#endif
            simple_process<QUEUE_TYPE>(
                m, nnz, RowPtr, ColIdx, edge_data, node_data,
                node_in, node_out, node_in_num, mlmq, qshm_size + nshm_size,
                bid, wid, lane_id, debug_time
#if (L0_MODE == 2)
                , l0_reg, l0_reg_cnt
#endif
#if (WORK_COUNT == true)
                , total_work, total_comp
#endif
#if (RCD_DIAG == true)
                , d_dist_opt, d_rcd, rcd_loc
#endif
#if (CYCLE_BREAKDOWN == true)
                , cb_ptr
#endif
#if (TIME_SERIES_DIAG == true)
                , d_ts_proc, d_ts_casc
#endif
            );
#if (TIME_SERIES_DIAG == true)
            if (!lane_id) atomicSub(d_active_warps, 1u);
#endif
        }

        // Release L2 in-flight credit ONLY when both L0 registers and L1 are empty!
        bool l0_empty = true;
#if (L0_MODE == 2)
        l0_empty = !__any_sync(FULL_MASK, l0_reg_cnt > 0);
#endif
        if (on_the_fly_num && l0_empty && mlmq.get_local_queue_size(wid) == 0)
        {
            if (!lane_id)
            {
                mlmq.update_done(on_the_fly_num);
                on_the_fly_num = 0;
            }
        }
        __syncwarp();
        on_the_fly_num = __shfl_sync(FULL_MASK, on_the_fly_num, 0);
    }

    // One-time warp reduction at kernel exit for diagnostic counters
#if (WORK_COUNT == true)
    for (int off = 16; off > 0; off >>= 1)
    {
        total_work += __shfl_down_sync(FULL_MASK, total_work, off);
        total_comp += __shfl_down_sync(FULL_MASK, total_comp, off);
    }
    if (!lane_id)
    {
        atomicAdd(global_work_count, total_work);
        atomicAdd(global_comp_count, total_comp);
    }
#endif

#if (RCD_DIAG == true)
    for (int off = 16; off > 0; off >>= 1)
    {
        rcd_loc.pop_total      += __shfl_down_sync(FULL_MASK, rcd_loc.pop_total, off);
        rcd_loc.pop_stale      += __shfl_down_sync(FULL_MASK, rcd_loc.pop_stale, off);
        rcd_loc.pop_suboptimal += __shfl_down_sync(FULL_MASK, rcd_loc.pop_suboptimal, off);
        rcd_loc.pop_optimal    += __shfl_down_sync(FULL_MASK, rcd_loc.pop_optimal, off);
        rcd_loc.relax_total    += __shfl_down_sync(FULL_MASK, rcd_loc.relax_total, off);
        rcd_loc.relax_optimal  += __shfl_down_sync(FULL_MASK, rcd_loc.relax_optimal, off);
        rcd_loc.relax_rcd_1    += __shfl_down_sync(FULL_MASK, rcd_loc.relax_rcd_1, off);
        rcd_loc.relax_rcd_2_5  += __shfl_down_sync(FULL_MASK, rcd_loc.relax_rcd_2_5, off);
        rcd_loc.relax_rcd_6_20 += __shfl_down_sync(FULL_MASK, rcd_loc.relax_rcd_6_20, off);
        rcd_loc.relax_rcd_21_100 += __shfl_down_sync(FULL_MASK, rcd_loc.relax_rcd_21_100, off);
        rcd_loc.relax_rcd_gt100 += __shfl_down_sync(FULL_MASK, rcd_loc.relax_rcd_gt100, off);
        rcd_loc.rcd_sum        += __shfl_down_sync(FULL_MASK, rcd_loc.rcd_sum, off);
        unsigned long long other_max = __shfl_down_sync(FULL_MASK, rcd_loc.max_rcd, off);
        if (other_max > rcd_loc.max_rcd) rcd_loc.max_rcd = other_max;
    }
    if (!lane_id)
    {
        atomicAdd(&d_rcd_summary->pop_total, rcd_loc.pop_total);
        atomicAdd(&d_rcd_summary->pop_stale, rcd_loc.pop_stale);
        atomicAdd(&d_rcd_summary->pop_suboptimal, rcd_loc.pop_suboptimal);
        atomicAdd(&d_rcd_summary->pop_optimal, rcd_loc.pop_optimal);
        atomicAdd(&d_rcd_summary->relax_total, rcd_loc.relax_total);
        atomicAdd(&d_rcd_summary->relax_optimal, rcd_loc.relax_optimal);
        atomicAdd(&d_rcd_summary->relax_rcd_1, rcd_loc.relax_rcd_1);
        atomicAdd(&d_rcd_summary->relax_rcd_2_5, rcd_loc.relax_rcd_2_5);
        atomicAdd(&d_rcd_summary->relax_rcd_6_20, rcd_loc.relax_rcd_6_20);
        atomicAdd(&d_rcd_summary->relax_rcd_21_100, rcd_loc.relax_rcd_21_100);
        atomicAdd(&d_rcd_summary->relax_rcd_gt100, rcd_loc.relax_rcd_gt100);
        atomicAdd(&d_rcd_summary->rcd_sum, rcd_loc.rcd_sum);
        atomicMax(&d_rcd_summary->max_rcd, rcd_loc.max_rcd);
    }
#endif

#if (CYCLE_BREAKDOWN == true)
    if (sample_cb && !lane_id)
    {
        d_cb_records[bid] = cb_local;
    }
#endif
}

// ---------------------------------------------------------------------------
// Kernel Entry Points: Two-stream (classic) & Unified Single-Kernel (ncu-safe)
// ---------------------------------------------------------------------------
#if (UNIFIED_PERSISTENT_KERNEL == true)
template <typename QUEUE_TYPE>
__global__ void unified_sssp_kernel(
    int m, int nnz, const int *RowPtr, const int *ColIdx,
    const VALUE_TYPE *edge_data, VALUE_TYPE *node_data, int src,
    QUEUE_TYPE mlmq, mlmq_setup setup, int qshm_size, int nshm_size,
    int *global_exit, unsigned long long *global_work_count, unsigned long long *global_comp_count
#if (RCD_DIAG == true)
    , const VALUE_TYPE *d_dist_opt, int *d_rcd, rcd_diag_summary *d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
    , time_series_sample *d_ts_samples, unsigned int *d_ts_count,
    unsigned int *d_active_warps, unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    if (blockIdx.x == 0)
    {
        int local_wid = threadIdx.x / WARP_SIZE;
        int lane_id = threadIdx.x % WARP_SIZE;
        run_manager_block<QUEUE_TYPE>(
            mlmq, global_exit, local_wid, lane_id
#if (TIME_SERIES_DIAG == true)
            , d_ts_samples, d_ts_count, d_active_warps, d_ts_proc, d_ts_casc
#endif
        );
    }
    else
    {
        run_worker_block<QUEUE_TYPE>(
            blockIdx.x - 1, m, nnz, RowPtr, ColIdx, edge_data, node_data, src,
            mlmq, setup, qshm_size, nshm_size, global_exit, global_work_count, global_comp_count
#if (RCD_DIAG == true)
            , d_dist_opt, d_rcd, d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
            , d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
            , d_active_warps, d_ts_proc, d_ts_casc
#endif
        );
    }
}
#else
template <typename QUEUE_TYPE>
__global__ void manage_block_kernel(
    QUEUE_TYPE mlmq, int *global_exit
#if (TIME_SERIES_DIAG == true)
    , time_series_sample *d_ts_samples, unsigned int *d_ts_count,
    unsigned int *d_active_warps, unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    int local_wid = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    run_manager_block<QUEUE_TYPE>(
        mlmq, global_exit, local_wid, lane_id
#if (TIME_SERIES_DIAG == true)
        , d_ts_samples, d_ts_count, d_active_warps, d_ts_proc, d_ts_casc
#endif
    );
}

template <typename QUEUE_TYPE>
__global__ void work_block_kernel(
    int m, int nnz, const int *RowPtr, const int *ColIdx,
    const VALUE_TYPE *edge_data, VALUE_TYPE *node_data, int src,
    QUEUE_TYPE mlmq, mlmq_setup setup, int qshm_size, int nshm_size,
    int *global_exit, unsigned long long *global_work_count, unsigned long long *global_comp_count
#if (RCD_DIAG == true)
    , const VALUE_TYPE *d_dist_opt, int *d_rcd, rcd_diag_summary *d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
    , cycle_breakdown_record *d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
    , unsigned int *d_active_warps, unsigned int *d_ts_proc, unsigned int *d_ts_casc
#endif
)
{
    run_worker_block<QUEUE_TYPE>(
        blockIdx.x, m, nnz, RowPtr, ColIdx, edge_data, node_data, src,
        mlmq, setup, qshm_size, nshm_size, global_exit, global_work_count, global_comp_count
#if (RCD_DIAG == true)
        , d_dist_opt, d_rcd, d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
        , d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
        , d_active_warps, d_ts_proc, d_ts_casc
#endif
    );
}
#endif

// ---------------------------------------------------------------------------
// Host API: init / reinit / copy / oracle upload / launch
// ---------------------------------------------------------------------------
__global__ void init_node_data_kernel(VALUE_TYPE *node_data, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) node_data[idx] = DIST_MAX;
}

int sssp_init(int m_in, int nnz_in, int *RowPtr_d, int *ColIdx_d, VALUE_TYPE *edge_data_d)
{
    g_ctx.m = m_in;
    g_ctx.nnz = nnz_in;
    g_ctx.RowPtr = RowPtr_d;
    g_ctx.ColIdx = ColIdx_d;
    g_ctx.edge_data = edge_data_d;

    cudaMalloc(&g_ctx.node_data, sizeof(VALUE_TYPE) * (g_ctx.m + 1));
    cudaMalloc(&g_ctx.global_exit, sizeof(int));

#if (RCD_DIAG == true)
    cudaMalloc(&g_ctx.d_dist_opt, sizeof(VALUE_TYPE) * (g_ctx.m + 1));
    cudaMalloc(&g_ctx.d_rcd, sizeof(int) * (g_ctx.m + 1));
    cudaMalloc(&g_ctx.d_rcd_summary, sizeof(rcd_diag_summary));
#endif
#if (TIME_SERIES_DIAG == true)
    cudaMalloc(&g_ctx.d_ts_samples, sizeof(time_series_sample) * TIME_SERIES_SLOTS);
    cudaMalloc(&g_ctx.d_ts_count, sizeof(unsigned int));
    cudaMalloc(&g_ctx.d_active_warps, sizeof(unsigned int));
    cudaMalloc(&g_ctx.d_ts_proc, sizeof(unsigned int));
    cudaMalloc(&g_ctx.d_ts_casc, sizeof(unsigned int));
#endif
    return 0;
}

#if (RCD_DIAG == true)
void sssp_upload_oracle(const VALUE_TYPE *dist_opt_0based, int m)
{
    std::vector<VALUE_TYPE> opt1(m + 1, DIST_MAX);
    for (int i = 0; i < m; ++i) opt1[i + 1] = dist_opt_0based[i];
    cudaMemcpy(g_ctx.d_dist_opt, opt1.data(), sizeof(VALUE_TYPE) * (m + 1), cudaMemcpyHostToDevice);
}
#endif

static void sssp_re_init()
{
    int threads = 256;
    int blocks = (g_ctx.m + threads) / threads;
    init_node_data_kernel<<<blocks, threads>>>(g_ctx.node_data, g_ctx.m);
    cudaMemset(g_ctx.global_exit, 0, sizeof(int));
#if (RCD_DIAG == true)
    cudaMemset(g_ctx.d_rcd, 0, sizeof(int) * (g_ctx.m + 1));
    cudaMemset(g_ctx.d_rcd_summary, 0, sizeof(rcd_diag_summary));
#endif
#if (TIME_SERIES_DIAG == true)
    cudaMemset(g_ctx.d_ts_count, 0, sizeof(unsigned int));
    cudaMemset(g_ctx.d_active_warps, 0, sizeof(unsigned int));
    cudaMemset(g_ctx.d_ts_proc, 0, sizeof(unsigned int));
    cudaMemset(g_ctx.d_ts_casc, 0, sizeof(unsigned int));
#endif
    cudaDeviceSynchronize();
}

int sssp_cp_data(VALUE_TYPE *node_data_h)
{
    cudaMemcpy(node_data_h, g_ctx.node_data + 1, sizeof(VALUE_TYPE) * g_ctx.m, cudaMemcpyDeviceToHost);
    return 0;
}

template <typename QUEUE_TYPE>
static void kernel_adaptive(int src, mlmq_setup setup)
{
    NODE_TYPE init_limits(0, DIST_MAX);
    query_workspace<QUEUE_TYPE> &ws = g_workspace<QUEUE_TYPE>;
    if (!ws.ensure(init_limits, setup))
    {
        fprintf(stderr, "MLMQ workspace allocation failed\n");
        exit(2);
    }

    int qshm_size = (ws.mlmq.get_shm_size() + 1023) / 1024 * 1024;
    int nshm_size = ((node_size < WARP_SIZE ? WARP_SIZE : node_size) * WARP_NUM_PER_BLOCK * 4) * (int)sizeof(NODE_TYPE);
    int rshm_size = LARGEV * WARP_SIZE * WARP_NUM_PER_BLOCK * (int)sizeof(int);
    int total_shm_size = (qshm_size + nshm_size + rshm_size + 1023) / 1024 * 1024;

    struct cudaDeviceProp dev_prop;
    cudaGetDeviceProperties(&dev_prop, 0);

    int max_work_blocks = dev_prop.multiProcessorCount - 1;
    if (max_work_blocks < 1) max_work_blocks = 1;
    int work_block_num = bench_env_int("MLMQ_WORK_BLOCKS", max_work_blocks, 1, max_work_blocks);

    // Re-init per query (timed separately for E4 end-to-end breakdown)
    const double t_reinit0 = mlmq_bench_ms();
    sssp_re_init();
    ws.mlmq.reinit_host(GPU_MEMORY, init_limits, setup);
    configure_l2_warps(ws.mlmq.q2, work_block_num * WARP_NUM_PER_BLOCK);
    cudaMemset(ws.global_work_count, 0, sizeof(unsigned long long));
    cudaMemset(ws.global_comp_count, 0, sizeof(unsigned long long));
#if (CYCLE_BREAKDOWN == true)
    if (g_ctx.cb_capacity < work_block_num)
    {
        if (g_ctx.d_cb_records) cudaFree(g_ctx.d_cb_records);
        cudaMalloc(&g_ctx.d_cb_records, sizeof(cycle_breakdown_record) * work_block_num);
        g_ctx.cb_capacity = work_block_num;
    }
    cudaMemset(g_ctx.d_cb_records, 0, sizeof(cycle_breakdown_record) * work_block_num);
#endif
    cudaDeviceSynchronize();
    g_last_reinit_ms = mlmq_bench_ms() - t_reinit0;

    int manage_thread_num = WARP_SIZE * (1 + ws.mlmq.manage_warp_num());

#if (UNIFIED_PERSISTENT_KERNEL == true)
    int worker_thread_num = ALIGN_THREAD_PER_BLOCK + WARP_SIZE;
    int unified_threads = (manage_thread_num > worker_thread_num) ? manage_thread_num : worker_thread_num;
    cudaFuncSetAttribute(unified_sssp_kernel<QUEUE_TYPE>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, total_shm_size);

    // Guarantee co-residency so block 0 (manager) and all worker blocks can never deadlock
    int resident_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident_per_sm, unified_sssp_kernel<QUEUE_TYPE>, unified_threads, total_shm_size);
    int max_grid = resident_per_sm * dev_prop.multiProcessorCount;
    if (work_block_num + 1 > max_grid)
    {
        work_block_num = max_grid - 1;
        if (work_block_num < 1)
        {
            fprintf(stderr, "UNIFIED_PERSISTENT_KERNEL occupancy error: max_grid=%d shm=%d threads=%d\n",
                    max_grid, total_shm_size, unified_threads);
            exit(2);
        }
        configure_l2_warps(ws.mlmq.q2, work_block_num * WARP_NUM_PER_BLOCK);
    }

    const double t_solve0 = mlmq_bench_ms();
    unified_sssp_kernel<QUEUE_TYPE><<<work_block_num + 1, unified_threads, total_shm_size, ws.work_stream>>>(
        g_ctx.m, g_ctx.nnz, g_ctx.RowPtr, g_ctx.ColIdx, g_ctx.edge_data, g_ctx.node_data,
        src, ws.mlmq, setup, qshm_size, nshm_size, g_ctx.global_exit,
        ws.global_work_count, ws.global_comp_count
#if (RCD_DIAG == true)
        , g_ctx.d_dist_opt, g_ctx.d_rcd, g_ctx.d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
        , g_ctx.d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
        , g_ctx.d_ts_samples, g_ctx.d_ts_count,
        g_ctx.d_active_warps, g_ctx.d_ts_proc, g_ctx.d_ts_casc
#endif
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        fprintf(stderr, "unified_sssp_kernel launch error: %s\n", cudaGetErrorString(err));
        exit(2);
    }
    cudaDeviceSynchronize();
    g_last_solve_ms = mlmq_bench_ms() - t_solve0;
#else
    cudaFuncSetAttribute(work_block_kernel<QUEUE_TYPE>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, total_shm_size);

    const double t_solve0 = mlmq_bench_ms();
    // Manager MUST launch before worker so persistent work blocks cannot starve manager scheduling
    manage_block_kernel<QUEUE_TYPE><<<1, manage_thread_num, 0, ws.manage_stream>>>(
        ws.mlmq, g_ctx.global_exit
#if (TIME_SERIES_DIAG == true)
        , g_ctx.d_ts_samples, g_ctx.d_ts_count,
        g_ctx.d_active_warps, g_ctx.d_ts_proc, g_ctx.d_ts_casc
#endif
    );
    cudaError_t m_err = cudaGetLastError();
    if (m_err != cudaSuccess)
    {
        fprintf(stderr, "manage_block_kernel launch error: %s\n", cudaGetErrorString(m_err));
        exit(2);
    }

    work_block_kernel<QUEUE_TYPE><<<work_block_num, ALIGN_THREAD_PER_BLOCK + WARP_SIZE, total_shm_size, ws.work_stream>>>(
        g_ctx.m, g_ctx.nnz, g_ctx.RowPtr, g_ctx.ColIdx, g_ctx.edge_data, g_ctx.node_data,
        src, ws.mlmq, setup, qshm_size, nshm_size, g_ctx.global_exit,
        ws.global_work_count, ws.global_comp_count
#if (RCD_DIAG == true)
        , g_ctx.d_dist_opt, g_ctx.d_rcd, g_ctx.d_rcd_summary
#endif
#if (CYCLE_BREAKDOWN == true)
        , g_ctx.d_cb_records
#endif
#if (TIME_SERIES_DIAG == true)
        , g_ctx.d_active_warps, g_ctx.d_ts_proc, g_ctx.d_ts_casc
#endif
    );
    cudaError_t w_err = cudaGetLastError();
    if (w_err != cudaSuccess)
    {
        fprintf(stderr, "work_block_kernel launch error: %s\n", cudaGetErrorString(w_err));
        exit(2);
    }
    cudaDeviceSynchronize();
    g_last_solve_ms = mlmq_bench_ms() - t_solve0;
#endif

#if (WORK_COUNT == true)
    cudaMemcpy(&g_last_work_count, ws.global_work_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    cudaMemcpy(&g_last_comp_count, ws.global_comp_count, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
#endif

#if (RCD_DIAG == true)
    rcd_diag_summary sum = {};
    cudaMemcpy(&sum, g_ctx.d_rcd_summary, sizeof(rcd_diag_summary), cudaMemcpyDeviceToHost);
    unsigned long long sub_relax = sum.relax_total - sum.relax_optimal;
    unsigned long long casc_relax = sum.relax_rcd_2_5 + sum.relax_rcd_6_20 + sum.relax_rcd_21_100 + sum.relax_rcd_gt100;
    double mean_rcd = sub_relax ? (double)sum.rcd_sum / (double)sub_relax : 0.0;
    double casc_frac = sub_relax ? (double)casc_relax / (double)sub_relax : 0.0;
    double stale_rate = sum.pop_total ? (double)sum.pop_stale / (double)sum.pop_total : 0.0;
    double sub_pop_rate = sum.pop_total ? (double)sum.pop_suboptimal / (double)sum.pop_total : 0.0;
    printf("RCD_DIAG queue=%s pop_total=%llu pop_stale=%llu(%.4f) pop_subopt=%llu(%.4f) pop_opt=%llu "
           "relax_total=%llu relax_opt=%llu rcd_1=%llu rcd_2_5=%llu rcd_6_20=%llu rcd_21_100=%llu rcd_gt100=%llu "
           "casc_frac=%.4f mean_rcd=%.3f max_rcd=%llu\n",
           mlmq_type_to_name(setup.type),
           sum.pop_total, sum.pop_stale, stale_rate, sum.pop_suboptimal, sub_pop_rate, sum.pop_optimal,
           sum.relax_total, sum.relax_optimal, sum.relax_rcd_1, sum.relax_rcd_2_5,
           sum.relax_rcd_6_20, sum.relax_rcd_21_100, sum.relax_rcd_gt100,
           casc_frac, mean_rcd, sum.max_rcd);
#endif

#if (CYCLE_BREAKDOWN == true)
    std::vector<cycle_breakdown_record> cbs(work_block_num);
    cudaMemcpy(cbs.data(), g_ctx.d_cb_records, sizeof(cycle_breakdown_record) * work_block_num, cudaMemcpyDeviceToHost);
    unsigned long long s_rel = 0, s_l01 = 0, s_tr = 0, s_l2 = 0, s_idle = 0;
    for (int b = 0; b < work_block_num; ++b)
    {
        s_rel  += cbs[b].relax_cycles;
        s_l01  += cbs[b].l0_l1_cycles;
        s_tr   += cbs[b].transfer_cycles;
        s_l2   += cbs[b].l2_cycles;
        s_idle += cbs[b].idle_cycles;
    }
    double tot = (double)(s_rel + s_l01 + s_tr + s_l2 + s_idle);
    if (tot < 1.0) tot = 1.0;
    printf("CYCLE_BREAKDOWN queue=%s relax=%.4f l0_l1=%.4f transfer=%.4f l2=%.4f idle=%.4f "
           "raw_cycles=%llu,%llu,%llu,%llu,%llu\n",
           mlmq_type_to_name(setup.type),
           s_rel / tot, s_l01 / tot, s_tr / tot, s_l2 / tot, s_idle / tot,
           s_rel, s_l01, s_tr, s_l2, s_idle);
#endif

#if (TIME_SERIES_DIAG == true)
    unsigned int ts_n = 0;
    cudaMemcpy(&ts_n, g_ctx.d_ts_count, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    if (ts_n > TIME_SERIES_SLOTS) ts_n = TIME_SERIES_SLOTS;
    std::vector<time_series_sample> samples(ts_n);
    if (ts_n > 0)
        cudaMemcpy(samples.data(), g_ctx.d_ts_samples, sizeof(time_series_sample) * ts_n, cudaMemcpyDeviceToHost);
    printf("TIME_SERIES_BEGIN queue=%s samples=%u\n", mlmq_type_to_name(setup.type), ts_n);
    for (unsigned int k = 0; k < ts_n; ++k)
    {
        printf("TS %llu %u %u %u\n",
               samples[k].cycle, samples[k].active_warps,
               samples[k].processed_vertices, samples[k].cascade_relax);
    }
    printf("TIME_SERIES_END\n");
#endif
}

// ---------------------------------------------------------------------------
// Complete, bug-free 5x5 + SRMW + legacy queue dispatch (fixes Defect 1!)
// ---------------------------------------------------------------------------
int sssp_run_adaptive(int src, const graph_info &info)
{
    mlmq_setup setup;
    if (g_adaptive_mode == 1)
        setup.init_setup_adaptive(info);
    else if (g_adaptive_mode == 2)
        setup.init_setup_heuristic(info);
    else
        setup.init_setup();

    if (g_queue_override >= 0)
        setup.type = (mlmq_type)g_queue_override;
#if (L2_SRMW == true)
    setup.type = L1N_L2SRMW_DQ;
#endif

    if (g_delta_override > 0)
    {
        setup.s_l2_delta = (VALUE_TYPE)g_delta_override;
        setup.s_l1_near_far_delta = (VALUE_TYPE)g_delta_override;
        setup.s_l1_filter_delta = (VALUE_TYPE)g_delta_override;
    }
    if (g_l1_wb_override >= 0)
        setup.s_l1_wb = g_l1_wb_override;
    if (g_l1_cap_override > 0)
    {
        setup.s_l1_vector_size = g_l1_cap_override;
        setup.s_l1_SLF_size = g_l1_cap_override;
        setup.s_l1_near_far_size = g_l1_cap_override;
        setup.s_l1_filter_size = g_l1_cap_override;
    }
    if (g_l2_batch_override > 0)
    {
        setup.s_l2_batch_size = g_l2_batch_override;
        setup.s_min_read_gra = g_l2_batch_override;
    }
    if (g_bnum_override > 0) setup.s_BNUM = g_bnum_override;
    if (g_bmax_override > 0) setup.s_BUCKET_MAX = g_bmax_override;
    if (g_stickiness_override > 0) setup.s_l2_stickiness = g_stickiness_override;
    if (g_mq_num_override > 0) setup.s_l2_mq_num = g_mq_num_override;

    g_last_selector_infer_ms = setup.selector_infer_ms;
    g_last_selected_type = setup.type;
    g_last_selected_delta = (double)setup.s_l2_delta;

    switch (setup.type)
    {
        // --- M0: Centralized SRMW L2DQ ---
        case L1N_L2SRMW_DQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_srmw_delta_queue<NODE_TYPE>>>(src, setup);
            break;

        // --- L2DQ family (5 L1 policies) ---
        case L1N_L2DQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2DQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1NF_L2DQ:
            // FIXED Defect 1: previously instantiated l1_filter_queue!
            kernel_adaptive<ml_queue<NODE_TYPE, l1_near_far_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1FQ_L2DQ:
            // FIXED Defect 1: consistent l1_filter_queue across all L2 pairings!
            kernel_adaptive<ml_queue<NODE_TYPE, l1_filter_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1SLF_L2DQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_SLF_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;

        // --- L2V family (5 L1 policies) ---
        case L1N_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1NF_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_near_far_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1FQ_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_filter_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1SLF_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_SLF_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;

#ifndef MLMQ_DISABLE_HEAP_QUEUES
        // --- L2PQ (BGPQ Heap) family (5 L1 policies) ---
        case L1N_L2PQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_bgpq_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2PQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_bgpq_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1NF_L2PQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_near_far_queue<NODE_TYPE>, l2_bgpq_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1FQ_L2PQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_filter_queue<NODE_TYPE>, l2_bgpq_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1SLF_L2PQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_SLF_queue<NODE_TYPE>, l2_bgpq_queue<NODE_TYPE>>>(src, setup);
            break;

        // --- L2MPQ-RR family (5 L1 policies; FIXED Defect 1: L1V_L2MPQ uses l1_vector_queue!) ---
        case L1N_L2MPQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_multi_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2MPQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_multi_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1NF_L2MPQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_near_far_queue<NODE_TYPE>, l2_multi_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1FQ_L2MPQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_filter_queue<NODE_TYPE>, l2_multi_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1SLF_L2MPQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_SLF_queue<NODE_TYPE>, l2_multi_queue<NODE_TYPE>>>(src, setup);
            break;

        // --- L2MPQ-C2S (Choice-of-Two + Warp Stickiness) family (5 L1 policies) ---
        case L1N_L2MPQ_C2S:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_multi_queue_c2s<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2MPQ_C2S:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_multi_queue_c2s<NODE_TYPE>>>(src, setup);
            break;
        case L1NF_L2MPQ_C2S:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_near_far_queue<NODE_TYPE>, l2_multi_queue_c2s<NODE_TYPE>>>(src, setup);
            break;
        case L1FQ_L2MPQ_C2S:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_filter_queue<NODE_TYPE>, l2_multi_queue_c2s<NODE_TYPE>>>(src, setup);
            break;
        case L1SLF_L2MPQ_C2S:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_SLF_queue<NODE_TYPE>, l2_multi_queue_c2s<NODE_TYPE>>>(src, setup);
            break;
#endif

        // --- Legacy / auxiliary variants ---
        case L1HQ_L2V:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_hop_queue<NODE_TYPE>, l2_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1HQ_L2DQ:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_hop_queue<NODE_TYPE>, l2_delta_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1N_L2MV:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_multi_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1N_L2BV:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_none_queue<NODE_TYPE>, l2_batch_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        case L1V_L2BV:
            kernel_adaptive<ml_queue<NODE_TYPE, l1_vector_queue<NODE_TYPE>, l2_batch_vector_queue<NODE_TYPE>>>(src, setup);
            break;
        default:
            fprintf(stderr, "Unsupported MLMQ type: %d (%s)\n", (int)setup.type, mlmq_type_to_name(setup.type));
            return 2;
    }

    return 0;
}
