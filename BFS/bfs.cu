// E5-A: Fair Single-GPU Asynchronous Persistent BFS on MLMQ
// Reuses core/include/ml_queue.cuh unified Read/Write primitives with zero changes
// to core/. Guarantees exact shortest-hop distances via atomicMin under asynchronous
// execution, enabling fair head-to-head comparison against Gunrock Direction-Optimizing
// BFS and Atos Persistent Speculative BFS (addressing R1-M1 & R2-BFS).

#include "../SSSP/csr_graph.h"
#include "../SSSP/benchmark.h"
#include "../core/include/ml_queue.cuh"
#include <cub/cub.cuh>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <queue>
#include <string>
#include <unistd.h>
#include <vector>

#define GPU_MEMORY INT_MAX

#ifndef WORK_COUNT
#define WORK_COUNT false
#endif

#ifndef LARGEV
#define LARGEV 16
#endif

#ifndef UNIFIED_PERSISTENT_KERNEL
#define UNIFIED_PERSISTENT_KERNEL false
#endif

class bfs_node
{
public:
    int id = 0;
    VALUE_TYPE dist = 0;

    __device__ bool operator<(const bfs_node &b) { return dist < b.dist; }
    __device__ bool operator>(const bfs_node &b) { return dist > b.dist; }
    __device__ bool operator<=(const bfs_node &b) { return dist <= b.dist; }
    __device__ bool operator>=(const bfs_node &b) { return dist >= b.dist; }
    __host__ __device__ bfs_node &operator=(const int id_in) { id = id_in; dist = DIST_MAX; return *this; }
    __device__ bool filter() { return true; }
    __device__ VALUE_TYPE get_data() { return dist; }
    __host__ __device__ bfs_node(int id_in, VALUE_TYPE d_in) : id(id_in), dist(d_in) {}
    __host__ __device__ bfs_node() {}
};

mlmq_benchmark g_benchmark;

template <typename QUEUE_TYPE>
__device__ __forceinline__ void bfs_check_out(
    bfs_node *node_out, int &node_out_num, QUEUE_TYPE &mlmq,
    int bid, int wid, int lane_id, unsigned *debug_time)
{
    const int thresh = node_size;
    while (node_out_num > thresh)
    {
        int fill_num = mlq_min(thresh / 2, node_out_num);
        int ws = mlmq.write(node_out + node_out_num - fill_num, fill_num,
                            bid, wid, lane_id, debug_time);
        if (ws == WRITE_SUCCESS) node_out_num -= fill_num;
        __syncwarp();
    }
}

template <typename QUEUE_TYPE>
__device__ void bfs_process_batch(
    const int *RowPtr, const int *ColIdx, int *level,
    bfs_node *node_in, bfs_node *node_out, int &node_in_num,
    QUEUE_TYPE &mlmq, int edge_buf_offset_bytes,
    int bid, int wid, int lane_id, unsigned *debug_time
#if (WORK_COUNT == true)
    , unsigned long long &total_work, unsigned long long &total_edges_trav
#endif
)
{
    int node_out_num = 0;
    for (int i = 0; i < node_in_num; i += WARP_SIZE)
    {
        int src_v = 0;
        int i_idx = i + lane_id;
        if (i_idx < node_in_num)
            src_v = node_in[i_idx].id;

        int first_edge = 0, node_len = 0;
        if (src_v)
        {
            first_edge = RowPtr[src_v - 1];
            node_len = RowPtr[src_v] - first_edge;
        }
#if (WORK_COUNT == true)
        total_edges_trav += (unsigned long long)node_len;
#endif
        __syncwarp();

        // High-degree vertices: warp-cooperative traversal
        unsigned large_mask = __ballot_sync(FULL_MASK, node_len >= LARGEV);
        while (large_mask != 0u)
        {
            unsigned large_lane = find_ms_bit(large_mask);
            int large_st = __shfl_sync(FULL_MASK, first_edge, large_lane);
            int large_len = __shfl_sync(FULL_MASK, node_len, large_lane);
            int large_v = __shfl_sync(FULL_MASK, src_v, large_lane);

            for (int it = 0; it < large_len; it += WARP_SIZE)
            {
                bool upd = false;
                int idx = it + lane_id;
                int dst_v = 0;
                int new_lvl = 0;
                if (idx < large_len)
                {
                    dst_v = ColIdx[large_st + idx] + 1;
                    new_lvl = *((volatile int *)&level[large_v]) + 1;
                    if (new_lvl < *((volatile int *)&level[dst_v]))
                    {
                        int prev = atomicMin(&level[dst_v], new_lvl);
                        if (new_lvl < prev)
                        {
                            upd = true;
#if (WORK_COUNT == true)
                            total_work++;
#endif
                        }
                    }
                }
                __syncwarp();
                unsigned umask = __ballot_sync(FULL_MASK, upd);
                int unum = count_bit(umask);
                if (unum > 0)
                {
                    int upos = node_out_num + count_bit(set_bits(umask, 0, lane_id, 32));
                    node_out_num += unum;
                    if (upd) node_out[upos] = bfs_node(dst_v, new_lvl);
                    __syncwarp();
                    bfs_check_out<QUEUE_TYPE>(node_out, node_out_num, mlmq, bid, wid, lane_id, debug_time);
                }
            }
            large_mask = set_bits(large_mask, 0, large_lane, 1);
        }
        if (node_len >= LARGEV) node_len = 0;
        __syncwarp();

        // Low-degree vertices: WarpScan edge-centric load balancing
        extern __shared__ int s[];
        int *edge_lane_buf = s + edge_buf_offset_bytes / (int)sizeof(int);
        int nl_st = wid * LARGEV * WARP_SIZE;

        typedef cub::WarpScan<int> WarpScan;
        __shared__ typename WarpScan::TempStorage temp_storage[WARP_NUM_PER_BLOCK];
        int edge_offset = 0, total_edges = 0;
        WarpScan(temp_storage[wid]).ExclusiveSum(node_len, edge_offset, total_edges);

        for (int e = edge_offset; e < edge_offset + node_len; ++e)
            edge_lane_buf[nl_st + e] = lane_id;
        __syncwarp();

        for (int it = 0; it < total_edges; it += WARP_SIZE)
        {
            int eidx = it + lane_id;
            int leader = (eidx < total_edges) ? edge_lane_buf[nl_st + eidx] : 0;
            int l_off = __shfl_sync(FULL_MASK, edge_offset, leader);
            int l_st = __shfl_sync(FULL_MASK, first_edge, leader);
            int l_v = __shfl_sync(FULL_MASK, src_v, leader);

            bool upd = false;
            int dst_v = 0;
            int new_lvl = 0;
            if (eidx < total_edges)
            {
                dst_v = ColIdx[l_st + (eidx - l_off)] + 1;
                new_lvl = *((volatile int *)&level[l_v]) + 1;
                if (new_lvl < *((volatile int *)&level[dst_v]))
                {
                    int prev = atomicMin(&level[dst_v], new_lvl);
                    if (new_lvl < prev)
                    {
                        upd = true;
#if (WORK_COUNT == true)
                        total_work++;
#endif
                    }
                }
            }
            __syncwarp();
            unsigned umask = __ballot_sync(FULL_MASK, upd);
            int unum = count_bit(umask);
            if (unum > 0)
            {
                int upos = node_out_num + count_bit(set_bits(umask, 0, lane_id, 32));
                node_out_num += unum;
                if (upd) node_out[upos] = bfs_node(dst_v, new_lvl);
                __syncwarp();
                bfs_check_out<QUEUE_TYPE>(node_out, node_out_num, mlmq, bid, wid, lane_id, debug_time);
            }
        }
    }

    while (node_out_num > 0)
    {
        int fill_num = node_out_num;
        int ws = mlmq.write(node_out, fill_num, bid, wid, lane_id, debug_time);
        if (ws == WRITE_SUCCESS) node_out_num -= fill_num;
        __syncwarp();
    }
    node_in_num = 0;
}

template <typename QUEUE_TYPE>
__global__ void bfs_manage_kernel(QUEUE_TYPE mlmq, int *global_exit)
{
    int local_wid = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    __shared__ int manager_end;
    if (!local_wid && !lane_id)
    {
        manager_end = 0;
        while (!*((volatile int *)mlmq.run_begin)) __threadfence();
    }
    __syncthreads();

    int n_mgr = mlmq.manage_warp_num();
    if (local_wid == 0)
    {
        while (!*((volatile int *)&manager_end))
        {
            if (!lane_id && mlmq.get_global_queue_size() == 0)
            {
                manager_end = 1;
                *global_exit = 1;
                __threadfence();
            }
            __syncwarp();
        }
    }
    else if (local_wid <= n_mgr)
    {
        while (!*((volatile int *)&manager_end))
            mlmq.l2_manager(local_wid - 1, lane_id);
    }
}

template <typename QUEUE_TYPE>
__global__ void bfs_work_kernel(
    const int *RowPtr, const int *ColIdx, int *level, int src,
    QUEUE_TYPE mlmq, mlmq_setup setup, int qshm_size, int nshm_size,
    int *global_exit, unsigned long long *global_work, unsigned long long *global_edges)
{
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid / WARP_SIZE;
    int global_wid = bid * WARP_NUM_PER_BLOCK + wid;
    int lane_id = tid % WARP_SIZE;

    __shared__ volatile bool local_exit;
    extern __shared__ int s[];
    bfs_node *node_buf = (bfs_node *)(s + qshm_size / (int)sizeof(int));
    bfs_node *node_in = node_buf + 2 * node_size * wid;
    bfs_node *node_out = node_buf + 2 * node_size * WARP_NUM_PER_BLOCK + wid * node_size * 2;

    if (tid < THREAD_NUM_PER_BLOCK)
        mlmq.init_device(bid, wid, lane_id, setup);
    else if (tid == THREAD_NUM_PER_BLOCK)
        local_exit = false;
    __syncthreads();

    if (tid >= THREAD_NUM_PER_BLOCK + WARP_SIZE) return;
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
    if (global_wid == 0)
    {
        if (!lane_id) level[src + 1] = 0;
        node_in[0] = bfs_node(src + 1, 0);
        int wn = 1;
        __syncwarp();
        mlmq.write_through(node_in, wn, bid, wid, lane_id, debug_time);
        __threadfence();
        if (!lane_id) *(mlmq.run_begin) = 1;
        __threadfence();
    }
    else
    {
        while (!*((volatile int *)mlmq.run_begin)) __threadfence();
    }

    int node_in_num = 0;
    int on_the_fly_num = 0;
#if (WORK_COUNT == true)
    unsigned long long total_work = 0, total_edges = 0;
#endif

    while (!local_exit)
    {
        if (node_in_num == 0)
        {
            mlmq.read(node_in, node_in_num, on_the_fly_num, bid, wid, lane_id, debug_time);
            __syncwarp();
            on_the_fly_num = __shfl_sync(FULL_MASK, on_the_fly_num, 0);
        }
        if (node_in_num > 0)
        {
            bfs_process_batch<QUEUE_TYPE>(
                RowPtr, ColIdx, level, node_in, node_out, node_in_num,
                mlmq, qshm_size + nshm_size, bid, wid, lane_id, debug_time
#if (WORK_COUNT == true)
                , total_work, total_edges
#endif
            );
        }
        if (on_the_fly_num && mlmq.get_local_queue_size(wid) == 0)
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

#if (WORK_COUNT == true)
    for (int off = 16; off > 0; off >>= 1)
    {
        total_work += __shfl_down_sync(FULL_MASK, total_work, off);
        total_edges += __shfl_down_sync(FULL_MASK, total_edges, off);
    }
    if (!lane_id)
    {
        atomicAdd(global_work, total_work);
        atomicAdd(global_edges, total_edges);
    }
#endif
}

__global__ void init_level_kernel(int *level, int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n) level[idx] = DIST_MAX;
}

static void bfs_cpu_ref(int m, const int *RowPtr, const int *ColIdx, int src,
                        std::vector<int> &lvl, unsigned long long &opt_edges)
{
    lvl.assign(m, DIST_MAX);
    lvl[src] = 0;
    std::queue<int> q;
    q.push(src);
    opt_edges = 0;
    while (!q.empty())
    {
        int u = q.front();
        q.pop();
        opt_edges += (unsigned long long)(RowPtr[u + 1] - RowPtr[u]);
        for (int e = RowPtr[u]; e < RowPtr[u + 1]; ++e)
        {
            int v = ColIdx[e];
            if (lvl[v] == DIST_MAX)
            {
                lvl[v] = lvl[u] + 1;
                q.push(v);
            }
        }
    }
}

template <typename QUEUE_TYPE>
static int run_bfs_typed(const CSRGraphTy &g, int *d_row, int *d_col, int *d_level, int *d_exit,
                         int src, mlmq_setup setup, const std::vector<int> &ref,
                         unsigned long long opt_edges, bool check_ref, int warmups, int repeats)
{
    QUEUE_TYPE mlmq;
    bfs_node init_lim(0, DIST_MAX);
    if (mlmq.init_host(GPU_MEMORY, init_lim, setup) != INIT_SUCCESS) return 2;

    cudaStream_t ms, ws;
    cudaStreamCreate(&ms);
    cudaStreamCreate(&ws);

    unsigned long long *d_work = nullptr, *d_edges = nullptr;
    cudaMalloc(&d_work, sizeof(unsigned long long));
    cudaMalloc(&d_edges, sizeof(unsigned long long));

    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int max_blk = prop.multiProcessorCount - 1;
    if (max_blk < 1) max_blk = 1;
    int work_blocks = bench_env_int("MLMQ_WORK_BLOCKS", max_blk, 1, max_blk);

    int qshm = (mlmq.get_shm_size() + 1023) / 1024 * 1024;
    int nshm = ((node_size < WARP_SIZE ? WARP_SIZE : node_size) * WARP_NUM_PER_BLOCK * 4) * (int)sizeof(bfs_node);
    int rshm = LARGEV * WARP_SIZE * WARP_NUM_PER_BLOCK * (int)sizeof(int);
    int total_shm = (qshm + nshm + rshm + 1023) / 1024 * 1024;
    cudaFuncSetAttribute(bfs_work_kernel<QUEUE_TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, total_shm);

    std::vector<int> h_lvl(g.nnodes);
    int failures = 0;

    for (int s = 0; s < warmups + repeats; ++s)
    {
        init_level_kernel<<<(g.nnodes + 256) / 256, 256>>>(d_level, g.nnodes);
        cudaMemset(d_exit, 0, sizeof(int));
        cudaMemset(d_work, 0, sizeof(unsigned long long));
        cudaMemset(d_edges, 0, sizeof(unsigned long long));
        mlmq.reinit_host(GPU_MEMORY, init_lim, setup);
        cudaDeviceSynchronize();

        double t0 = mlmq_bench_ms();
        bfs_manage_kernel<QUEUE_TYPE><<<1, WARP_SIZE * (1 + mlmq.manage_warp_num()), 0, ms>>>(mlmq, d_exit);
        bfs_work_kernel<QUEUE_TYPE><<<work_blocks, ALIGN_THREAD_PER_BLOCK + WARP_SIZE, total_shm, ws>>>(
            d_row, d_col, d_level, src, mlmq, setup, qshm, nshm, d_exit, d_work, d_edges);
        cudaDeviceSynchronize();
        double solve_ms = mlmq_bench_ms() - t0;

        unsigned long long h_work = 0, h_edges = 0;
        cudaMemcpy(&h_work, d_work, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_edges, d_edges, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_lvl.data(), d_level + 1, sizeof(int) * g.nnodes, cudaMemcpyDeviceToHost);

        int errs = 0;
        if (check_ref)
        {
            for (int i = 0; i < g.nnodes; ++i)
                if (h_lvl[i] != ref[i]) errs++;
            if (errs > 0) failures++;
        }

        printf("BFS_SAMPLE src=%d sample=%d warmup=%d queue=%s delta=%d solve_ms=%.6f "
               "work=%llu edges=%llu opt_edges=%llu correct=%d\n",
               src, s, s < warmups ? 1 : 0, mlmq_type_to_name(setup.type), (int)setup.s_l2_delta,
               solve_ms, h_work, h_edges, opt_edges, errs == 0 ? 1 : 0);
    }

    cudaFree(d_work);
    cudaFree(d_edges);
    cudaStreamDestroy(ms);
    cudaStreamDestroy(ws);
    return failures == 0 ? 0 : 1;
}

int main(int argc, char *argv[])
{
    const char *input = nullptr;
    const char *qname = "L1V_L2V";
    int src = 0, delta = 2, wb = 2;
    bool skip_ref = false;

    int ch;
    while ((ch = getopt(argc, argv, "i:q:r:d:w:X")) != -1)
    {
        switch (ch)
        {
            case 'i': input = optarg; break;
            case 'q': qname = optarg; break;
            case 'r': src = atoi(optarg); break;
            case 'd': delta = atoi(optarg); break;
            case 'w': wb = atoi(optarg); break;
            case 'X': skip_ref = true; break;
        }
    }
    if (!input)
    {
        fprintf(stderr, "Usage: %s -i <graph.gr> [-q L1V_L2V|L1SLF_L2V|L1V_L2DQ|L1SLF_L2DQ|L1N_L2V] [-r src] [-d delta] [-w wb] [-X]\n", argv[0]);
        return 2;
    }

    CSRGraphTy g;
    float ad = 0, aw = 0;
    g.read(const_cast<char *>(input), ad, aw);

    std::vector<int> ref;
    unsigned long long opt_edges = 0;
    if (!skip_ref)
        bfs_cpu_ref(g.nnodes, g.row_start, g.edge_dst, src, ref, opt_edges);

    cudaSetDevice(0);
    int *d_row = nullptr, *d_col = nullptr, *d_level = nullptr, *d_exit = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row, sizeof(int) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_col, sizeof(int) * g.nedges));
    CUDA_CHECK(cudaMalloc(&d_level, sizeof(int) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_exit, sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_row, g.row_start, sizeof(int) * (g.nnodes + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_col, g.edge_dst, sizeof(int) * g.nedges, cudaMemcpyHostToDevice));

    mlmq_setup setup;
    setup.init_setup();
    int qt = mlmq_type_from_name(qname);
    if (qt < 0) { fprintf(stderr, "Unknown queue: %s\n", qname); return 2; }
    setup.type = (mlmq_type)qt;
    setup.s_l2_delta = delta;
    setup.s_l1_near_far_delta = delta;
    setup.s_l1_filter_delta = delta;
    setup.s_l1_wb = wb;

    const char *bench_env = std::getenv("MLMQ_BENCH");
    bool bench = bench_env && std::string(bench_env) == "1";
    int warmups = bench ? bench_env_int("BENCH_WARMUPS", 1, 0, 100) : 0;
    int repeats = bench ? bench_env_int("BENCH_REPEATS", 5, 1, 100) : 1;

    int rc = 0;
    switch (setup.type)
    {
        case L1N_L2V:    rc = run_bfs_typed<ml_queue<bfs_node, l1_none_queue<bfs_node>, l2_vector_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        case L1V_L2V:    rc = run_bfs_typed<ml_queue<bfs_node, l1_vector_queue<bfs_node>, l2_vector_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        case L1SLF_L2V:  rc = run_bfs_typed<ml_queue<bfs_node, l1_SLF_queue<bfs_node>, l2_vector_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        case L1N_L2DQ:   rc = run_bfs_typed<ml_queue<bfs_node, l1_none_queue<bfs_node>, l2_delta_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        case L1V_L2DQ:   rc = run_bfs_typed<ml_queue<bfs_node, l1_vector_queue<bfs_node>, l2_delta_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        case L1SLF_L2DQ: rc = run_bfs_typed<ml_queue<bfs_node, l1_SLF_queue<bfs_node>, l2_delta_queue<bfs_node>>>(g, d_row, d_col, d_level, d_exit, src, setup, ref, opt_edges, !skip_ref, warmups, repeats); break;
        default:
            fprintf(stderr, "BFS queue %s not enabled in switch\n", qname);
            rc = 2;
    }

    cudaFree(d_row);
    cudaFree(d_col);
    cudaFree(d_level);
    cudaFree(d_exit);
    return rc;
}
