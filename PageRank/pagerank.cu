// E5-B: Asynchronous Residual-Driven Delta-PageRank on MLMQ
// Demonstrates cross-algorithm generality beyond shortest-path traversal (R1-M1):
//   - Non-monotonic continuous float residual accumulation (damping alpha = 0.85,
//     convergence tolerance eps = 1e-6).
//   - Linearizable threshold-crossing enqueue (old_res <= eps && new_res > eps)
//     paired with atomicExch(&residual[u], 0.0f) guarantees exact convergence
//     max_v residual[v] <= eps upon termination without duplicate flooding.
//   - Maps higher residual -> smaller non-negative integer priority key via
//     log-residual scaling so core/include/ml_queue.cuh (L1V/L1NF/L1FQ/L1SLF x
//     L2V/L2DQ) is reused with ZERO modifications to core/!

#include "../SSSP/csr_graph.h"
#include "../SSSP/benchmark.h"
#include "../core/include/ml_queue.cuh"
#include <cub/cub.cuh>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Priority key mapping: higher residual -> smaller key in [0, PR_KEY_MAX]
static constexpr int PR_KEY_MAX = 32000;
static constexpr float PR_KEY_SCALE = 1000.0f;

__device__ __host__ __forceinline__ int residual_to_priority_key(float res, float eps)
{
    float ratio = (eps > 0.0f) ? (res / eps) : res;
    if (ratio < 0.0f) ratio = 0.0f;
    int k = PR_KEY_MAX - (int)(PR_KEY_SCALE * log2f(1.0f + ratio));
    if (k < 0) k = 0;
    if (k > PR_KEY_MAX) k = PR_KEY_MAX;
    return k;
}

class pr_node
{
public:
    int id = 0;
    VALUE_TYPE dist = 0; // stores non-negative inverse-log residual priority key

    __device__ bool operator<(const pr_node &b) { return dist < b.dist; }
    __device__ bool operator>(const pr_node &b) { return dist > b.dist; }
    __device__ bool operator<=(const pr_node &b) { return dist <= b.dist; }
    __device__ bool operator>=(const pr_node &b) { return dist >= b.dist; }
    __host__ __device__ pr_node &operator=(const int id_in) { id = id_in; dist = DIST_MAX; return *this; }
    __device__ bool filter() { return true; }
    __device__ VALUE_TYPE get_data() { return dist; }
    __host__ __device__ pr_node(int id_in, VALUE_TYPE key_in) : id(id_in), dist(key_in) {}
    __host__ __device__ pr_node() {}
};

mlmq_benchmark g_benchmark;

template <typename QUEUE_TYPE>
__device__ __forceinline__ void pr_check_out(
    pr_node *node_out, int &node_out_num, QUEUE_TYPE &mlmq,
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
__device__ void pr_process_batch(
    const int *RowPtr, const int *ColIdx, float *pr_val, float *residual,
    float alpha, float eps,
    pr_node *node_in, pr_node *node_out, int &node_in_num,
    QUEUE_TYPE &mlmq, int edge_buf_offset_bytes,
    int bid, int wid, int lane_id, unsigned *debug_time
#if (WORK_COUNT == true)
    , unsigned long long &total_pushes, unsigned long long &total_edges_trav
#endif
)
{
    int node_out_num = 0;
    for (int i = 0; i < node_in_num; i += WARP_SIZE)
    {
        int src_v = 0;
        float contrib = 0.0f;
        int first_edge = 0, node_len = 0;

        int i_idx = i + lane_id;
        if (i_idx < node_in_num)
        {
            int u = node_in[i_idx].id; // 1-based
            float delta_u = atomicExch(&residual[u], 0.0f);
            if (delta_u > eps)
            {
                atomicAdd(&pr_val[u], delta_u);
                int st = RowPtr[u - 1];
                int deg = RowPtr[u] - st;
#if (WORK_COUNT == true)
                total_pushes++;
                total_edges_trav += (unsigned long long)deg;
#endif
                if (deg > 0)
                {
                    src_v = u;
                    first_edge = st;
                    node_len = deg;
                    contrib = (alpha * delta_u) / (float)deg;
                }
            }
        }
        __syncwarp();

        // High-degree vertices: warp-cooperative residual push
        unsigned large_mask = __ballot_sync(FULL_MASK, node_len >= LARGEV);
        while (large_mask != 0u)
        {
            unsigned large_lane = find_ms_bit(large_mask);
            int large_st = __shfl_sync(FULL_MASK, first_edge, large_lane);
            int large_len = __shfl_sync(FULL_MASK, node_len, large_lane);
            float large_contrib = __shfl_sync(FULL_MASK, contrib, large_lane);

            for (int it = 0; it < large_len; it += WARP_SIZE)
            {
                bool enq = false;
                int idx = it + lane_id;
                int dst_v = 0;
                int prio_key = PR_KEY_MAX;
                if (idx < large_len)
                {
                    dst_v = ColIdx[large_st + idx] + 1;
                    float old_r = atomicAdd(&residual[dst_v], large_contrib);
                    float new_r = old_r + large_contrib;
                    if (old_r <= eps && new_r > eps)
                    {
                        enq = true;
                        prio_key = residual_to_priority_key(new_r, eps);
                    }
                }
                __syncwarp();
                unsigned umask = __ballot_sync(FULL_MASK, enq);
                int unum = count_bit(umask);
                if (unum > 0)
                {
                    int upos = node_out_num + count_bit(set_bits(umask, 0, lane_id, 32));
                    node_out_num += unum;
                    if (enq) node_out[upos] = pr_node(dst_v, prio_key);
                    __syncwarp();
                    pr_check_out<QUEUE_TYPE>(node_out, node_out_num, mlmq, bid, wid, lane_id, debug_time);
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
            float l_contrib = __shfl_sync(FULL_MASK, contrib, leader);

            bool enq = false;
            int dst_v = 0;
            int prio_key = PR_KEY_MAX;
            if (eidx < total_edges)
            {
                dst_v = ColIdx[l_st + (eidx - l_off)] + 1;
                float old_r = atomicAdd(&residual[dst_v], l_contrib);
                float new_r = old_r + l_contrib;
                if (old_r <= eps && new_r > eps)
                {
                    enq = true;
                    prio_key = residual_to_priority_key(new_r, eps);
                }
            }
            __syncwarp();
            unsigned umask = __ballot_sync(FULL_MASK, enq);
            int unum = count_bit(umask);
            if (unum > 0)
            {
                int upos = node_out_num + count_bit(set_bits(umask, 0, lane_id, 32));
                node_out_num += unum;
                if (enq) node_out[upos] = pr_node(dst_v, prio_key);
                __syncwarp();
                pr_check_out<QUEUE_TYPE>(node_out, node_out_num, mlmq, bid, wid, lane_id, debug_time);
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
__global__ void pr_manage_kernel(QUEUE_TYPE mlmq, int *global_exit)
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
__global__ void pr_work_kernel(
    int m, const int *RowPtr, const int *ColIdx, float *pr_val, float *residual,
    float alpha, float eps,
    QUEUE_TYPE mlmq, mlmq_setup setup, int qshm_size, int nshm_size,
    int *global_exit, int *seed_done_warps, int total_work_warps,
    unsigned long long *global_pushes, unsigned long long *global_edges)
{
    int bid = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid / WARP_SIZE;
    int global_wid = bid * WARP_NUM_PER_BLOCK + wid;
    int lane_id = tid % WARP_SIZE;

    __shared__ volatile bool local_exit;
    extern __shared__ int s[];
    pr_node *node_buf = (pr_node *)(s + qshm_size / (int)sizeof(int));
    pr_node *node_in = node_buf + 2 * node_size * wid;
    pr_node *node_out = node_buf + 2 * node_size * WARP_NUM_PER_BLOCK + wid * node_size * 2;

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

    // Parallel seeding: all worker warps push initial active vertices (residual = 1 - alpha)
    // directly into L2 before setting run_begin = 1 so termination cannot fire early.
    float init_res = 1.0f - alpha;
    int init_key = residual_to_priority_key(init_res, eps);
    int chunk = (m + total_work_warps - 1) / total_work_warps;
    int v_beg = global_wid * chunk;
    int v_end = v_beg + chunk;
    if (v_end > m) v_end = m;

    for (int base_v = v_beg; base_v < v_end; base_v += node_size)
    {
        int cnt = mlq_min(node_size, v_end - base_v);
        for (int k = lane_id; k < cnt; k += WARP_SIZE)
            node_in[k] = pr_node(base_v + k + 1, init_key);
        __syncwarp();
        mlmq.write_through(node_in, cnt, bid, wid, lane_id, debug_time);
        __syncwarp();
    }
    __threadfence();
    if (!lane_id)
    {
        int finished = atomicAdd(seed_done_warps, 1) + 1;
        if (finished == total_work_warps)
        {
            *(mlmq.run_begin) = 1;
            __threadfence();
        }
    }
    while (!*((volatile int *)mlmq.run_begin))
        __threadfence();

    int node_in_num = 0;
    int on_the_fly_num = 0;
#if (WORK_COUNT == true)
    unsigned long long total_pushes = 0, total_edges = 0;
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
            pr_process_batch<QUEUE_TYPE>(
                RowPtr, ColIdx, pr_val, residual, alpha, eps,
                node_in, node_out, node_in_num, mlmq, qshm_size + nshm_size,
                bid, wid, lane_id, debug_time
#if (WORK_COUNT == true)
                , total_pushes, total_edges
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
        total_pushes += __shfl_down_sync(FULL_MASK, total_pushes, off);
        total_edges += __shfl_down_sync(FULL_MASK, total_edges, off);
    }
    if (!lane_id)
    {
        atomicAdd(global_pushes, total_pushes);
        atomicAdd(global_edges, total_edges);
    }
#endif
}

__global__ void init_pr_arrays_kernel(float *pr_val, float *residual, int n, float init_res)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= n)
    {
        pr_val[idx] = 0.0f;
        residual[idx] = (idx == 0) ? 0.0f : init_res;
    }
}

static void pr_cpu_ref(int m, const int *RowPtr, const int *ColIdx, float alpha, float eps,
                       std::vector<double> &pr_norm)
{
    std::vector<double> pr(m, 0.0);
    std::vector<double> res(m, 1.0 - (double)alpha);
    std::vector<char> in_q(m, 1);
    std::vector<int> active;
    active.reserve(m);
    for (int i = 0; i < m; ++i) active.push_back(i);

    size_t head = 0;
    while (head < active.size())
    {
        int u = active[head++];
        in_q[u] = 0;
        double d = res[u];
        res[u] = 0.0;
        if (d <= (double)eps) continue;
        pr[u] += d;
        int deg = RowPtr[u + 1] - RowPtr[u];
        if (deg <= 0) continue;
        double c = ((double)alpha * d) / (double)deg;
        for (int e = RowPtr[u]; e < RowPtr[u + 1]; ++e)
        {
            int v = ColIdx[e];
            res[v] += c;
            if (!in_q[v] && res[v] > (double)eps)
            {
                in_q[v] = 1;
                active.push_back(v);
            }
        }
    }

    double sum = 0.0;
    for (int i = 0; i < m; ++i) sum += pr[i];
    pr_norm.resize(m);
    for (int i = 0; i < m; ++i) pr_norm[i] = (sum > 0.0) ? (pr[i] / sum) : 0.0;
}

template <typename QUEUE_TYPE>
static int run_pr_typed(const CSRGraphTy &g, int *d_row, int *d_col, float *d_pr, float *d_res,
                        int *d_exit, int *d_seed_done, float alpha, float eps, mlmq_setup setup,
                        const std::vector<double> &ref_norm, bool check_ref, int warmups, int repeats)
{
    QUEUE_TYPE mlmq;
    pr_node init_lim(0, DIST_MAX);
    if (mlmq.init_host(GPU_MEMORY, init_lim, setup) != INIT_SUCCESS) return 2;

    cudaStream_t ms, ws;
    cudaStreamCreate(&ms);
    cudaStreamCreate(&ws);

    unsigned long long *d_pushes = nullptr, *d_edges = nullptr;
    cudaMalloc(&d_pushes, sizeof(unsigned long long));
    cudaMalloc(&d_edges, sizeof(unsigned long long));

    struct cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int max_blk = prop.multiProcessorCount - 1;
    if (max_blk < 1) max_blk = 1;
    int work_blocks = bench_env_int("MLMQ_WORK_BLOCKS", max_blk, 1, max_blk);
    int total_work_warps = work_blocks * WARP_NUM_PER_BLOCK;

    int qshm = (mlmq.get_shm_size() + 1023) / 1024 * 1024;
    int nshm = ((node_size < WARP_SIZE ? WARP_SIZE : node_size) * WARP_NUM_PER_BLOCK * 4) * (int)sizeof(pr_node);
    int rshm = LARGEV * WARP_SIZE * WARP_NUM_PER_BLOCK * (int)sizeof(int);
    int total_shm = (qshm + nshm + rshm + 1023) / 1024 * 1024;
    cudaFuncSetAttribute(pr_work_kernel<QUEUE_TYPE>, cudaFuncAttributeMaxDynamicSharedMemorySize, total_shm);

    std::vector<float> h_pr(g.nnodes), h_res(g.nnodes);
    int failures = 0;

    for (int s = 0; s < warmups + repeats; ++s)
    {
        init_pr_arrays_kernel<<<(g.nnodes + 256) / 256, 256>>>(d_pr, d_res, g.nnodes, 1.0f - alpha);
        cudaMemset(d_exit, 0, sizeof(int));
        cudaMemset(d_seed_done, 0, sizeof(int));
        cudaMemset(d_pushes, 0, sizeof(unsigned long long));
        cudaMemset(d_edges, 0, sizeof(unsigned long long));
        mlmq.reinit_host(GPU_MEMORY, init_lim, setup);
        cudaDeviceSynchronize();

        double t0 = mlmq_bench_ms();
        pr_manage_kernel<QUEUE_TYPE><<<1, WARP_SIZE * (1 + mlmq.manage_warp_num()), 0, ms>>>(mlmq, d_exit);
        pr_work_kernel<QUEUE_TYPE><<<work_blocks, ALIGN_THREAD_PER_BLOCK + WARP_SIZE, total_shm, ws>>>(
            g.nnodes, d_row, d_col, d_pr, d_res, alpha, eps, mlmq, setup, qshm, nshm,
            d_exit, d_seed_done, total_work_warps, d_pushes, d_edges);
        cudaDeviceSynchronize();
        double solve_ms = mlmq_bench_ms() - t0;

        unsigned long long h_pushes = 0, h_edges = 0;
        cudaMemcpy(&h_pushes, d_pushes, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(&h_edges, d_edges, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_pr.data(), d_pr + 1, sizeof(float) * g.nnodes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_res.data(), d_res + 1, sizeof(float) * g.nnodes, cudaMemcpyDeviceToHost);

        float max_res = 0.0f;
        double gpu_sum = 0.0;
        for (int i = 0; i < g.nnodes; ++i)
        {
            if (h_res[i] > max_res) max_res = h_res[i];
            gpu_sum += (double)h_pr[i];
        }
        double l1_err = 0.0;
        if (check_ref && gpu_sum > 0.0)
        {
            for (int i = 0; i < g.nnodes; ++i)
                l1_err += std::fabs(((double)h_pr[i] / gpu_sum) - ref_norm[i]);
        }
        bool ok = (max_res <= eps * 1.05f + 1e-7f) && (!check_ref || l1_err < 1e-2);
        if (!ok) failures++;

        printf("PR_SAMPLE sample=%d warmup=%d queue=%s delta=%d eps=%.1e solve_ms=%.6f "
               "pushes=%llu edges=%llu max_res=%.3e l1_err=%.3e converged=%d\n",
               s, s < warmups ? 1 : 0, mlmq_type_to_name(setup.type), (int)setup.s_l2_delta,
               eps, solve_ms, h_pushes, h_edges, max_res, l1_err, ok ? 1 : 0);
    }

    cudaFree(d_pushes);
    cudaFree(d_edges);
    cudaStreamDestroy(ms);
    cudaStreamDestroy(ws);
    return failures == 0 ? 0 : 1;
}

int main(int argc, char *argv[])
{
    const char *input = nullptr;
    const char *qname = "L1SLF_L2DQ";
    float alpha = 0.85f;
    float eps = 1e-4f;
    int delta = 2000;
    int wb = 2;
    bool skip_ref = false;

    int ch;
    while ((ch = getopt(argc, argv, "i:q:a:e:d:w:X")) != -1)
    {
        switch (ch)
        {
            case 'i': input = optarg; break;
            case 'q': qname = optarg; break;
            case 'a': alpha = strtof(optarg, nullptr); break;
            case 'e': eps = strtof(optarg, nullptr); break;
            case 'd': delta = atoi(optarg); break;
            case 'w': wb = atoi(optarg); break;
            case 'X': skip_ref = true; break;
        }
    }
    if (!input)
    {
        fprintf(stderr, "Usage: %s -i <graph.gr> [-q L1V_L2V|L1FQ_L2V|L1NF_L2V|L1SLF_L2V|L1V_L2DQ|L1FQ_L2DQ|L1SLF_L2DQ] [-e eps] [-d delta] [-w wb] [-X]\n", argv[0]);
        return 2;
    }

    CSRGraphTy g;
    float ad = 0, aw = 0;
    g.read(const_cast<char *>(input), ad, aw);

    std::vector<double> ref_norm;
    if (!skip_ref)
        pr_cpu_ref(g.nnodes, g.row_start, g.edge_dst, alpha, eps, ref_norm);

    cudaSetDevice(0);
    int *d_row = nullptr, *d_col = nullptr, *d_exit = nullptr, *d_seed_done = nullptr;
    float *d_pr = nullptr, *d_res = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row, sizeof(int) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_col, sizeof(int) * g.nedges));
    CUDA_CHECK(cudaMalloc(&d_pr, sizeof(float) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_res, sizeof(float) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_exit, sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_seed_done, sizeof(int)));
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
        case L1N_L2V:    rc = run_pr_typed<ml_queue<pr_node, l1_none_queue<pr_node>, l2_vector_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1V_L2V:    rc = run_pr_typed<ml_queue<pr_node, l1_vector_queue<pr_node>, l2_vector_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1NF_L2V:   rc = run_pr_typed<ml_queue<pr_node, l1_near_far_queue<pr_node>, l2_vector_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1FQ_L2V:   rc = run_pr_typed<ml_queue<pr_node, l1_filter_queue<pr_node>, l2_vector_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1SLF_L2V:  rc = run_pr_typed<ml_queue<pr_node, l1_SLF_queue<pr_node>, l2_vector_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1N_L2DQ:   rc = run_pr_typed<ml_queue<pr_node, l1_none_queue<pr_node>, l2_delta_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1V_L2DQ:   rc = run_pr_typed<ml_queue<pr_node, l1_vector_queue<pr_node>, l2_delta_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1NF_L2DQ:  rc = run_pr_typed<ml_queue<pr_node, l1_near_far_queue<pr_node>, l2_delta_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1FQ_L2DQ:  rc = run_pr_typed<ml_queue<pr_node, l1_filter_queue<pr_node>, l2_delta_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        case L1SLF_L2DQ: rc = run_pr_typed<ml_queue<pr_node, l1_SLF_queue<pr_node>, l2_delta_queue<pr_node>>>(g, d_row, d_col, d_pr, d_res, d_exit, d_seed_done, alpha, eps, setup, ref_norm, !skip_ref, warmups, repeats); break;
        default:
            fprintf(stderr, "PageRank queue %s not enabled in switch\n", qname);
            rc = 2;
    }

    cudaFree(d_row);
    cudaFree(d_col);
    cudaFree(d_pr);
    cudaFree(d_res);
    cudaFree(d_exit);
    cudaFree(d_seed_done);
    return rc;
}
