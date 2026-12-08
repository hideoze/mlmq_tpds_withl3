#include "common.h"
#include "supplement_oracle.h"
#include "csr_graph.h"
#include "graph_info.h"
#include "paras.h"
#include "sssp.cuh"
#include "benchmark.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <queue>
#include <string>
#include <vector>

extern int sssp_init(int m_in, int nnz_in, int *RowPtr_d, int *ColIdx_d, VALUE_TYPE *edge_data_d);
extern int sssp_run_adaptive(int src, const graph_info &info);
extern int sssp_cp_data(VALUE_TYPE *node_data_h);
#if (RCD_DIAG == true)
extern void sssp_upload_oracle(const VALUE_TYPE *dist_opt_0based, int m);
#endif

extern int g_delta_override;
extern int g_queue_override;
extern int g_adaptive_mode;
extern int g_l1_wb_override;
extern int g_l1_cap_override;
extern int g_l2_batch_override;
extern int g_bnum_override;
extern int g_bmax_override;
extern int g_stickiness_override;
extern int g_mq_num_override;
extern int g_multi_source_quiet;

extern double g_last_selector_infer_ms;
extern double g_last_reinit_ms;
extern double g_last_solve_ms;
extern mlmq_type g_last_selected_type;
extern double g_last_selected_delta;
extern unsigned long long g_last_work_count;
extern unsigned long long g_last_comp_count;

struct cpu_node_item
{
    int id;
    VALUE_TYPE dist;
    bool operator>(const cpu_node_item &o) const { return dist > o.dist; }
};

static void sssp_sequential(int m, const int *RowPtr, const int *ColIdx,
                            const VALUE_TYPE *edge_data, VALUE_TYPE *dist,
                            int src, unsigned long long &opt_edges)
{
    const VALUE_TYPE inf_val = DIST_MAX;
    for (int i = 0; i < m; ++i) dist[i] = inf_val;
    dist[src] = 0;

    std::priority_queue<cpu_node_item, std::vector<cpu_node_item>, std::greater<cpu_node_item>> pq;
    pq.push({src, 0});
    std::vector<char> done(m, 0);
    opt_edges = 0;

    while (!pq.empty())
    {
        int u = pq.top().id;
        pq.pop();
        if (done[u]) continue;
        done[u] = 1;
        opt_edges += (unsigned long long)(RowPtr[u + 1] - RowPtr[u]);

        for (int e = RowPtr[u]; e < RowPtr[u + 1]; ++e)
        {
            int v = ColIdx[e];
            VALUE_TYPE nd = dist[u] + edge_data[e];
            if (nd < dist[v])
            {
                dist[v] = nd;
                pq.push({v, nd});
            }
        }
    }
}

static bool load_oracle_file(const char *path, int m, std::vector<VALUE_TYPE> &out)
{
    FILE *f = std::fopen(path, "rb");
    if (!f) return false;
    out.resize(m);
    bool ok = (std::fread(out.data(), sizeof(VALUE_TYPE), (size_t)m, f) == (size_t)m) &&
              (std::fgetc(f) == EOF);
    std::fclose(f);
    return ok;
}

static int verify_distances(int m, const VALUE_TYPE *gpu_dist, const VALUE_TYPE *ref_dist,
                            int &first_bad)
{
    first_bad = -1;
    int errors = 0;
    for (int i = 0; i < m; ++i)
    {
        if (gpu_dist[i] != ref_dist[i])
        {
            if (first_bad < 0) first_bad = i;
            errors++;
        }
    }
    return errors;
}

int main(int argc, char *argv[])
{
    sssp_cli_args args;
    if (parse_args(argc, argv, args) != 0)
        return 2;

    // Resolve queue selection (CLI -q takes precedence over BENCH_QUEUE env)
    const char *q_spec = args.queue_name ? args.queue_name : std::getenv("BENCH_QUEUE");
    if (q_spec)
    {
        if (strcmp(q_spec, "adaptive") == 0 || strcmp(q_spec, "ADAPTIVE") == 0)
        {
            g_adaptive_mode = 1;
            g_queue_override = -1;
        }
        else if (strcmp(q_spec, "heuristic") == 0 || strcmp(q_spec, "HEURISTIC") == 0)
        {
            g_adaptive_mode = 2;
            g_queue_override = -1;
        }
        else
        {
            int parsed = mlmq_type_from_name(q_spec);
            if (parsed < 0)
            {
                fprintf(stderr, "Unsupported queue configuration: %s\n", q_spec);
                return 2;
            }
            g_adaptive_mode = 0;
            g_queue_override = parsed;
        }
    }

    if (args.delta_override > 0)
        g_delta_override = args.delta_override;
    else
    {
        const char *env_d = std::getenv("BENCH_DELTA");
        if (env_d) g_delta_override = atoi(env_d);
    }

    g_l1_wb_override = args.l1_wb_override;
    g_l1_cap_override = args.l1_cap_override;
    g_l2_batch_override = args.l2_batch_override;
    g_bnum_override = args.bnum_override;
    g_bmax_override = args.bmax_override;
    g_stickiness_override = args.stickiness_override;
    g_mq_num_override = args.mq_num_override;

    const char *bench_env = std::getenv("MLMQ_BENCH");
    g_benchmark.enabled = bench_env && (std::string(bench_env) == "1");
    g_benchmark.participants = 1;

    // 1) Load graph from disk
    CSRGraphTy g;
    float avg_degree = 0.0f, avg_weight = 0.0f;
    const double t_read0 = mlmq_bench_ms();
    g.read(const_cast<char *>(args.input_name), avg_degree, avg_weight);
    const double input_ms = mlmq_bench_ms() - t_read0;

    for (int i = 0; i < g.nedges; ++i)
    {
        if (g.edge_data[i] < 0)
        {
            fprintf(stderr, "Negative edge weight detected at edge %d!\n", i);
            return 2;
        }
    }

    // 2) Extract 12 lightweight graph features (timed for E4 end-to-end breakdown)
    graph_info info;
    info.init_graph_info(g.nnodes, g.nedges, g.row_start, g.edge_dst, g.edge_data);
    if (!g_benchmark.enabled)
        info.show();

    // 3) Allocate & copy CSR to GPU (timed for E4 end-to-end breakdown)
    const double t_h2d0 = mlmq_bench_ms();
    cudaSetDevice(0);
    int *d_row_start = nullptr, *d_edge_dst = nullptr;
    VALUE_TYPE *d_edge_data = nullptr;
    CUDA_CHECK(cudaMalloc(&d_row_start, sizeof(int) * (g.nnodes + 1)));
    CUDA_CHECK(cudaMalloc(&d_edge_dst, sizeof(int) * g.nedges));
    CUDA_CHECK(cudaMalloc(&d_edge_data, sizeof(VALUE_TYPE) * g.nedges));
    CUDA_CHECK(cudaMemcpy(d_row_start, g.row_start, sizeof(int) * (g.nnodes + 1), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_dst, g.edge_dst, sizeof(int) * g.nedges, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_edge_data, g.edge_data, sizeof(VALUE_TYPE) * g.nedges, cudaMemcpyHostToDevice));
    sssp_init(g.nnodes, g.nedges, d_row_start, d_edge_dst, d_edge_data);
    cudaDeviceSynchronize();
    const double h2d_alloc_ms = mlmq_bench_ms() - t_h2d0;

    // 4) Build source list
    std::vector<int> sources;
    if (args.num_sources > 1)
    {
        sources.resize(args.num_sources);
        for (int k = 0; k < args.num_sources; ++k)
            sources[k] = (int)((long long)k * g.nnodes / args.num_sources);
    }
    else
    {
        int src = (args.source_id >= 0) ? args.source_id : bench_env_int("BENCH_SOURCE", 0, 0, g.nnodes - 1);
        sources.push_back(src);
    }

    // 5) Compute or load exact reference oracle (outside GPU solve timing!)
    std::vector<std::vector<VALUE_TYPE>> refs;
    std::vector<unsigned long long> opt_edges(sources.size(), 0);
    const char *oracle_path = args.oracle_path ? args.oracle_path : std::getenv("L3_SUPPLEMENT_ORACLE");
    bool have_ref = false;

    if (!args.skip_cpu_ref)
    {
        refs.resize(sources.size());
        if (sources.size() == 1 && oracle_path && load_oracle_file(oracle_path, g.nnodes, refs[0]))
        {
            have_ref = true;
        }
        else
        {
            for (size_t k = 0; k < sources.size(); ++k)
            {
                refs[k].resize(g.nnodes);
                sssp_sequential(g.nnodes, g.row_start, g.edge_dst, g.edge_data,
                                refs[k].data(), sources[k], opt_edges[k]);
            }
            have_ref = true;
        }
    }
    else if (oracle_path && sources.size() == 1)
    {
        refs.resize(1);
        if (load_oracle_file(oracle_path, g.nnodes, refs[0]))
            have_ref = true;
    }

#if (RCD_DIAG == true)
    if (!have_ref)
    {
        fprintf(stderr, "RCD_DIAG requires exact reference distances (do not pass -X without -o oracle)\n");
        return 2;
    }
#endif

    // 6) Execute warmup + formal timed runs
    const int warmups = g_benchmark.enabled ? bench_env_int("BENCH_WARMUPS", 1, 0, 1000) : 0;
    const int repeats = g_benchmark.enabled ? bench_env_int("BENCH_REPEATS", 5, 1, 1000) : 1;

    std::vector<VALUE_TYPE> gpu_dist(g.nnodes);
    int total_failures = 0;

    printf("BENCH_META graph=%s vertices=%d edges=%d l0_mode=%d access_through=%d alg1_coop=%d "
           "l2_srmw=%d unified=%d stale_filter=%d input_ms=%.4f feature_ms=%.4f h2d_alloc_ms=%.4f "
           "avg_deg=%.3f dev_deg=%.3f avg_w=%.3f med_w=%.3f skew_w=%.4f log_iqr=%.4f\n",
           args.input_name, g.nnodes, g.nedges,
           (int)L0_MODE, (int)ACCESS_THROUGH, (int)ALG1_COOP,
           (int)L2_SRMW, (int)UNIFIED_PERSISTENT_KERNEL, (int)ENABLE_STALE_FILTER,
           input_ms, info.extract_ms, h2d_alloc_ms,
           info.avg_nnz, info.dev_nnz, info.avg_weight, info.median_weight,
           info.weight_skewness, info.log_weight_iqr);

    for (size_t s_idx = 0; s_idx < sources.size(); ++s_idx)
    {
        const int src = sources[s_idx];
#if (RCD_DIAG == true)
        sssp_upload_oracle(refs[s_idx].data(), g.nnodes);
#endif
        const int total_samples = (sources.size() == 1) ? (warmups + repeats) : 1;
        for (int sample = 0; sample < total_samples; ++sample)
        {
            const bool is_warmup = (sources.size() == 1) && (sample < warmups);
            int rc = sssp_run_adaptive(src, info);
            if (rc != 0) return rc;

            const double t_d2h0 = mlmq_bench_ms();
            sssp_cp_data(gpu_dist.data());
            const double d2h_ms = mlmq_bench_ms() - t_d2h0;

            int errors = 0, first_bad = -1;
            if (have_ref)
                errors = verify_distances(g.nnodes, gpu_dist.data(), refs[s_idx].data(), first_bad);
            if (errors > 0)
            {
                total_failures++;
                fprintf(stderr, "VERIFY_FAIL src=%d errors=%d first_bad=%d gpu=%d ref=%d\n",
                        src, errors, first_bad, (int)gpu_dist[first_bad], (int)refs[s_idx][first_bad]);
            }

            const double e2e_single_ms = info.extract_ms + g_last_selector_infer_ms +
                                         g_last_reinit_ms + g_last_solve_ms + d2h_ms;

            printf("BENCH_SAMPLE src=%d sample=%d warmup=%d queue=%s delta=%.1f "
                   "feature_ms=%.4f infer_ms=%.6f reinit_ms=%.4f solve_ms=%.6f d2h_ms=%.4f "
                   "e2e_query_ms=%.6f work=%llu comp=%llu opt_edges=%llu correct=%d\n",
                   src, sample, is_warmup ? 1 : 0,
                   mlmq_type_to_name(g_last_selected_type), g_last_selected_delta,
                   info.extract_ms, g_last_selector_infer_ms,
                   g_last_reinit_ms, g_last_solve_ms, d2h_ms, e2e_single_ms,
                   g_last_work_count, g_last_comp_count, opt_edges[s_idx],
                   (errors == 0) ? 1 : 0);
        }
    }

    cudaFree(d_row_start);
    cudaFree(d_edge_dst);
    cudaFree(d_edge_data);
    return (total_failures == 0) ? 0 : 1;
}
