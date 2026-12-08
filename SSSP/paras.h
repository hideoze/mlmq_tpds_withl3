#pragma once

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "common.h"

struct sssp_cli_args
{
    const char *input_name = nullptr;
    const char *queue_name = nullptr; // nullptr -> default/env; "adaptive" / "heuristic" / L1*_L2*
    const char *oracle_path = nullptr;
    int delta_override = -1;
    int num_sources = 1;
    int source_id = -1;               // -1 -> use BENCH_SOURCE env or 0
    int l1_wb_override = -1;          // >=0 overrides s_l1_wb (0 = inf)
    int l1_cap_override = -1;         // >0 overrides L1 capacity per warp
    int l2_batch_override = -1;       // >0 overrides s_l2_batch_size
    int bnum_override = -1;           // >0 overrides s_BNUM
    int bmax_override = -1;           // >0 overrides s_BUCKET_MAX
    int stickiness_override = -1;     // >0 overrides s_l2_stickiness
    int mq_num_override = -1;         // >0 overrides s_l2_mq_num
    bool skip_cpu_ref = false;
};

inline void print_usage(int argc, char *argv[])
{
    printf("Usage: %s -i <graph.gr> [options]\n"
           "  -q <name>    Queue config (e.g. L1SLF_L2DQ, L1V_L2V, L1N_L2SRMW_DQ, L1SLF_L2MPQ_C2S, adaptive, heuristic)\n"
           "  -d <delta>   Delta threshold override\n"
           "  -r <src>     Source vertex id (0-based)\n"
           "  -s <K>       Number of sources for multi-source amortized benchmark (default 1)\n"
           "  -w <wb>      L1V periodic write-back period (0=disabled/inf, >0=flush every wb writes)\n"
           "  -c <cap>     L1 per-warp capacity override (<= MAX_L1_CAP)\n"
           "  -b <batch>   L2 read batch size override\n"
           "  -k <bnum>    L2DQ bucket count override\n"
           "  -m <bmax>    L2DQ concurrent bucket window override\n"
           "  -t <stick>   L2MPQ-C2S warp stickiness override\n"
           "  -p <num_pq>  L2MPQ / L2MPQ-C2S sub-heap count override\n"
           "  -o <oracle>  Path to binary int32 oracle file\n"
           "  -X           Skip CPU reference Dijkstra (only when oracle provided or profiling)\n",
           argv[0]);
}

inline int parse_args(int argc, char *argv[], sssp_cli_args &args)
{
    int ch;
    while ((ch = getopt(argc, argv, "i:q:d:r:s:w:c:b:k:m:t:p:o:Xh")) != -1)
    {
        switch (ch)
        {
            case 'i': args.input_name = optarg; break;
            case 'q': args.queue_name = optarg; break;
            case 'd': args.delta_override = atoi(optarg); break;
            case 'r': args.source_id = atoi(optarg); break;
            case 's':
                args.num_sources = atoi(optarg);
                if (args.num_sources < 1)
                {
                    fprintf(stderr, "sources must be >= 1, got %d\n", args.num_sources);
                    return -1;
                }
                break;
            case 'w': args.l1_wb_override = atoi(optarg); break;
            case 'c': args.l1_cap_override = atoi(optarg); break;
            case 'b': args.l2_batch_override = atoi(optarg); break;
            case 'k': args.bnum_override = atoi(optarg); break;
            case 'm': args.bmax_override = atoi(optarg); break;
            case 't': args.stickiness_override = atoi(optarg); break;
            case 'p': args.mq_num_override = atoi(optarg); break;
            case 'o': args.oracle_path = optarg; break;
            case 'X': args.skip_cpu_ref = true; break;
            case 'h':
            default:
                print_usage(argc, argv);
                return -1;
        }
    }
    if (!args.input_name)
    {
        print_usage(argc, argv);
        return -1;
    }
    return 0;
}
