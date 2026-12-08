#pragma once

#include "GPU_setup.h"
#include <string.h>
#include <limits.h>
#include <float.h>

// Default Multi-Level-Multi-Queue configuration (overridable at compile or run time)
#ifndef MLMQ_TYPE
#define MLMQ_TYPE L1SLF_L2DQ
#endif

#ifndef TYPE_FLOAT
#ifndef TYPE_INT
#define TYPE_INT
#endif
#endif

#ifdef TYPE_FLOAT
    #define VALUE_TYPE float
    #define DIST_MAX FLT_MAX
#else
    #define VALUE_TYPE int
    #define DIST_MAX INT_MAX
#endif

//------------------------------------------------------//
// Configurable compile-time defaults (overridable via -D...)
// The size of SSSP node buffer / L0 staging batch: {16, 32, 64}
#ifndef node_size
#define node_size 32
#endif
// The batch size of L2 queue: {4, 8, 16, 32}
#ifndef l2_batch_size
#define l2_batch_size 8
#endif
// Default delta value (overridable at runtime via -d or BENCH_DELTA)
#ifndef mlmq_delta
#define mlmq_delta 200000
#endif
// Number of L2 delta queue buckets: {8, 16, 32}
#ifndef BNUM
#define BNUM 16
#endif
// Number of buckets that can be concurrently read: {1, 2, 4, 8}
#ifndef BUCKET_MAX
#define BUCKET_MAX 4
#endif
//------------------------------------------------------//

// Controlled ablation flags (HPDC E1 / E2 / E3)
// ACCESS_THROUGH=true bypasses L1 completely (used for M0, M1, M2)
#ifndef ACCESS_THROUGH
#define ACCESS_THROUGH false
#endif

// L0_MODE:
//   0 = Bypass L0 (flush every relaxation warp-step directly to L1/L2; M0/M1/M3)
//   1 = L0-Stage (warp-level shared-memory batch staging via node_out; default)
//   2 = L0-Reg   (unrolled thread-private register buffer of L0_REG_CAP + shuffle scatter)
#ifndef L0_MODE
#define L0_MODE 1
#endif

#ifndef L0_REG_CAP
#define L0_REG_CAP 2
#endif

// ALG1_COOP:
//   true  = Full Algorithm 1 cooperative batch spill/refill + periodic wb flush (M4+/M5/M6)
//   false = Naive pass-through L0+L1+L2 without batch overflow buffers or wb flush (M4)
#ifndef ALG1_COOP
#define ALG1_COOP true
#endif

// L2_SRMW:
//   false = Decentralized MRMW L2 delta queue (M1+)
//   true  = Centralized Single-Reader Multi-Writer L2 delta queue (M0)
#ifndef L2_SRMW
#define L2_SRMW false
#endif

// Minimum read granularity
#ifndef MIN_READ_GRA
#define MIN_READ_GRA (l2_batch_size)
#endif

// L2 delta queue default delta
#define l2_delta (mlmq_delta)

// Maximum L1 buffer capacity per warp (increase to 128 or 256 for E3 capacity sweeps)
#ifndef MAX_L1_CAP
#define MAX_L1_CAP 64
#endif

// l1 none queue
#define MAX_L1NQ_BATCH_SIZE MAX_L1_CAP

// l1 vector queue (unified with periodic write-back wb)
#define MAX_L1V_BATCH_SIZE MAX_L1_CAP
#ifndef l1_vector_size
#define l1_vector_size (32)
#endif
#ifndef L1_WB_DEFAULT
#define L1_WB_DEFAULT 0
#endif

// l1 filter queue
#define MAX_L1FQ_BATCH_SIZE MAX_L1_CAP
#ifndef l1_filter_size
#define l1_filter_size (2 * node_size)
#endif
#define l1_filter_delta (l2_delta)

// l1 SLF deque
#define MAX_L1SLF_BATCH_SIZE MAX_L1_CAP
#ifndef l1_SLF_size
#define l1_SLF_size (MAX_L1SLF_BATCH_SIZE)
#endif

// l1 near-far queue
#define MAX_L1NFQ_BATCH_SIZE MAX_L1_CAP
#ifndef l1_near_far_size
#define l1_near_far_size (2 * node_size)
#endif
#define l1_near_far_delta (l2_delta)

// Near-far write-back thresholds
#define N_TH (near_bucket_size / 2)
#define N_WB (near_bucket_size)
#define F_TH (far_bucket_size / 2)
#define F_WB (far_bucket_size)

// l2 multi-queue (both RR and Choice-of-Two + Stickiness)
#ifndef L2_MQ_NUM
#define L2_MQ_NUM 4
#endif
#ifndef L2_MPQ_STICKINESS
#define L2_MPQ_STICKINESS 4
#endif

#define FULL_MASK 0xffffffffu

#ifndef USE_DIST_IN_STRUCT
#define USE_DIST_IN_STRUCT true
#endif

#ifndef SETUP_SHOW
#define SETUP_SHOW false
#endif

// Complete 5x5 orthogonal L1 x L2 policy matrix + legacy variants
enum mlmq_type
{
    // L2DQ family
    L1N_L2DQ = 0,
    L1V_L2DQ,
    L1NF_L2DQ,
    L1FQ_L2DQ,
    L1SLF_L2DQ,
    // L2V family
    L1N_L2V,
    L1V_L2V,
    L1NF_L2V,
    L1FQ_L2V,
    L1SLF_L2V,
    // L2PQ (BGPQ) family
    L1N_L2PQ,
    L1V_L2PQ,
    L1NF_L2PQ,
    L1FQ_L2PQ,
    L1SLF_L2PQ,
    // L2MPQ-RR (round-robin MultiQueue) family
    L1N_L2MPQ,
    L1V_L2MPQ,
    L1NF_L2MPQ,
    L1FQ_L2MPQ,
    L1SLF_L2MPQ,
    // L2MPQ-C2S (Choice-of-Two + Warp Stickiness MultiQueue) family
    L1N_L2MPQ_C2S,
    L1V_L2MPQ_C2S,
    L1NF_L2MPQ_C2S,
    L1FQ_L2MPQ_C2S,
    L1SLF_L2MPQ_C2S,
    // Auxiliary / legacy variants
    L1HQ_L2V,
    L1HQ_L2DQ,
    L1N_L2MV,
    L1N_L2BV,
    L1V_L2BV,
    // M0: Centralized SRMW L2DQ baseline (no L1)
    L1N_L2SRMW_DQ,
    MLMQ_TYPE_COUNT
};

inline const char *mlmq_type_to_name(mlmq_type t)
{
    switch (t)
    {
        case L1N_L2DQ:       return "L1N_L2DQ";
        case L1V_L2DQ:       return "L1V_L2DQ";
        case L1NF_L2DQ:      return "L1NF_L2DQ";
        case L1FQ_L2DQ:      return "L1FQ_L2DQ";
        case L1SLF_L2DQ:     return "L1SLF_L2DQ";
        case L1N_L2V:        return "L1N_L2V";
        case L1V_L2V:        return "L1V_L2V";
        case L1NF_L2V:       return "L1NF_L2V";
        case L1FQ_L2V:       return "L1FQ_L2V";
        case L1SLF_L2V:      return "L1SLF_L2V";
        case L1N_L2PQ:       return "L1N_L2PQ";
        case L1V_L2PQ:       return "L1V_L2PQ";
        case L1NF_L2PQ:      return "L1NF_L2PQ";
        case L1FQ_L2PQ:      return "L1FQ_L2PQ";
        case L1SLF_L2PQ:     return "L1SLF_L2PQ";
        case L1N_L2MPQ:      return "L1N_L2MPQ";
        case L1V_L2MPQ:      return "L1V_L2MPQ";
        case L1NF_L2MPQ:     return "L1NF_L2MPQ";
        case L1FQ_L2MPQ:     return "L1FQ_L2MPQ";
        case L1SLF_L2MPQ:    return "L1SLF_L2MPQ";
        case L1N_L2MPQ_C2S:  return "L1N_L2MPQ_C2S";
        case L1V_L2MPQ_C2S:  return "L1V_L2MPQ_C2S";
        case L1NF_L2MPQ_C2S: return "L1NF_L2MPQ_C2S";
        case L1FQ_L2MPQ_C2S: return "L1FQ_L2MPQ_C2S";
        case L1SLF_L2MPQ_C2S:return "L1SLF_L2MPQ_C2S";
        case L1HQ_L2V:       return "L1HQ_L2V";
        case L1HQ_L2DQ:      return "L1HQ_L2DQ";
        case L1N_L2MV:       return "L1N_L2MV";
        case L1N_L2BV:       return "L1N_L2BV";
        case L1V_L2BV:       return "L1V_L2BV";
        case L1N_L2SRMW_DQ:  return "L1N_L2SRMW_DQ";
        default:             return "UNKNOWN";
    }
}

inline int mlmq_type_from_name(const char *name)
{
    if (!name) return -1;
    for (int i = 0; i < (int)MLMQ_TYPE_COUNT; ++i)
    {
        if (strcmp(name, mlmq_type_to_name((mlmq_type)i)) == 0)
            return i;
    }
    // Convenience aliases matching paper notation (e.g., L1SLF-L2DQ)
    char norm[64];
    size_t len = strlen(name);
    if (len < sizeof(norm))
    {
        for (size_t i = 0; i <= len; ++i)
            norm[i] = (name[i] == '-') ? '_' : name[i];
        for (int i = 0; i < (int)MLMQ_TYPE_COUNT; ++i)
        {
            if (strcmp(norm, mlmq_type_to_name((mlmq_type)i)) == 0)
                return i;
        }
    }
    return -1;
}

enum init_status
{
    INIT_SUCCESS,
    INIT_FAILED
};

enum read_status
{
    READ_SUCCESS,
    READ_EMPTY,
    READ_PARTIAL
};

enum write_status
{
    WRITE_SUCCESS,
    WRITE_EMPTY
};

struct node_data
{
    int id;
    unsigned dist;
};

struct mlmq_mdata
{
    // record the offset in shared memory buffer (bytes)
    int l1_queue_offset = 0;
    int l1_bufsize_perwarp = 0;
    int l2_queue_offset = 0;
    int l2_bufsize_perwarp = 0;
    int l2_bufsize_extra = 0;
};

#define mlq_max(a, b) ((a) > (b)?(a): (b))
#define mlq_min(a, b) ((a) < (b)?(a): (b))

#define CUDA_CHECK(func)                                                       \
{                                                                              \
    cudaError_t status = (func);                                               \
    if (status != cudaSuccess) {                                               \
        printf("CUDA API failed at line %d with error: %s (%d)\n",             \
               __LINE__, cudaGetErrorString(status), status);                  \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}
