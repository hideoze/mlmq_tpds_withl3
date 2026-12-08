#pragma once

#include <chrono>
#include <math.h>
#include "graph_info.h"

#ifdef MLMQ_USE_RF_SELECTOR
#include "rf_selector_generated.h"
#endif

struct mlmq_setup
{
    mlmq_type type;

    // common
    // l1_batch_size equals to node_size
    int s_l2_batch_size;
    int s_min_read_gra;

    // L2DQ
    VALUE_TYPE s_l2_delta;
    int s_BNUM;
    int s_BUCKET_MAX;

    // L2MPQ / L2MPQ_C2S
    int s_l2_mq_num;
    int s_l2_stickiness;

    // L1V (unified with periodic write-back wb; 0 = disabled / infinity)
    int s_l1_vector_size;
    int s_l1_wb;

    // L1SLF
    int s_l1_SLF_size;

    // L1NF
    int s_l1_near_far_size;
    VALUE_TYPE s_l1_near_far_delta;

    // L1FQ
    VALUE_TYPE s_l1_filter_delta;
    int s_l1_filter_size;

    // Adaptive selector inference latency (ms)
    double selector_infer_ms = 0.0;

    // Init with compile-time defaults from common.h
    void init_setup()
    {
        type = MLMQ_TYPE;

        s_l2_batch_size = l2_batch_size;
        s_min_read_gra = MIN_READ_GRA;

        // L2DQ
        s_l2_delta = (VALUE_TYPE)l2_delta;
        s_BNUM = BNUM;
        s_BUCKET_MAX = BUCKET_MAX;

        // L2MPQ / L2MPQ_C2S
        s_l2_mq_num = L2_MQ_NUM;
        s_l2_stickiness = L2_MPQ_STICKINESS;

        // L1V
        s_l1_vector_size = l1_vector_size;
        s_l1_wb = L1_WB_DEFAULT;

        // L1SLF
        s_l1_SLF_size = l1_SLF_size;

        // L1NF (fixed: previously cross-assigned with L1FQ!)
        s_l1_near_far_size = l1_near_far_size;
        s_l1_near_far_delta = (VALUE_TYPE)l1_near_far_delta;

        // L1FQ (fixed: previously cross-assigned with L1NF!)
        s_l1_filter_size = l1_filter_size;
        s_l1_filter_delta = (VALUE_TYPE)l1_filter_delta;

        selector_infer_ms = 0.0;
    }

    // Lightweight topology + weight-skewness heuristic (E1-C baseline, AdaMW-inspired)
    void init_setup_heuristic(const graph_info &info)
    {
        const auto t0 = std::chrono::steady_clock::now();
        init_setup();

        // Scale delta proportionally to natural weight scale & skewness
        double base_delta = (info.avg_weight > 0.0f) ? (double)info.avg_weight : 1.0;
        if (info.weight_skewness > 2.5f && info.median_weight > 0.0f)
            base_delta = (double)info.median_weight * 4.0;

        if (info.dev_nnz > 10.0f || info.deg_p99_ratio > 6.0f)
        {
            // Power-law / scale-free graphs: high work efficiency dominates
            type = L1SLF_L2DQ;
            s_BNUM = 16;
            s_BUCKET_MAX = 4;
            double d = base_delta * 2.0;
            s_l2_delta = (d >= 1.0) ? (VALUE_TYPE)d : (VALUE_TYPE)1;
        }
        else if (info.m >= 1000000 && info.avg_nnz <= 4.0f)
        {
            // Large road / sparse large-diameter graphs (cascade-dominated regime)
            type = L1SLF_L2DQ;
            s_BNUM = 16;
            s_BUCKET_MAX = 4;
            double d = base_delta * 8.0;
            s_l2_delta = (d >= 1.0) ? (VALUE_TYPE)d : (VALUE_TYPE)1;
        }
        else if (info.avg_nnz > 3.5f)
        {
            // Meshes & circuits: L1 filter + fast L2 FIFO
            type = L1FQ_L2V;
            double d = base_delta * 4.0;
            s_l1_filter_delta = (d >= 1.0) ? (VALUE_TYPE)d : (VALUE_TYPE)1;
            s_l2_delta = s_l1_filter_delta;
        }
        else
        {
            // Small sparse graphs (parallelism-limited regime)
            type = L1V_L2V;
            s_l1_wb = 2;
        }

        s_l1_near_far_delta = s_l2_delta;
        s_l1_filter_delta = s_l2_delta;

        const auto t1 = std::chrono::steady_clock::now();
        selector_infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

#if (SETUP_SHOW == true)
        printf("ADAPTIVE_HEURISTIC type=%s delta=%.2f infer_ms=%.6f\n",
               mlmq_type_to_name(type), (double)s_l2_delta, selector_infer_ms);
#endif
    }

    // Zero-leakage Random Forest selector (uses compiled C++ forest exported by
    // scripts/hpdc/train_rf_selector.py when MLMQ_USE_RF_SELECTOR is defined;
    // falls back to topology+skewness heuristic otherwise).
    void init_setup_adaptive(const graph_info &info)
    {
#ifdef MLMQ_USE_RF_SELECTOR
        const auto t0 = std::chrono::steady_clock::now();
        init_setup();
        float feats[12];
        info.to_feature_vector(feats);
        double predicted_delta_mult = 1.0;
        type = mlmq_rf_predict_config(feats, &predicted_delta_mult);
        double base_w = (info.median_weight > 0.0f && info.weight_skewness > 2.5f)
                        ? (double)info.median_weight
                        : (info.avg_weight > 0.0f ? (double)info.avg_weight : 1.0);
        double d = base_w * predicted_delta_mult;
        if (d < 1.0) d = 1.0;
        s_l2_delta = (VALUE_TYPE)d;
        s_l1_near_far_delta = s_l2_delta;
        s_l1_filter_delta = s_l2_delta;
        if (type == L1V_L2V || type == L1V_L2DQ)
            s_l1_wb = 2;
        const auto t1 = std::chrono::steady_clock::now();
        selector_infer_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
#else
        init_setup_heuristic(info);
#endif
    }

    mlmq_setup() {}
};