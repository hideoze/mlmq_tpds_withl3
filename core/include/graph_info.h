#pragma once

#include <math.h>
#include <stdio.h>
#include <algorithm>
#include <chrono>
#include <vector>
#include "common.h"

#define INFO_VALUE_TYPE VALUE_TYPE

struct graph_info
{
    // Original 8 features (Table II)
    int m = 0;
    int nnz = 0;
    float avg_nnz = 0.0f;
    float max_nnz = 0.0f;
    float dev_nnz = 0.0f;
    float avg_weight = 0.0f;
    float dev_weight = 0.0f;
    float max_weight = 0.0f;

    // 4 Mind-the-Gap (IISWC'26) & AdaMW (FCPC'25) fast-sampled features
    float median_weight = 0.0f;
    float weight_skewness = 1.0f;     // avg_weight / median_weight
    float log_weight_iqr = 0.0f;      // log2(1 + w_p75) - log2(1 + w_p25)
    float deg_p99_ratio = 1.0f;       // deg_p99 / avg_nnz
    float two_hop_expansion = 1.0f;   // sampled |N2| / |N1| proxy

    // -1: No full-graph diameter estimation
    float diameter = -1.0f;

    // Wall time spent extracting features (ms), reported in E4 end-to-end breakdown
    double extract_ms = 0.0;

    graph_info() {}

    void init_graph_info(int m_in, int nnz_in, const int *RowPtr, const int *ColIdx, const INFO_VALUE_TYPE *values)
    {
        const auto t0 = std::chrono::steady_clock::now();

        m = m_in;
        nnz = nnz_in;

        // Fast strided sampling (<= 100k vertices / 100k edges) keeps feature
        // extraction sub-millisecond even on billion-edge graphs while
        // preserving exact degree/weight statistics for small/medium graphs.
        const int MAX_SAMPLES = 100000;

        // 1. Degree statistics (exact O(|V|) scan or strided sample for huge |V|)
        const int v_stride = (m > MAX_SAMPLES) ? (m / MAX_SAMPLES) : 1;
        std::vector<int> deg_samples;
        deg_samples.reserve((m + v_stride - 1) / v_stride);

        double deg_sum = 0.0;
        double deg_sq_sum = 0.0;
        int d_max = 0;
        for (int i = 0; i < m; i += v_stride)
        {
            const int d = RowPtr[i + 1] - RowPtr[i];
            deg_samples.push_back(d);
            deg_sum += (double)d;
            deg_sq_sum += (double)d * (double)d;
            if (d > d_max) d_max = d;
        }
        const double v_cnt = deg_samples.empty() ? 1.0 : (double)deg_samples.size();
        avg_nnz = (m > 0) ? (float)((double)nnz / (double)m) : 0.0f;
        max_nnz = (float)d_max;
        const double mean_d = deg_sum / v_cnt;
        const double var_d = deg_sq_sum / v_cnt - mean_d * mean_d;
        dev_nnz = (var_d > 0.0) ? (float)sqrt(var_d) : 0.0f;

        if (!deg_samples.empty())
        {
            const size_t idx99 = (size_t)(0.99 * (double)(deg_samples.size() - 1));
            std::nth_element(deg_samples.begin(), deg_samples.begin() + idx99, deg_samples.end());
            const float d99 = (float)deg_samples[idx99];
            deg_p99_ratio = (avg_nnz > 1e-6f) ? (d99 / avg_nnz) : 1.0f;
        }
        else
        {
            deg_p99_ratio = 1.0f;
        }

        // 2. Edge-weight statistics + skewness (mean/median) + log-IQR
        const int e_stride = (nnz > MAX_SAMPLES) ? (nnz / MAX_SAMPLES) : 1;
        std::vector<double> w_samples;
        w_samples.reserve((nnz + e_stride - 1) / e_stride);

        double w_sum = 0.0;
        double w_sq_sum = 0.0;
        double w_max = 0.0;
        for (int i = 0; i < nnz; i += e_stride)
        {
            const double w = (double)values[i];
            w_samples.push_back(w);
            w_sum += w;
            w_sq_sum += w * w;
            if (w > w_max) w_max = w;
        }
        const double e_cnt = w_samples.empty() ? 1.0 : (double)w_samples.size();
        const double mean_w = w_sum / e_cnt;
        const double var_w = w_sq_sum / e_cnt - mean_w * mean_w;
        avg_weight = (float)mean_w;
        max_weight = (float)w_max;
        dev_weight = (var_w > 0.0) ? (float)sqrt(var_w) : 0.0f;

        if (!w_samples.empty())
        {
            const size_t n = w_samples.size();
            const size_t i25 = n / 4;
            const size_t i50 = n / 2;
            const size_t i75 = (3 * n) / 4;
            std::nth_element(w_samples.begin(), w_samples.begin() + i50, w_samples.end());
            const double w50 = w_samples[i50];
            std::nth_element(w_samples.begin(), w_samples.begin() + i25, w_samples.begin() + i50);
            const double w25 = w_samples[i25];
            std::nth_element(w_samples.begin() + i50, w_samples.begin() + i75, w_samples.end());
            const double w75 = w_samples[i75];

            median_weight = (float)w50;
            weight_skewness = (w50 > 1e-6) ? (float)(mean_w / w50) : (mean_w > 0.0 ? (float)mean_w : 1.0f);
            const double lw25 = log2(1.0 + (w25 > 0.0 ? w25 : 0.0));
            const double lw75 = log2(1.0 + (w75 > 0.0 ? w75 : 0.0));
            log_weight_iqr = (float)(lw75 - lw25);
        }

        // 3. Lightweight 2-hop expansion proxy (16 strided non-isolated vertices)
        double exp_sum = 0.0;
        int exp_cnt = 0;
        const int probe_step = (m >= 16) ? (m / 16) : 1;
        for (int s = 0; s < m && exp_cnt < 16; s += probe_step)
        {
            const int d1 = RowPtr[s + 1] - RowPtr[s];
            if (d1 <= 0) continue;
            const int cap = (d1 < 64) ? d1 : 64;
            long long n2 = 0;
            for (int e = 0; e < cap; ++e)
            {
                const int nb = ColIdx[RowPtr[s] + e];
                if (nb >= 0 && nb < m)
                    n2 += (RowPtr[nb + 1] - RowPtr[nb]);
            }
            exp_sum += (double)n2 / (double)cap;
            exp_cnt++;
        }
        two_hop_expansion = (exp_cnt > 0) ? (float)(exp_sum / (double)exp_cnt) : avg_nnz;
        diameter = -1.0f;

        const auto t1 = std::chrono::steady_clock::now();
        extract_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    // Export 12-feature vector for RF inference & offline CSV logging
    void to_feature_vector(float out[12]) const
    {
        out[0]  = (float)m;
        out[1]  = (float)nnz;
        out[2]  = avg_nnz;
        out[3]  = max_nnz;
        out[4]  = dev_nnz;
        out[5]  = avg_weight;
        out[6]  = dev_weight;
        out[7]  = max_weight;
        out[8]  = weight_skewness;
        out[9]  = log_weight_iqr;
        out[10] = deg_p99_ratio;
        out[11] = two_hop_expansion;
    }

    void show() const
    {
        printf("----------Graph information----------\n");
        printf("vertices=%d edges=%d extract_ms=%.4f\n", m, nnz, extract_ms);
        printf("deg: avg=%.2f max=%.2f dev=%.2f p99_ratio=%.2f two_hop=%.2f\n",
               avg_nnz, max_nnz, dev_nnz, deg_p99_ratio, two_hop_expansion);
        printf("weight: avg=%.2f med=%.2f max=%.2f dev=%.2f skew=%.3f log_iqr=%.3f\n",
               avg_weight, median_weight, max_weight, dev_weight, weight_skewness, log_weight_iqr);
        printf("-------------------------------------\n");
    }
};