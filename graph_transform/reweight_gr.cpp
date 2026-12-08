// E4-W Edge-Weight Sensitivity Generator & Inspector (Mind the Gap, IISWC'26)
// Preserves v1 Galois .gr topology (header, outIdx, outs) byte-for-byte while
// replacing edgeData with controlled synthetic distributions:
//   - ug500      : Uniform integer weights in [1, 255] (Graph500 convention)
//   - heavy_tail : Log-normal heavy-tail integer weights (skewness mean/med ~ 10-25)
//   - unit       : Unit weights = 1 (for BFS / unweighted checks)
//   - inspect    : Prints exact weight distribution & skewness without writing
//
// Compile: g++ -O3 -std=c++17 graph_transform/reweight_gr.cpp -o reweight_gr

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage:\n"
            "  %s inspect <in.gr>\n"
            "  %s <ug500|heavy_tail|unit> <in.gr> <out.gr> [seed=42]\n",
            prog, prog);
}

static void report_weights(const char *label, uint64_t n, uint64_t m, const std::vector<int32_t> &w)
{
    if (w.empty())
    {
        printf("%s vertices=%llu edges=0\n", label, (unsigned long long)n);
        return;
    }
    const size_t MAX_S = 200000;
    const size_t stride = (w.size() > MAX_S) ? (w.size() / MAX_S) : 1;
    std::vector<double> s;
    s.reserve((w.size() + stride - 1) / stride);

    double sum = 0.0;
    int32_t mn = w[0], mx = w[0];
    for (size_t i = 0; i < w.size(); ++i)
    {
        sum += (double)w[i];
        if (w[i] < mn) mn = w[i];
        if (w[i] > mx) mx = w[i];
        if (i % stride == 0) s.push_back((double)w[i]);
    }
    std::sort(s.begin(), s.end());
    double mean = sum / (double)w.size();
    double p25 = s[s.size() / 4];
    double med = s[s.size() / 2];
    double p75 = s[(3 * s.size()) / 4];
    double p99 = s[(size_t)(0.99 * (double)(s.size() - 1))];
    double skew = (med > 1e-9) ? (mean / med) : mean;
    double log_iqr = std::log2(1.0 + std::max(0.0, p75)) - std::log2(1.0 + std::max(0.0, p25));

    printf("%s vertices=%llu edges=%llu min=%d p25=%.1f median=%.1f mean=%.2f p75=%.1f p99=%.1f max=%d skew=%.4f log_iqr=%.4f\n",
           label, (unsigned long long)n, (unsigned long long)m,
           mn, p25, med, mean, p75, p99, mx, skew, log_iqr);
}

int main(int argc, char *argv[])
{
    if (argc < 3)
    {
        print_usage(argv[0]);
        return 2;
    }

    std::string mode = argv[1];
    std::string in_path = argv[2];
    bool is_inspect = (mode == "inspect");
    if (!is_inspect && argc < 4)
    {
        print_usage(argv[0]);
        return 2;
    }
    std::string out_path = is_inspect ? "" : argv[3];
    uint64_t seed = (!is_inspect && argc >= 5) ? std::strtoull(argv[4], nullptr, 10) : 42ull;

    std::ifstream in(in_path, std::ios::binary);
    if (!in)
    {
        fprintf(stderr, "Failed to open input: %s\n", in_path.c_str());
        return 2;
    }

    uint64_t header[4] = {0, 0, 0, 0};
    in.read(reinterpret_cast<char *>(header), sizeof(header));
    if (!in)
    {
        fprintf(stderr, "Failed to read 32-byte .gr header\n");
        return 2;
    }

    const uint64_t version = header[0];
    const uint64_t sizeEdgeTy = header[1];
    const uint64_t numNodes = header[2];
    const uint64_t numEdges = header[3];

    if (version != 1)
    {
        fprintf(stderr, "Unsupported .gr version %llu (expected 1)\n", (unsigned long long)version);
        return 2;
    }
    if (sizeEdgeTy != 0 && sizeEdgeTy != 4)
    {
        fprintf(stderr, "Unsupported sizeEdgeTy %llu (expected 0 or 4)\n", (unsigned long long)sizeEdgeTy);
        return 2;
    }

    std::vector<uint64_t> outIdx(numNodes);
    in.read(reinterpret_cast<char *>(outIdx.data()), (std::streamsize)(numNodes * sizeof(uint64_t)));

    std::vector<uint32_t> outs(numEdges);
    in.read(reinterpret_cast<char *>(outs.data()), (std::streamsize)(numEdges * sizeof(uint32_t)));

    uint32_t pad = 0;
    if (numEdges % 2 == 1)
        in.read(reinterpret_cast<char *>(&pad), sizeof(uint32_t));

    std::vector<int32_t> edgeData(numEdges, 1);
    if (sizeEdgeTy == 4)
        in.read(reinterpret_cast<char *>(edgeData.data()), (std::streamsize)(numEdges * sizeof(int32_t)));

    if (!in)
    {
        fprintf(stderr, "Truncated .gr file: %s\n", in_path.c_str());
        return 2;
    }

    report_weights("INPUT", numNodes, numEdges, edgeData);
    if (is_inspect) return 0;

    std::mt19937_64 rng(seed);
    if (mode == "ug500")
    {
        std::uniform_int_distribution<int32_t> dist(1, 255);
        for (uint64_t i = 0; i < numEdges; ++i)
            edgeData[i] = dist(rng);
    }
    else if (mode == "heavy_tail")
    {
        // LogNormal(mu=2.0, sigma=2.2) -> median ~7.4, mean ~83 (skew ~11x), clamped to [1, 50000]
        // so path sums stay safely within signed 32-bit int32 even on large-diameter graphs.
        std::lognormal_distribution<double> dist(2.0, 2.2);
        for (uint64_t i = 0; i < numEdges; ++i)
        {
            double v = std::round(dist(rng));
            if (v < 1.0) v = 1.0;
            if (v > 50000.0) v = 50000.0;
            edgeData[i] = (int32_t)v;
        }
    }
    else if (mode == "unit")
    {
        std::fill(edgeData.begin(), edgeData.end(), 1);
    }
    else
    {
        fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 2;
    }

    report_weights(("OUTPUT_" + mode).c_str(), numNodes, numEdges, edgeData);

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out)
    {
        fprintf(stderr, "Failed to open output: %s\n", out_path.c_str());
        return 2;
    }

    uint64_t out_header[4] = {1ull, 4ull, numNodes, numEdges};
    out.write(reinterpret_cast<const char *>(out_header), sizeof(out_header));
    out.write(reinterpret_cast<const char *>(outIdx.data()), (std::streamsize)(numNodes * sizeof(uint64_t)));
    out.write(reinterpret_cast<const char *>(outs.data()), (std::streamsize)(numEdges * sizeof(uint32_t)));
    if (numEdges % 2 == 1)
    {
        uint32_t zero_pad = 0;
        out.write(reinterpret_cast<const char *>(&zero_pad), sizeof(uint32_t));
    }
    out.write(reinterpret_cast<const char *>(edgeData.data()), (std::streamsize)(numEdges * sizeof(int32_t)));
    out.close();

    if (!out)
    {
        fprintf(stderr, "Write failed for %s\n", out_path.c_str());
        return 2;
    }
    return 0;
}
