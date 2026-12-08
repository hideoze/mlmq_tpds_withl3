#!/usr/bin/env bash
# Build the complete single-GPU HPDC 2027 ablation & profiling binary suite.
# Run on compile node (ada-709) or inside build step with matching target ARCH:
#   ARCH=sm_80 bash scripts/hpdc/build_hpdc_suite.sh tmp/hpdc_build_a100
#   ARCH=sm_89 bash scripts/hpdc/build_hpdc_suite.sh tmp/hpdc_build_4090
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ $# -ne 1 ]]; then
    echo "Usage: ARCH=sm_80|sm_89 $0 NEW_OUTPUT_DIR" >&2
    exit 2
fi

OUT=$1
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

ARCH=${ARCH:-sm_80}
COMPUTE=${ARCH/sm_/compute_}
NVCC=${NVCC:-nvcc}

if ! command -v "$NVCC" >/dev/null 2>&1; then
    echo "nvcc not found: $NVCC" >&2
    exit 2
fi

"$NVCC" --version > "$OUT/nvcc_version.txt"
echo "ARCH=$ARCH" > "$OUT/build.env"

COMMON_SRCS=("$ROOT/SSSP/main.cu" "$ROOT/SSSP/csr_graph.cu" "$ROOT/SSSP/sssp_run.cu")
BASE_FLAGS=(-O3 -m64 "-gencode=arch=${COMPUTE},code=${ARCH}" -rdc=true -Xptxas -v -w
            "-I$ROOT/core/include" -lcuda -lcudart)

build_one() {
    local name=$1
    shift
    echo "[BUILD] $name ($ARCH) ..."
    "$NVCC" "${COMMON_SRCS[@]}" -o "$OUT/$name" "${BASE_FLAGS[@]}" "$@" \
        > "$OUT/${name}.build.log" 2>&1
    # Extract ptxas register & local-memory spill summary for E3 reporting
    grep -E "Compiling entry function|Used [0-9]+ registers|spill" "$OUT/${name}.build.log" \
        > "$OUT/${name}.ptxas.txt" || true
    sha256sum "$OUT/$name" >> "$OUT/binaries.sha256"
}

# --- E1-A: Locked-Worker Hierarchy & Coordination Ablation Binaries ---
build_one mlmq_m0_srmw     -DL2_SRMW=true -DL0_MODE=0 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m1_l2only   -DL0_MODE=0 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m2_stage    -DL0_MODE=1 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m2_reg2     -DL0_MODE=2 -DL0_REG_CAP=2 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m2_reg4     -DL0_MODE=2 -DL0_REG_CAP=4 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m3_l1only   -DL0_MODE=0 -DACCESS_THROUGH=false -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m4_naive    -DL0_MODE=1 -DACCESS_THROUGH=false -DALG1_COOP=false -DMLMQ_DISABLE_HEAP_QUEUES

# --- E1-B / E4 / E1-C: Full 5x5 Orthogonal Matrix (incl. BGPQ & L2MPQ-C2S) + Adaptive ---
build_one mlmq_full        -DL0_MODE=1 -DACCESS_THROUGH=false -DALG1_COOP=true
build_one mlmq_full_work   -DL0_MODE=1 -DACCESS_THROUGH=false -DALG1_COOP=true -DWORK_COUNT=true
build_one mlmq_full_stale  -DL0_MODE=1 -DACCESS_THROUGH=false -DALG1_COOP=true -DENABLE_STALE_FILTER=true -DMLMQ_DISABLE_HEAP_QUEUES

# --- E2: Redundant Wavefront & Cascade Depth (RCD) + Time-Series Diagnostics ---
build_one mlmq_rcd         -DRCD_DIAG=true -DWORK_COUNT=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_rcd_m1      -DRCD_DIAG=true -DWORK_COUNT=true -DL0_MODE=0 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_rcd_m4      -DRCD_DIAG=true -DWORK_COUNT=true -DALG1_COOP=false -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_ts          -DRCD_DIAG=true -DTIME_SERIES_DIAG=true -DWORK_COUNT=true -DMLMQ_DISABLE_HEAP_QUEUES

# --- E3: Deadlock-Free Unified Single-Kernel Binaries for ncu & 5-Stage clock64() ---
build_one mlmq_m1_ncu      -DUNIFIED_PERSISTENT_KERNEL=true -DL0_MODE=0 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m4_ncu      -DUNIFIED_PERSISTENT_KERNEL=true -DALG1_COOP=false -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_full_ncu    -DUNIFIED_PERSISTENT_KERNEL=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m1_cycles   -DUNIFIED_PERSISTENT_KERNEL=true -DCYCLE_BREAKDOWN=true -DL0_MODE=0 -DACCESS_THROUGH=true -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_m4_cycles   -DUNIFIED_PERSISTENT_KERNEL=true -DCYCLE_BREAKDOWN=true -DALG1_COOP=false -DMLMQ_DISABLE_HEAP_QUEUES
build_one mlmq_full_cycles -DUNIFIED_PERSISTENT_KERNEL=true -DCYCLE_BREAKDOWN=true -DMLMQ_DISABLE_HEAP_QUEUES

# --- E3-C: Larger L1 Capacity Sweep Binary (MAX_L1_CAP=128) ---
build_one mlmq_cap128      -DMAX_L1_CAP=128 -DMLMQ_DISABLE_HEAP_QUEUES

# --- E5: Cross-Algorithm Generality (BFS & Async Delta-PageRank) ---
echo "[BUILD] mlmq_bfs ($ARCH) ..."
"$NVCC" "$ROOT/BFS/bfs.cu" "$ROOT/SSSP/csr_graph.cu" -o "$OUT/mlmq_bfs" \
    "${BASE_FLAGS[@]}" "-I$ROOT/SSSP" > "$OUT/mlmq_bfs.build.log" 2>&1
sha256sum "$OUT/mlmq_bfs" >> "$OUT/binaries.sha256"

echo "[BUILD] mlmq_bfs_work ($ARCH) ..."
"$NVCC" "$ROOT/BFS/bfs.cu" "$ROOT/SSSP/csr_graph.cu" -o "$OUT/mlmq_bfs_work" \
    "${BASE_FLAGS[@]}" "-I$ROOT/SSSP" -DWORK_COUNT=true > "$OUT/mlmq_bfs_work.build.log" 2>&1
sha256sum "$OUT/mlmq_bfs_work" >> "$OUT/binaries.sha256"

echo "[BUILD] mlmq_pagerank ($ARCH) ..."
"$NVCC" "$ROOT/PageRank/pagerank.cu" "$ROOT/SSSP/csr_graph.cu" -o "$OUT/mlmq_pagerank" \
    "${BASE_FLAGS[@]}" "-I$ROOT/SSSP" > "$OUT/mlmq_pagerank.build.log" 2>&1
sha256sum "$OUT/mlmq_pagerank" >> "$OUT/binaries.sha256"

echo "[BUILD] mlmq_pagerank_work ($ARCH) ..."
"$NVCC" "$ROOT/PageRank/pagerank.cu" "$ROOT/SSSP/csr_graph.cu" -o "$OUT/mlmq_pagerank_work" \
    "${BASE_FLAGS[@]}" "-I$ROOT/SSSP" -DWORK_COUNT=true > "$OUT/mlmq_pagerank_work.build.log" 2>&1
sha256sum "$OUT/mlmq_pagerank_work" >> "$OUT/binaries.sha256"

# --- Host E4-W Reweight Tool ---
g++ -O3 -std=c++17 "$ROOT/graph_transform/reweight_gr.cpp" -o "$OUT/reweight_gr"
sha256sum "$OUT/reweight_gr" >> "$OUT/binaries.sha256"

echo "[DONE] All HPDC single-GPU binaries built in $OUT"
