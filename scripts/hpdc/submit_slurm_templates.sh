#!/usr/bin/env bash
# Ready-to-use Slurm sbatch templates for HPDC 2027 single-GPU ablations.
# Strictly adheres to AGENTS.md:
#   - Compile on ada-709 with ARCH matching the target partition (sm_80 / sm_89)
#   - Always specify --mem explicitly
#   - Never run GPU kernels on ada-709
#   - Check nvidia-smi & nvidia-smi topo -m inside allocation

cat <<'EOF'
=== 1) Compile on ada-709 (local edit/compile node) ===
# For A100 (sm_80):
ARCH=sm_80 bash scripts/hpdc/build_hpdc_suite.sh tmp/hpdc_a100_build

# For RTX 4090 (sm_89):
ARCH=sm_89 bash scripts/hpdc/build_hpdc_suite.sh tmp/hpdc_4090_build

=== 2) Example graphs_core.json ===
[
  {"name": "NY",           "path": "/a100-data1/Dingzhong/mlmq/data/sssp-int/USA-road-d.NY.gr",  "src": 0, "delta": 200000},
  {"name": "CAL",          "path": "/a100-data1/Dingzhong/mlmq/data/USA-road-d.CAL.gr",          "src": 0, "delta": 200000},
  {"name": "USA",          "path": "/a100-data1/Dingzhong/mlmq/data/sssp-int/USA-road-d.USA.gr", "src": 0, "delta": 200000},
  {"name": "delaunay_n22", "path": "/a100-data1/Dingzhong/mlmq/data/delaunay_n22.gr",            "src": 0, "delta": 1000},
  {"name": "circuit5M",    "path": "/a100-data1/Dingzhong/mlmq/data/circuit5M.gr",               "src": 0, "delta": 1000},
  {"name": "rmat20",       "path": "/a100-data1/Dingzhong/mlmq/data/rmat20.gr",                  "src": 0, "delta": 100},
  {"name": "web-Google",   "path": "/a100-data1/Dingzhong/mlmq/data/web-Google.gr",              "src": 0, "delta": 100}
]

=== 3) Submit E1-A + E1-B on ada-A100 (sm_80) ===
sbatch --partition=a100 --gres=gpu:1 --mem=64G --time=02:00:00 \
  --job-name=mlmq_e1_a100 --output=tmp/hpdc_e1_a100_%j.log \
  --wrap="python3 scripts/hpdc/run_e1_ablation.py \
    --build-dir tmp/hpdc_a100_build \
    --graphs-json tmp/graphs_core.json \
    --out-dir tmp/hpdc_e1_a100_\${SLURM_JOB_ID} \
    --suite both"

=== 4) Submit E2 RCD + Time-Series on 8 Road Networks (ada-A100) ===
sbatch --partition=a100 --gres=gpu:1 --mem=64G --time=02:00:00 \
  --job-name=mlmq_e2_rcd --output=tmp/hpdc_e2_rcd_%j.log \
  --wrap="python3 scripts/hpdc/run_e2_rcd.py \
    --build-dir tmp/hpdc_a100_build \
    --graphs-json tmp/graphs_roads8.json \
    --out-dir tmp/hpdc_e2_rcd_\${SLURM_JOB_ID} \
    --with-timeseries"

=== 5) Submit E3 ncu + 5-Stage Cycles + Sweeps on ada-A100 ===
sbatch --partition=a100 --gres=gpu:1 --mem=64G --time=02:00:00 \
  --job-name=mlmq_e3_ncu --output=tmp/hpdc_e3_ncu_%j.log \
  --wrap="python3 scripts/hpdc/run_e3_ncu_and_sweep.py \
    --build-dir tmp/hpdc_a100_build \
    --graphs-json tmp/graphs_core.json \
    --out-dir tmp/hpdc_e3_a100_\${SLURM_JOB_ID}"

=== 6) Submit E1 on ada-4090 (sm_89, cross-architecture validation) ===
sbatch --partition=4090 --gres=gpu:1 --mem=48G --time=02:00:00 \
  --job-name=mlmq_e1_4090 --output=tmp/hpdc_e1_4090_%j.log \
  --wrap="python3 scripts/hpdc/run_e1_ablation.py \
    --build-dir tmp/hpdc_4090_build \
    --graphs-json tmp/graphs_core.json \
    --out-dir tmp/hpdc_e1_4090_\${SLURM_JOB_ID} \
    --suite e1a"

=== 7) Submit E5 Cross-Algorithm Generality (BFS + Async Delta-PageRank) on ada-A100 ===
sbatch --partition=a100 --gres=gpu:1 --mem=64G --time=02:00:00 \
  --job-name=mlmq_e5_gen --output=tmp/hpdc_e5_gen_%j.log \
  --wrap="python3 scripts/hpdc/run_e5_generality.py \
    --build-dir tmp/hpdc_a100_build \
    --graphs-json tmp/graphs_core.json \
    --out-dir tmp/hpdc_e5_a100_\${SLURM_JOB_ID}"
EOF
