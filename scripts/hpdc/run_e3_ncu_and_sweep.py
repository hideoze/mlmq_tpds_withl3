#!/usr/bin/env python3
"""
E3: Hardware Microarchitecture Profiling (Deadlock-Free Unified Single-Kernel ncu),
    5-Stage clock64() Cycle Breakdown, and Hyperparameter Sensitivity Sweeps.
Directly addresses Reviewer 1 #5.
"""
import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

NCU_METRICS = ",".join([
    "smsp__sass_average_branch_targets_threads_uniform.pct",
    "smsp__thread_inst_executed_per_inst_executed.ratio",
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct",
    "smsp__warp_issue_stalled_wait_per_warp_active.pct",
    "l1tex__t_requests_pipe_lsu_mem_global_op_atom.sum",
    "lts__t_sectors_op_read.sum",
    "lts__t_sectors_op_write.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
])

CB_RE = re.compile(
    r"CYCLE_BREAKDOWN\s+queue=(\S+)\s+relax=([\d.]+)\s+l0_l1=([\d.]+)\s+"
    r"transfer=([\d.]+)\s+l2=([\d.]+)\s+idle=([\d.]+)\s+raw_cycles=(\S+)"
)
SOLVE_RE = re.compile(r"BENCH_SAMPLE\s+.*warmup=0\s+.*solve_ms=([\d.]+).*correct=(\d+)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--graphs-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--skip-ncu", action="store_true")
    ap.add_argument("--allow-local", action="store_true")
    args = ap.parse_args()

    if not args.allow_local and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm allocation (see AGENTS.md).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    graphs = json.loads(args.graphs_json.read_text())
    b = args.build_dir

    # --- E3-A: Deadlock-free ncu on UNIFIED_PERSISTENT_KERNEL binaries ---
    ncu_targets = [
        ("M1_L2DQ",      b / "mlmq_m1_ncu",   "L1N_L2DQ",   []),
        ("M4_Naive",     b / "mlmq_m4_ncu",   "L1V_L2DQ",   ["-w", "0"]),
        ("M4p_L1V_wb2",  b / "mlmq_full_ncu", "L1V_L2DQ",   ["-w", "2"]),
        ("L1NF_L2DQ",    b / "mlmq_full_ncu", "L1NF_L2DQ",  []),
        ("L1SLF_L2DQ",   b / "mlmq_full_ncu", "L1SLF_L2DQ", []),
    ]
    if not args.skip_ncu:
        for g in graphs:
            for label, binary, qname, extra in ncu_targets:
                if not binary.exists():
                    continue
                csv_out = args.out_dir / f"ncu_{g['name']}_{label}.csv"
                cmd = [
                    "ncu",
                    "--kernel-name", "regex:unified_sssp_kernel",
                    "--replay-mode", "kernel",
                    "--metrics", NCU_METRICS,
                    "--csv",
                    str(binary), "-i", g["path"], "-q", qname,
                    "-r", str(g.get("src", 0)), "-d", str(g.get("delta", 200000)),
                    "-X",  # skip CPU Dijkstra during ncu profiling
                ] + extra
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                csv_out.write_text(p.stdout)
                print(f"[NCU] {g['name']} {label} rc={p.returncode}", flush=True)

    # --- E3-B: 5-Stage clock64() Cycle Breakdown ---
    cb_targets = [
        ("M1_L2DQ",      b / "mlmq_m1_cycles",   "L1N_L2DQ",   []),
        ("M4_Naive",     b / "mlmq_m4_cycles",   "L1V_L2DQ",   ["-w", "0"]),
        ("M4p_L1V_wb2",  b / "mlmq_full_cycles", "L1V_L2DQ",   ["-w", "2"]),
        ("L1NF_L2DQ",    b / "mlmq_full_cycles", "L1NF_L2DQ",  []),
        ("L1SLF_L2DQ",   b / "mlmq_full_cycles", "L1SLF_L2DQ", []),
    ]
    cb_rows = []
    for g in graphs:
        for label, binary, qname, extra in cb_targets:
            if not binary.exists():
                continue
            cmd = [str(binary), "-i", g["path"], "-q", qname,
                   "-r", str(g.get("src", 0)), "-d", str(g.get("delta", 200000)), "-X"] + extra
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (args.out_dir / f"cycles_{g['name']}_{label}.log").write_text(p.stdout)
            m = CB_RE.search(p.stdout)
            if m:
                cb_rows.append({
                    "graph": g["name"], "variant": label, "queue": m.group(1),
                    "relax_pct": float(m.group(2)), "l0_l1_pct": float(m.group(3)),
                    "transfer_pct": float(m.group(4)), "l2_pct": float(m.group(5)),
                    "idle_pct": float(m.group(6)), "raw_cycles": m.group(7),
                })
    if cb_rows:
        with (args.out_dir / "e3_cycle_breakdown.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cb_rows[0].keys()))
            w.writeheader()
            w.writerows(cb_rows)

    # --- E3-C: Hyperparameter Sensitivity Sweeps ---
    sweep_rows = []
    full_bin = b / "mlmq_full"
    cap128_bin = b / "mlmq_cap128"
    env = os.environ.copy()
    env.update(MLMQ_BENCH="1", BENCH_WARMUPS="1", BENCH_REPEATS="3")

    if full_bin.exists():
        for g in graphs:
            base_d = int(g.get("delta", 200000))
            sweeps = (
                [("wb", str(w), full_bin, "L1V_L2DQ", ["-w", str(w), "-d", str(base_d)]) for w in (1, 2, 4, 8, 0)] +
                [("l2_batch", str(bs), full_bin, "L1SLF_L2DQ", ["-b", str(bs), "-d", str(base_d)]) for bs in (4, 8, 16, 32)] +
                [("bucket_max", str(bm), full_bin, "L1SLF_L2DQ", ["-m", str(bm), "-d", str(base_d)]) for bm in (1, 2, 4, 8)] +
                [("delta_mult", f"{mult}x", full_bin, "L1SLF_L2DQ", ["-d", str(max(1, int(base_d * mult)))]) for mult in (0.25, 0.5, 1.0, 2.0, 4.0)] +
                [("l1_cap", str(cap), cap128_bin if cap > 64 and cap128_bin.exists() else full_bin, "L1SLF_L2DQ", ["-c", str(cap), "-d", str(base_d)]) for cap in (32, 64, 128)]
            )
            for param, val, binary, qname, extra in sweeps:
                if not binary.exists():
                    continue
                cmd = [str(binary), "-i", g["path"], "-q", qname, "-r", str(g.get("src", 0))] + extra
                p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                times = [float(m.group(1)) for m in SOLVE_RE.finditer(p.stdout) if m.group(2) == "1"]
                if times:
                    times.sort()
                    sweep_rows.append({
                        "graph": g["name"], "param": param, "value": val,
                        "queue": qname, "median_solve_ms": round(times[len(times) // 2], 6),
                    })
    if sweep_rows:
        with (args.out_dir / "e3_sensitivity_sweeps.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

    print(f"[DONE] E3 profiling & sensitivity results written to {args.out_dir}")


if __name__ == "__main__":
    main()
