#!/usr/bin/env python3
"""
E2: Redundant Wavefront & Cascade Depth (RCD) + 8-Road-Network Two-Regime Runner.
Directly addresses Reviewer 1 #2 (quantifying redundant wavefronts & NY vs. USA contrast).

Uses isolated diagnostic binaries (mlmq_rcd, mlmq_rcd_m1, mlmq_rcd_m4, mlmq_ts)
that are completely separate from timed performance runs.
"""
import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

RCD_RE = re.compile(
    r"RCD_DIAG\s+queue=(\S+)\s+pop_total=(\d+)\s+pop_stale=(\d+)\(([\d.]+)\)\s+"
    r"pop_subopt=(\d+)\(([\d.]+)\)\s+pop_opt=(\d+)\s+relax_total=(\d+)\s+relax_opt=(\d+)\s+"
    r"rcd_1=(\d+)\s+rcd_2_5=(\d+)\s+rcd_6_20=(\d+)\s+rcd_21_100=(\d+)\s+rcd_gt100=(\d+)\s+"
    r"casc_frac=([\d.]+)\s+mean_rcd=([\d.]+)\s+max_rcd=(\d+)"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--graphs-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--with-timeseries", action="store_true")
    ap.add_argument("--allow-local", action="store_true")
    args = ap.parse_args()

    if not args.allow_local and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm allocation (see AGENTS.md).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    graphs = json.loads(args.graphs_json.read_text())
    b = args.build_dir

    configs = [
        ("M1_L2DQ",          b / "mlmq_rcd_m1", "L1N_L2DQ",   []),
        ("M4_Naive_L1V_DQ",  b / "mlmq_rcd_m4", "L1V_L2DQ",   ["-w", "0"]),
        ("M4p_L1V_wb2_DQ",   b / "mlmq_rcd",    "L1V_L2DQ",   ["-w", "2"]),
        ("L1V_L2V",          b / "mlmq_rcd",    "L1V_L2V",    ["-w", "2"]),
        ("L1NF_L2DQ",        b / "mlmq_rcd",    "L1NF_L2DQ",  []),
        ("L1SLF_L2DQ",       b / "mlmq_rcd",    "L1SLF_L2DQ", []),
    ]

    rows = []
    for g in graphs:
        for label, binary, qname, extra in configs:
            if not binary.exists():
                continue
            cmd = [str(binary), "-i", g["path"], "-q", qname,
                   "-r", str(g.get("src", 0)), "-d", str(g.get("delta", 200000))]
            if g.get("oracle"):
                cmd += ["-o", g["oracle"]]
            cmd += extra

            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (args.out_dir / f"rcd_{g['name']}_{label}.log").write_text(p.stdout)
            m = RCD_RE.search(p.stdout)
            if not m:
                print(f"[WARN] No RCD_DIAG line for {g['name']} {label} (rc={p.returncode})", flush=True)
                continue
            row = {
                "graph": g["name"],
                "variant": label,
                "queue": m.group(1),
                "pop_total": int(m.group(2)),
                "pop_stale": int(m.group(3)),
                "pop_stale_rate": float(m.group(4)),
                "pop_subopt": int(m.group(5)),
                "pop_subopt_rate": float(m.group(6)),
                "pop_opt": int(m.group(7)),
                "relax_total": int(m.group(8)),
                "relax_opt": int(m.group(9)),
                "rcd_1": int(m.group(10)),
                "rcd_2_5": int(m.group(11)),
                "rcd_6_20": int(m.group(12)),
                "rcd_21_100": int(m.group(13)),
                "rcd_gt100": int(m.group(14)),
                "casc_frac": float(m.group(15)),
                "mean_rcd": float(m.group(16)),
                "max_rcd": int(m.group(17)),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

        if args.with_timeseries and (b / "mlmq_ts").exists():
            for qname in ("L1V_L2V", "L1SLF_L2DQ"):
                cmd = [str(b / "mlmq_ts"), "-i", g["path"], "-q", qname,
                       "-r", str(g.get("src", 0)), "-d", str(g.get("delta", 200000))]
                if g.get("oracle"):
                    cmd += ["-o", g["oracle"]]
                p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                (args.out_dir / f"ts_{g['name']}_{qname}.log").write_text(p.stdout)

    if rows:
        with (args.out_dir / "e2_rcd_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"[DONE] E2 RCD results written to {args.out_dir}")


if __name__ == "__main__":
    main()
