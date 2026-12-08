#!/usr/bin/env python3
"""
E5: Cross-Algorithm Generality Runner (Fair Single-GPU BFS + Async Delta-PageRank).
Addresses Reviewer 1 (M1: generality beyond SSSP) and Reviewer 2 (fair BFS).
"""
import argparse
import csv
import json
import os
import re
import statistics
import subprocess
from pathlib import Path

BFS_RE = re.compile(
    r"BFS_SAMPLE\s+src=(\d+)\s+sample=(\d+)\s+warmup=(\d+)\s+queue=(\S+)\s+delta=(\d+)\s+"
    r"solve_ms=([\d.]+)\s+work=(\d+)\s+edges=(\d+)\s+opt_edges=(\d+)\s+correct=(\d+)"
)
PR_RE = re.compile(
    r"PR_SAMPLE\s+sample=(\d+)\s+warmup=(\d+)\s+queue=(\S+)\s+delta=(\d+)\s+eps=(\S+)\s+"
    r"solve_ms=([\d.]+)\s+pushes=(\d+)\s+edges=(\d+)\s+max_res=(\S+)\s+l1_err=(\S+)\s+converged=(\d+)"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--graphs-json", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--pr-eps", type=float, default=1e-4)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--allow-local", action="store_true")
    args = ap.parse_args()

    if not args.allow_local and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm allocation (see AGENTS.md).")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    graphs = json.loads(args.graphs_json.read_text())
    b = args.build_dir

    env = os.environ.copy()
    env.update(MLMQ_BENCH="1", BENCH_WARMUPS=str(args.warmups), BENCH_REPEATS=str(args.repeats))

    # --- E5-A: Fair Asynchronous Persistent BFS ---
    bfs_rows = []
    bfs_bin = b / "mlmq_bfs"
    bfs_work_bin = b / "mlmq_bfs_work"
    if bfs_bin.exists():
        for g in graphs:
            for q in ("L1N_L2V", "L1V_L2V", "L1SLF_L2V", "L1SLF_L2DQ"):
                cmd = [str(bfs_bin), "-i", g["path"], "-q", q, "-r", str(g.get("src", 0)), "-d", "2"]
                p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                (args.out_dir / f"bfs_{g['name']}_{q}.log").write_text(p.stdout)
                formal = [m for m in BFS_RE.finditer(p.stdout) if m.group(3) == "0"]
                ok = (p.returncode == 0 and len(formal) == args.repeats and all(m.group(10) == "1" for m in formal))
                times = [float(m.group(6)) for m in formal]

                # Separate work-count pass (does not pollute solve_ms)
                work_cnt, edge_cnt = 0, 0
                if bfs_work_bin.exists():
                    pw = subprocess.run(
                        [str(bfs_work_bin), "-i", g["path"], "-q", q, "-r", str(g.get("src", 0)), "-d", "2", "-X"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    )
                    mw = BFS_RE.search(pw.stdout)
                    if mw:
                        work_cnt, edge_cnt = int(mw.group(7)), int(mw.group(8))

                row = {
                    "graph": g["name"], "queue": q, "valid": int(ok),
                    "median_solve_ms": round(statistics.median(times), 6) if times else None,
                    "work": work_cnt, "edges": edge_cnt,
                }
                bfs_rows.append(row)
                print(json.dumps({"app": "BFS", **row}), flush=True)

    if bfs_rows:
        with (args.out_dir / "e5_bfs_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(bfs_rows[0].keys()))
            w.writeheader()
            w.writerows(bfs_rows)

    # --- E5-B: Asynchronous Residual-Driven Delta-PageRank ---
    pr_rows = []
    pr_bin = b / "mlmq_pagerank"
    pr_work_bin = b / "mlmq_pagerank_work"
    if pr_bin.exists():
        for g in graphs:
            for q in ("L1N_L2V", "L1V_L2V", "L1FQ_L2V", "L1SLF_L2V", "L1V_L2DQ", "L1SLF_L2DQ"):
                cmd = [str(pr_bin), "-i", g["path"], "-q", q, "-e", str(args.pr_eps), "-d", "2000"]
                p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                (args.out_dir / f"pr_{g['name']}_{q}.log").write_text(p.stdout)
                formal = [m for m in PR_RE.finditer(p.stdout) if m.group(2) == "0"]
                ok = (p.returncode == 0 and len(formal) == args.repeats and all(m.group(11) == "1" for m in formal))
                times = [float(m.group(6)) for m in formal]

                pushes, edges = 0, 0
                if pr_work_bin.exists():
                    pw = subprocess.run(
                        [str(pr_work_bin), "-i", g["path"], "-q", q, "-e", str(args.pr_eps), "-d", "2000", "-X"],
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                    )
                    mw = PR_RE.search(pw.stdout)
                    if mw:
                        pushes, edges = int(mw.group(7)), int(mw.group(8))

                row = {
                    "graph": g["name"], "queue": q, "eps": args.pr_eps, "valid": int(ok),
                    "median_solve_ms": round(statistics.median(times), 6) if times else None,
                    "pushes": pushes, "edges": edges,
                    "max_res": formal[-1].group(9) if formal else "",
                    "l1_err": formal[-1].group(10) if formal else "",
                }
                pr_rows.append(row)
                print(json.dumps({"app": "PageRank", **row}), flush=True)

    if pr_rows:
        with (args.out_dir / "e5_pagerank_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(pr_rows[0].keys()))
            w.writeheader()
            w.writerows(pr_rows)

    print(f"[DONE] E5 generality results written to {args.out_dir}")


if __name__ == "__main__":
    main()
