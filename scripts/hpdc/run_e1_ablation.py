#!/usr/bin/env python3
"""
E1-A (M0->M4+ Locked-Worker Hierarchy & Coordination Ablation) and
E1-B (Full 5x5 Orthogonal L1 x L2 Policy Matrix incl. L2MPQ-C2S).

Must run inside a Slurm GPU allocation (AGENTS.md). Verifies GPU is idle before
running, performs 2 interleaved rounds (order reversed in round 1), 1 warmup +
5 timed repeats per cell, and verifies every query's exactness.
"""
import argparse
import csv
import json
import os
import re
import socket
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

SAMPLE_RE = re.compile(
    r"BENCH_SAMPLE\s+src=(\d+)\s+sample=(\d+)\s+warmup=(\d+)\s+queue=(\S+)\s+"
    r"delta=([\d.]+)\s+feature_ms=([\d.]+)\s+infer_ms=([\d.]+)\s+reinit_ms=([\d.]+)\s+"
    r"solve_ms=([\d.]+)\s+d2h_ms=([\d.]+)\s+e2e_query_ms=([\d.]+)\s+"
    r"work=(\d+)\s+comp=(\d+)\s+opt_edges=(\d+)\s+correct=(\d+)"
)


def slurm_gpu_preflight(out_dir: Path, allow_local: bool = False) -> None:
    if not allow_local and not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Must run inside a Slurm allocation (SLURM_JOB_ID not set; see AGENTS.md).")
    for name, cmd in [
        ("gpu", ["nvidia-smi"]),
        ("topo", ["nvidia-smi", "topo", "-m"]),
        ("apps", ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]),
    ]:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        (out_dir / f"preflight_{name}.log").write_text(p.stdout)
        if p.returncode != 0:
            raise RuntimeError(f"Preflight command failed: {cmd}")
        if name == "apps" and p.stdout.strip():
            raise RuntimeError(f"Allocated GPU is occupied by another process: {p.stdout.strip()}")


def run_cell(binary: Path, graph: Path, queue: str, delta: int, src: int,
             extra_args: List[str], warmups: int, repeats: int,
             log_path: Path, timeout_s: int = 300) -> dict:
    env = os.environ.copy()
    env.update(
        MLMQ_BENCH="1",
        BENCH_WARMUPS=str(warmups),
        BENCH_REPEATS=str(repeats),
        BENCH_SOURCE=str(src),
    )
    cmd = [str(binary), "-i", str(graph), "-q", queue, "-r", str(src)]
    if delta > 0:
        cmd += ["-d", str(delta)]
    cmd += extra_args

    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, timeout=timeout_s)
    log_path.write_text(p.stdout)

    samples = []
    for m in SAMPLE_RE.finditer(p.stdout):
        samples.append({
            "src": int(m.group(1)),
            "sample": int(m.group(2)),
            "warmup": int(m.group(3)),
            "queue": m.group(4),
            "delta": float(m.group(5)),
            "feature_ms": float(m.group(6)),
            "infer_ms": float(m.group(7)),
            "reinit_ms": float(m.group(8)),
            "solve_ms": float(m.group(9)),
            "d2h_ms": float(m.group(10)),
            "e2e_query_ms": float(m.group(11)),
            "work": int(m.group(12)),
            "comp": int(m.group(13)),
            "opt_edges": int(m.group(14)),
            "correct": int(m.group(15)),
        })

    formal = [s for s in samples if s["warmup"] == 0]
    ok = (p.returncode == 0 and len(formal) == repeats and all(s["correct"] == 1 for s in samples))
    return {
        "rc": p.returncode,
        "valid": ok,
        "formal_count": len(formal),
        "solve_ms_list": [s["solve_ms"] for s in formal],
        "e2e_ms_list": [s["e2e_query_ms"] for s in formal],
        "median_solve_ms": statistics.median([s["solve_ms"] for s in formal]) if formal else None,
        "work": formal[0]["work"] if formal else 0,
        "comp": formal[0]["comp"] if formal else 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True, type=Path)
    ap.add_argument("--graphs-json", required=True, type=Path,
                    help="JSON list of {name, path, src, delta} entries")
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--suite", choices=["e1a", "e1b", "both"], default="both")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--warmups", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--allow-local", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    slurm_gpu_preflight(args.out_dir, allow_local=args.allow_local)

    graphs = json.loads(args.graphs_json.read_text())
    bdir = args.build_dir

    # E1-A: M0 -> M1 -> M2 -> M3 -> M4 -> M4+ -> M5(SLF) locked-worker ladder
    e1a_variants: List[Tuple[str, Path, str, List[str]]] = [
        ("M0_SRMW_L2DQ",      bdir / "mlmq_m0_srmw",    "L1N_L2SRMW_DQ", []),
        ("M1_MRMW_L2DQ",      bdir / "mlmq_m1_l2only",  "L1N_L2DQ",      []),
        ("M2_L0Stage_L2DQ",   bdir / "mlmq_m2_stage",   "L1N_L2DQ",      []),
        ("M2_L0Reg2_L2DQ",    bdir / "mlmq_m2_reg2",    "L1N_L2DQ",      []),
        ("M3_L1Only_L2DQ",    bdir / "mlmq_m3_l1only",  "L1V_L2DQ",      ["-w", "0"]),
        ("M4_Naive_L2DQ",     bdir / "mlmq_m4_naive",   "L1V_L2DQ",      ["-w", "0"]),
        ("M4p_Alg1_wbInf",    bdir / "mlmq_full",       "L1V_L2DQ",      ["-w", "0"]),
        ("M4p_Alg1_wb2",      bdir / "mlmq_full",       "L1V_L2DQ",      ["-w", "2"]),
        ("M5_L1SLF_L2DQ",     bdir / "mlmq_full",       "L1SLF_L2DQ",    []),
        ("M5_L1SLF_StaleFlt", bdir / "mlmq_full_stale", "L1SLF_L2DQ",    []),
        # Parallel L2V ladder to confirm hierarchy gains are L2-independent
        ("M1_MRMW_L2V",       bdir / "mlmq_m1_l2only",  "L1N_L2V",       []),
        ("M4_Naive_L2V",      bdir / "mlmq_m4_naive",   "L1V_L2V",       ["-w", "0"]),
        ("M4p_Alg1_L2V_wb2",  bdir / "mlmq_full",       "L1V_L2V",       ["-w", "2"]),
        ("M5_L1FQ_L2V",       bdir / "mlmq_full",       "L1FQ_L2V",      []),
    ]

    # E1-B: Full 5x5 orthogonal L1 x L2 policy matrix (incl. L2MPQ-C2S)
    l1_list = ["L1N", "L1V", "L1NF", "L1FQ", "L1SLF"]
    l2_list = ["L2V", "L2DQ", "L2PQ", "L2MPQ", "L2MPQ_C2S"]
    e1b_variants: List[Tuple[str, Path, str, List[str]]] = []
    for l2 in l2_list:
        for l1 in l1_list:
            qname = f"{l1}_{l2}"
            bin_path = (bdir / "mlmq_m2_stage") if (l1 == "L1N" and l2 in ("L2V", "L2DQ")) else (bdir / "mlmq_full")
            extra = ["-t", "4", "-p", "8"] if l2 == "L2MPQ_C2S" else (["-w", "2"] if l1 == "L1V" else [])
            e1b_variants.append((f"M5_{qname}", bin_path, qname, extra))

    selected: List[Tuple[str, List[Tuple[str, Path, str, List[str]]]]] = []
    if args.suite in ("e1a", "both"):
        selected.append(("e1a", e1a_variants))
    if args.suite in ("e1b", "both"):
        selected.append(("e1b", e1b_variants))

    for tag, variants in selected:
        records = []
        for rnd in range(args.rounds):
            vlist = variants if rnd % 2 == 0 else list(reversed(variants))
            for g in graphs:
                for label, bpath, qname, extra in vlist:
                    if not bpath.exists():
                        print(f"[SKIP] missing binary {bpath}", flush=True)
                        continue
                    log_file = args.out_dir / f"{tag}_r{rnd}_{g['name']}_{label}.log"
                    try:
                        res = run_cell(
                            bpath, Path(g["path"]), qname, int(g.get("delta", 200000)),
                            int(g.get("src", 0)), extra, args.warmups, args.repeats, log_file
                        )
                    except subprocess.TimeoutExpired:
                        res = {"rc": -1, "valid": False, "timeout": True, "solve_ms_list": []}
                    rec = {"suite": tag, "round": rnd, "graph": g["name"], "variant": label,
                           "queue": qname, **res}
                    records.append(rec)
                    print(json.dumps(rec), flush=True)

        (args.out_dir / f"{tag}_records.json").write_text(json.dumps(records, indent=2) + "\n")

        # Aggregate across interleaved rounds (median + IQR)
        by_key: Dict[Tuple[str, str], List[float]] = {}
        for r in records:
            if r["valid"]:
                by_key.setdefault((r["graph"], r["variant"]), []).extend(r["solve_ms_list"])

        summary_rows = []
        for (gname, vlabel), vals in sorted(by_key.items()):
            svals = sorted(vals)
            q25 = svals[len(svals) // 4]
            q75 = svals[(3 * len(svals)) // 4]
            summary_rows.append({
                "graph": gname,
                "variant": vlabel,
                "samples": len(svals),
                "median_solve_ms": round(statistics.median(svals), 6),
                "iqr_ms": round(q75 - q25, 6),
                "min_ms": round(svals[0], 6),
                "max_ms": round(svals[-1], 6),
            })

        if summary_rows:
            with (args.out_dir / f"{tag}_summary.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                w.writeheader()
                w.writerows(summary_rows)

    print(f"[DONE] E1 results written to {args.out_dir} on {socket.gethostname()}")


if __name__ == "__main__":
    main()
