#!/usr/bin/env python3
"""
E1-C: Zero-Leakage & Leave-One-Domain-Out (LODO) Random Forest Selector Trainer
      and Zero-Dependency C++ Header Exporter (core/include/rf_selector_generated.h).

Addresses Reviewer 2 (training/test isolation, prediction time transparency) and
Mind the Gap (IISWC'26, edge-weight skewness feature ablation: 8-feat vs 12-feat).

Expected input CSV schema:
  graph,domain,m,nnz,avg_nnz,max_nnz,dev_nnz,avg_weight,dev_weight,max_weight,
  weight_skewness,log_weight_iqr,deg_p99_ratio,two_hop_expansion,
  <config_1_ms>,<config_2_ms>,...
  (optional: best_delta_mult)

Usage:
  python3 scripts/hpdc/train_rf_selector.py \
      --data suitesparse_bench.csv \
      --exclude-main USA-road-d.NY USA-road-d.BAY ... \
      --out-header core/include/rf_selector_generated.h \
      --out-report results/e1c_selector_report.json
"""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Dict, List, Tuple

FEATURE_8 = [
    "m", "nnz", "avg_nnz", "max_nnz", "dev_nnz",
    "avg_weight", "dev_weight", "max_weight",
]
FEATURE_12 = FEATURE_8 + [
    "weight_skewness", "log_weight_iqr", "deg_p99_ratio", "two_hop_expansion",
]
CANDIDATE_CONFIGS = [
    "L1V_L2V", "L1NF_L2V", "L1FQ_L2V", "L1SLF_L2V",
    "L1V_L2DQ", "L1NF_L2DQ", "L1FQ_L2DQ", "L1SLF_L2DQ",
]


def load_rows(path: Path) -> Tuple[List[dict], List[str]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        configs = [c for c in CANDIDATE_CONFIGS if c in cols]
        if not configs:
            raise ValueError(f"No candidate config columns found in {cols}")
        rows = []
        for r in reader:
            row = {
                "graph": r["graph"],
                "domain": r.get("domain", "SuiteSparse"),
                "best_delta_mult": float(r.get("best_delta_mult", 4.0)),
            }
            for fn in FEATURE_12:
                row[fn] = float(r.get(fn, 0.0))
            times = {}
            for cfg in configs:
                val = float(r[cfg])
                if val > 0 and math.isfinite(val):
                    times[cfg] = val
            if len(times) != len(configs):
                continue
            row["times"] = times
            best_t = min(times.values())
            row["rel_perf"] = {cfg: best_t / times[cfg] for cfg in configs}
            rows.append(row)
        return rows, configs


def is_excluded(graph_name: str, exclude_patterns: List[str]) -> bool:
    low = graph_name.lower()
    for pat in exclude_patterns:
        if pat.lower() in low:
            return True
    return False


def heuristic_pick(row: dict, configs: List[str]) -> str:
    if row["dev_nnz"] > 10.0 or row["deg_p99_ratio"] > 6.0:
        pref = "L1SLF_L2DQ"
    elif row["m"] >= 1_000_000 and row["avg_nnz"] <= 4.0:
        pref = "L1SLF_L2DQ"
    elif row["avg_nnz"] > 3.5:
        pref = "L1FQ_L2V"
    else:
        pref = "L1V_L2V"
    return pref if pref in configs else configs[0]


# ---------------------------------------------------------------------------
# Pure-Python Decision Tree / Random Forest Regressor (no sklearn required,
# deterministic, and trivially exportable to zero-dependency C++ code!)
# ---------------------------------------------------------------------------
class RegNode:
    __slots__ = ("feat", "thresh", "left", "right", "value")

    def __init__(self, feat=-1, thresh=0.0, left=None, right=None, value=0.0):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.value = value


def fit_tree(X: List[List[float]], y: List[float], idxs: List[int],
             depth: int, max_depth: int, min_leaf: int,
             feat_subset: List[int]) -> RegNode:
    n = len(idxs)
    mean_y = sum(y[i] for i in idxs) / n
    if depth >= max_depth or n < 2 * min_leaf:
        return RegNode(value=mean_y)

    total_sum = sum(y[i] for i in idxs)
    best_gain = 1e-12
    best_feat = -1
    best_thresh = 0.0
    best_left: List[int] = []
    best_right: List[int] = []

    parent_var = sum((y[i] - mean_y) ** 2 for i in idxs)
    if parent_var < 1e-12:
        return RegNode(value=mean_y)

    for f in feat_subset:
        pairs = sorted((X[i][f], y[i], i) for i in idxs)
        # Evaluate up to 16 quantile thresholds for fast deterministic splitting
        step = max(1, n // 16)
        l_sum = 0.0
        l_cnt = 0
        for pos in range(n - 1):
            l_sum += pairs[pos][1]
            l_cnt += 1
            if l_cnt < min_leaf or (n - l_cnt) < min_leaf:
                continue
            if pairs[pos][0] == pairs[pos + 1][0]:
                continue
            if (pos % step) != 0 and pos != n - min_leaf - 1:
                continue
            r_cnt = n - l_cnt
            r_sum = total_sum - l_sum
            score = (l_sum * l_sum) / l_cnt + (r_sum * r_sum) / r_cnt
            base = (total_sum * total_sum) / n
            gain = score - base
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thresh = 0.5 * (pairs[pos][0] + pairs[pos + 1][0])

    if best_feat < 0:
        return RegNode(value=mean_y)

    best_left = [i for i in idxs if X[i][best_feat] <= best_thresh]
    best_right = [i for i in idxs if X[i][best_feat] > best_thresh]
    if len(best_left) < min_leaf or len(best_right) < min_leaf:
        return RegNode(value=mean_y)

    return RegNode(
        feat=best_feat,
        thresh=best_thresh,
        left=fit_tree(X, y, best_left, depth + 1, max_depth, min_leaf, feat_subset),
        right=fit_tree(X, y, best_right, depth + 1, max_depth, min_leaf, feat_subset),
        value=mean_y,
    )


def predict_tree(node: RegNode, x: List[float]) -> float:
    while node.feat >= 0:
        node = node.left if x[node.feat] <= node.thresh else node.right
    return node.value


class LightweightRF:
    def __init__(self, n_trees: int = 16, max_depth: int = 6, min_leaf: int = 4, seed: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_leaf = min_leaf
        self.seed = seed
        self.trees: List[RegNode] = []

    def fit(self, X: List[List[float]], y: List[float]) -> "LightweightRF":
        import random
        rng = random.Random(self.seed)
        n = len(X)
        d = len(X[0])
        m_try = max(2, int(math.sqrt(d)) + 1)
        self.trees = []
        for _ in range(self.n_trees):
            boot = [rng.randrange(n) for _ in range(n)]
            f_sub = sorted(rng.sample(range(d), min(m_try, d)))
            self.trees.append(fit_tree(X, y, boot, 0, self.max_depth, self.min_leaf, f_sub))
        return self

    def predict(self, x: List[float]) -> float:
        return sum(predict_tree(t, x) for t in self.trees) / len(self.trees)


def evaluate_split(train_rows: List[dict], test_rows: List[dict],
                   configs: List[str], feat_names: List[str],
                   n_trees: int, max_depth: int) -> dict:
    X_tr = [[r[fn] for fn in feat_names] for r in train_rows]
    models: Dict[str, LightweightRF] = {}
    for cfg in configs:
        y_tr = [r["rel_perf"][cfg] for r in train_rows]
        models[cfg] = LightweightRF(n_trees=n_trees, max_depth=max_depth).fit(X_tr, y_tr)

    # Best fixed config on training set
    best_fixed = max(
        configs,
        key=lambda c: statistics.mean(r["rel_perf"][c] for r in train_rows),
    )

    rf_rels, fixed_rels, heur_rels = [], [], []
    for r in test_rows:
        x = [r[fn] for fn in feat_names]
        pred_cfg = max(configs, key=lambda c: models[c].predict(x))
        rf_rels.append(r["rel_perf"][pred_cfg])
        fixed_rels.append(r["rel_perf"][best_fixed])
        heur_rels.append(r["rel_perf"][heuristic_pick(r, configs)])

    def summarize(vals: List[float]) -> dict:
        return {
            "mean_rel_perf": round(statistics.mean(vals), 4),
            "median_rel_perf": round(statistics.median(vals), 4),
            "cov_ge_090": round(sum(1 for v in vals if v >= 0.90) / len(vals), 4),
            "n": len(vals),
        }

    return {
        "best_fixed_name": best_fixed,
        "rf": summarize(rf_rels),
        "best_fixed": summarize(fixed_rels),
        "heuristic": summarize(heur_rels),
    }


def emit_tree_cpp(node: RegNode, indent: str = "    ") -> str:
    if node.feat < 0:
        return f"{indent}return {node.value:.6f}f;\n"
    return (
        f"{indent}if (f[{node.feat}] <= {node.thresh:.6f}f) {{\n"
        f"{emit_tree_cpp(node.left, indent + '  ')}"
        f"{indent}}} else {{\n"
        f"{emit_tree_cpp(node.right, indent + '  ')}"
        f"{indent}}}\n"
    )


def export_cpp_header(train_rows: List[dict], configs: List[str],
                      out_path: Path, n_trees: int, max_depth: int) -> None:
    X_tr = [[r[fn] for fn in FEATURE_12] for r in train_rows]
    models: Dict[str, LightweightRF] = {}
    for cfg in configs:
        y_tr = [r["rel_perf"][cfg] for r in train_rows]
        models[cfg] = LightweightRF(n_trees=n_trees, max_depth=max_depth).fit(X_tr, y_tr)

    y_delta = [r["best_delta_mult"] for r in train_rows]
    delta_rf = LightweightRF(n_trees=n_trees, max_depth=max_depth).fit(X_tr, y_delta)

    lines = [
        "#pragma once",
        "// Auto-generated zero-dependency C++ Random Forest selector (E1-C).",
        "// Input f[12] matches graph_info::to_feature_vector(f).",
        '#include "common.h"',
        "",
    ]

    for cfg in configs:
        for ti, tree in enumerate(models[cfg].trees):
            lines.append(f"static inline float rf_{cfg}_t{ti}(const float f[12]) {{")
            lines.append(emit_tree_cpp(tree, "    ").rstrip())
            lines.append("}")
        sum_expr = " + ".join(f"rf_{cfg}_t{ti}(f)" for ti in range(len(models[cfg].trees)))
        lines.append(f"static inline float rf_score_{cfg}(const float f[12]) {{")
        lines.append(f"    return ({sum_expr}) / {float(len(models[cfg].trees)):.1f}f;")
        lines.append("}")
        lines.append("")

    for ti, tree in enumerate(delta_rf.trees):
        lines.append(f"static inline float rf_delta_t{ti}(const float f[12]) {{")
        lines.append(emit_tree_cpp(tree, "    ").rstrip())
        lines.append("}")
    sum_d = " + ".join(f"rf_delta_t{ti}(f)" for ti in range(len(delta_rf.trees)))
    lines.append("static inline double mlmq_rf_predict_delta_mult(const float f[12]) {")
    lines.append(f"    return (double)(({sum_d}) / {float(len(delta_rf.trees)):.1f}f);")
    lines.append("}")
    lines.append("")
    lines.append("static inline mlmq_type mlmq_rf_predict_config(const float f[12], double *delta_mult_out) {")
    lines.append("    if (delta_mult_out) *delta_mult_out = mlmq_rf_predict_delta_mult(f);")
    lines.append(f"    mlmq_type best_cfg = {configs[0]};")
    lines.append(f"    float best_score = rf_score_{configs[0]}(f);")
    for cfg in configs[1:]:
        lines.append(f"    {{ float s = rf_score_{cfg}(f); if (s > best_score) {{ best_score = s; best_cfg = {cfg}; }} }}")
    lines.append("    return best_cfg;")
    lines.append("}")
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--exclude-main", nargs="*", default=[
        "USA-road", "delaunay_n", "circuit5M", "rmat", "web-Google",
        "amazon-2008", "wikipedia-20060925", "uk-2002", "arabic-2005", "sk-2005",
    ])
    ap.add_argument("--n-trees", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--out-header", type=Path, default=Path("core/include/rf_selector_generated.h"))
    ap.add_argument("--out-report", type=Path, default=Path("e1c_selector_report.json"))
    args = ap.parse_args()

    rows, configs = load_rows(args.data)
    train_pool = [r for r in rows if not is_excluded(r["graph"], args.exclude_main)]
    main_holdout = [r for r in rows if is_excluded(r["graph"], args.exclude_main)]

    report = {
        "total_rows": len(rows),
        "train_pool_zero_leakage": len(train_pool),
        "main_holdout": len(main_holdout),
        "configs": configs,
        "kfold_5": {},
        "lodo_cv": {},
        "main_holdout_eval": {},
    }

    # 1) 5-fold stratified-by-size CV on train_pool (8-feat vs 12-feat)
    sorted_pool = sorted(train_pool, key=lambda r: r["m"])
    for label, fset in [("feat8", FEATURE_8), ("feat12", FEATURE_12)]:
        fold_res = []
        for k in range(5):
            te = [r for i, r in enumerate(sorted_pool) if i % 5 == k]
            tr = [r for i, r in enumerate(sorted_pool) if i % 5 != k]
            if tr and te:
                fold_res.append(evaluate_split(tr, te, configs, fset, args.n_trees, args.max_depth))
        if fold_res:
            report["kfold_5"][label] = {
                "mean_rf_rel": round(statistics.mean(x["rf"]["mean_rel_perf"] for x in fold_res), 4),
                "mean_rf_cov090": round(statistics.mean(x["rf"]["cov_ge_090"] for x in fold_res), 4),
                "mean_fixed_rel": round(statistics.mean(x["best_fixed"]["mean_rel_perf"] for x in fold_res), 4),
                "mean_heur_rel": round(statistics.mean(x["heuristic"]["mean_rel_perf"] for x in fold_res), 4),
            }

    # 2) Leave-One-Domain-Out (LODO) CV
    domains = sorted(set(r["domain"] for r in rows))
    if len(domains) >= 2:
        for dom in domains:
            te = [r for r in rows if r["domain"] == dom]
            tr = [r for r in rows if r["domain"] != dom]
            if tr and te:
                report["lodo_cv"][dom] = {
                    "feat8": evaluate_split(tr, te, configs, FEATURE_8, args.n_trees, args.max_depth),
                    "feat12": evaluate_split(tr, te, configs, FEATURE_12, args.n_trees, args.max_depth),
                }

    # 3) Strict zero-leakage evaluation on main benchmark holdout
    if train_pool and main_holdout:
        report["main_holdout_eval"]["feat8"] = evaluate_split(
            train_pool, main_holdout, configs, FEATURE_8, args.n_trees, args.max_depth
        )
        report["main_holdout_eval"]["feat12"] = evaluate_split(
            train_pool, main_holdout, configs, FEATURE_12, args.n_trees, args.max_depth
        )

    # Export compiled C++ header trained strictly on zero-leakage train_pool
    if train_pool:
        export_cpp_header(train_pool, configs, args.out_header, args.n_trees, args.max_depth)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
