"""Collect every seed's results and build the comparison table (mean ± std over seeds).

Usage:
    python -m src.compare
"""
import json
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = {
    "XGBoost + rolling graph features (ours)": "artifacts/xgb*/results.json",
    "GINE + edge updates + reverse MP (ours)": "artifacts/gnn*/results.json",
}

# Minority-class F1 (%) on HI-Small, Table 2 of Egressy et al., "Provably Powerful
# Graph Neural Networks for Directed Multigraphs", AAAI 2024 (arXiv 2306.11586).
PAPER = {
    "XGBoost + GFs (paper)": "63.23 ± 0.17",
    "LightGBM + GFs (paper)": "62.86 ± 0.25",
    "GIN (paper)": "28.70 ± 1.13",
    "GIN + EU (paper)": "47.73 ± 7.86",
    "GIN + ReverseMP (paper)": "46.79 ± 4.97",
    "PNA (paper)": "56.77 ± 2.41",
    "Multi-GIN + EU (paper)": "64.79 ± 1.22",
    "Multi-PNA + EU (paper)": "68.16 ± 2.65",
}


def fmt(vals):
    v = np.array(vals) * 100
    return f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


def main():
    rows = []
    for name, pattern in MODELS.items():
        res = [json.loads(Path(f).read_text()) for f in sorted(glob(pattern))]
        if not res:
            continue
        rows.append({
            "model": name,
            "seeds": len(res),
            "test F1 (%)": fmt([r["test"]["f1"] for r in res]),
            "test PR-AUC (%)": fmt([r["test"]["pr_auc"] for r in res]),
            "test F1, no tail days (%)": fmt([r["test_no_tail"]["f1"] for r in res]),
            "test PR-AUC, no tail days (%)": fmt([r["test_no_tail"]["pr_auc"] for r in res]),
            "val F1 (%)": fmt([r["val"]["f1"] for r in res]),
            "val PR-AUC (%)": fmt([r["val"]["pr_auc"] for r in res]),
            "test precision (%)": fmt([r["test"]["precision"] for r in res]),
            "test recall (%)": fmt([r["test"]["recall"] for r in res]),
        })
    for name, f1 in PAPER.items():
        rows.append({"model": name, "test F1 (%)": f1})
    df = pd.DataFrame(rows).fillna("")
    out = Path("results")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "results_table.csv", index=False)
    (out / "results_table.md").write_text(df.to_markdown(index=False))
    print(df.to_markdown(index=False))


if __name__ == "__main__":
    main()
