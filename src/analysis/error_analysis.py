"""Step 5: which laundering patterns do the models catch or miss?

HI-Small_Patterns.txt lists 370 laundering "attempts", each tagged with a
pattern type (FAN-OUT, CYCLE, SCATTER-GATHER, ...). We match those transactions
back to our table, then measure on the TEST split:

  * transaction recall per pattern  : share of the pattern's laundering transactions flagged
  * attempt detection per pattern   : share of attempts with at least ONE transaction flagged
                                      (in practice one alert is enough to open an investigation)

Each model is scored per seed with that seed's own validation-tuned threshold,
and we report the mean over seeds.

Usage:
    python -m src.analysis.error_analysis
"""
import argparse
import json
import re
from glob import glob
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

MODELS = {"XGBoost": "artifacts/xgb*", "GNN": "artifacts/gnn*"}


def parse_patterns(path):
    rows, pattern, attempt = [], None, -1
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("BEGIN LAUNDERING ATTEMPT"):
            attempt += 1
            m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", line)
            pattern = m.group(1)
        elif line.startswith("END LAUNDERING ATTEMPT") or not line:
            continue
        else:
            p = line.split(",")
            rows.append({
                "attempt_id": attempt, "pattern": pattern,
                "ts": pd.to_datetime(p[0], format="%Y/%m/%d %H:%M"),
                "from_bank": int(p[1]), "from_account": p[2],
                "to_bank": int(p[3]), "to_account": p[4],
                "amount_paid": round(float(p[7]), 2), "payment_currency": p[8],
            })
    return pd.DataFrame(rows)


def load_model_flags(test_ids):
    """Per model: list of (probs, threshold) per seed, all aligned to test tx_id order."""
    out = {}
    for name, pattern in MODELS.items():
        seeds = []
        for d in sorted(glob(pattern)):
            probs = np.load(f"{d}/test_probs.npy")
            assert len(probs) == len(test_ids), f"{d}: prediction count mismatch"
            thr = json.loads(Path(f"{d}/results.json").read_text())["threshold"]
            seeds.append(probs >= thr)
        out[name] = np.stack(seeds)  # (n_seeds, n_test)
    return out


def main(db, patterns_path):
    con = duckdb.connect(db, read_only=True)
    pat = parse_patterns(patterns_path)
    con.register("pat", pat)
    # Match pattern rows back to our transactions (same time, accounts, amount, currency).
    matched = con.execute("""
        SELECT p.attempt_id, p.pattern, t.tx_id, t.split, t.is_laundering
        FROM pat p JOIN transactions t
          ON t.ts = p.ts AND t.from_bank = p.from_bank AND t.from_account = p.from_account
         AND t.to_bank = p.to_bank AND t.to_account = p.to_account
         AND round(t.amount_paid, 2) = p.amount_paid AND t.payment_currency = p.payment_currency
        QUALIFY row_number() OVER (PARTITION BY t.tx_id ORDER BY p.attempt_id) = 1
    """).df()
    test = con.execute("""
        SELECT tx_id, is_laundering, payment_format, ts FROM transactions
        WHERE split = 'test' ORDER BY tx_id
    """).df()
    n_laund_all = con.execute("SELECT sum(is_laundering) FROM transactions").fetchall()[0][0]
    con.close()

    print(f"Pattern file: {len(pat):,} rows in {pat.attempt_id.nunique()} attempts; "
          f"matched {len(matched):,} transactions "
          f"({matched.is_laundering.sum():,} of {int(n_laund_all):,} laundering tx overall)")

    flags = load_model_flags(test.tx_id.to_numpy())
    pos_of = pd.Series(np.arange(len(test)), index=test.tx_id)

    mt = matched[matched.split == "test"].copy()
    mt["pos"] = pos_of.loc[mt.tx_id].to_numpy()
    # Laundering test transactions not covered by any listed attempt.
    other = test[(test.is_laundering == 1) & ~test.tx_id.isin(mt.tx_id)]
    other = pd.DataFrame({"attempt_id": -1, "pattern": "(not in pattern file)",
                          "tx_id": other.tx_id, "pos": pos_of.loc[other.tx_id].to_numpy()})
    mt = pd.concat([mt[["attempt_id", "pattern", "tx_id", "pos"]], other], ignore_index=True)

    rows = []
    for pattern, grp in mt.groupby("pattern"):
        r = {"pattern": pattern, "test laundering tx": len(grp),
             "attempts": grp.attempt_id.nunique() if pattern != "(not in pattern file)" else ""}
        for name, f in flags.items():
            hit = f[:, grp.pos.to_numpy()]  # (seeds, tx)
            r[f"{name} tx recall (%)"] = round(100 * hit.mean(), 1)
            if pattern != "(not in pattern file)":
                att = pd.DataFrame(hit.T).groupby(grp.attempt_id.to_numpy()).any()  # attempt x seed
                r[f"{name} attempts detected (%)"] = round(100 * att.to_numpy().mean(), 1)
        rows.append(r)
    table = pd.DataFrame(rows).sort_values("test laundering tx", ascending=False)

    # Agreement between models (a transaction counts as flagged if most seeds flag it).
    maj = {n: f.mean(0) >= 0.5 for n, f in flags.items()}
    lp = test.is_laundering.to_numpy() == 1
    x, g = maj["XGBoost"], maj["GNN"]
    overlap = pd.DataFrame([
        {"group": "caught by both", "laundering tx": int((x & g & lp).sum())},
        {"group": "only XGBoost", "laundering tx": int((x & ~g & lp).sum())},
        {"group": "only GNN", "laundering tx": int((~x & g & lp).sum())},
        {"group": "missed by both", "laundering tx": int((~x & ~g & lp).sum())},
    ])

    # Where do false alarms come from? (XGBoost, majority vote over seeds)
    fp = test[x & ~lp].payment_format.value_counts().rename("XGBoost false positives")
    fp_g = test[g & ~lp].payment_format.value_counts().rename("GNN false positives")
    fps = pd.concat([fp, fp_g], axis=1).fillna(0).astype(int)

    out = Path("results")
    out.mkdir(exist_ok=True)
    table.to_csv(out / "error_by_pattern.csv", index=False)
    md = ["## Detection by laundering pattern (test split, mean over 3 seeds)\n",
          table.to_markdown(index=False), "\n\n## Model agreement on test laundering transactions\n",
          overlap.to_markdown(index=False), "\n\n## False positives by payment format\n",
          fps.to_markdown()]
    (out / "error_analysis.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/aml.duckdb")
    p.add_argument("--patterns", default="data/HI-Small_Patterns.txt")
    a = p.parse_args()
    main(a.db, a.patterns)
