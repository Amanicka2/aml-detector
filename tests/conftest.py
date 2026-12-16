"""Shared test fixtures.

The real IBM data is not in the repo (it's large and licensed by Kaggle), so most
tests run the whole pipeline on a small synthetic dataset generated here. That
way the tests also run on GitHub Actions, where the real data doesn't exist.
"""
import os
import random
from pathlib import Path

import pytest

from src.data.load import load
from src.features.build_features import build

HEADER = ("Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,"
          "Amount Paid,Payment Currency,Payment Format,Is Laundering")


def write_csv(rows, path):
    """rows: tuples (ts 'YYYY/MM/DD HH:MM', from_bank, from_acct, to_bank, to_acct,
    amount, currency, payment_format, is_laundering)."""
    lines = [HEADER]
    for ts, fb, fa, tb, ta, amt, cur, fmt, lab in rows:
        lines.append(f"{ts},{fb:03d},{fa},{tb:03d},{ta},{amt:.2f},{cur},{amt:.2f},{cur},{fmt},{lab}")
    Path(path).write_text("\n".join(lines) + "\n")


def synthetic_rows(n=4000, seed=0):
    """Fake transactions over 10 days. Laundering is mostly large ACH payments,
    loosely like the real data, so a model can learn something."""
    rng = random.Random(seed)
    fmts = ["ACH", "Cheque", "Credit Card", "Wire", "Cash"]
    curs = ["US Dollar", "Euro", "Yuan"]
    rows = []
    for i in range(n):
        minute = int(i * (10 * 24 * 60) / n)
        d, h, m = 1 + minute // 1440, (minute // 60) % 24, minute % 60
        lab = int(rng.random() < 0.03)
        fmt = "ACH" if lab and rng.random() < 0.9 else rng.choice(fmts)
        amt = rng.uniform(100, 2000) * (6 if lab else 1)
        rows.append((f"2022/09/{d:02d} {h:02d}:{m:02d}", rng.randint(1, 6), f"{rng.randint(0, 150):08X}",
                     rng.randint(1, 6), f"{rng.randint(0, 150):08X}", amt, rng.choice(curs), fmt, lab))
    return rows


def make_db(rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    csv, db = folder / "tx.csv", folder / "aml.duckdb"
    write_csv(rows, csv)
    cwd = os.getcwd()
    os.chdir(folder)  # feature builder writes its temp files relative to the working dir
    try:
        Path("data").mkdir(exist_ok=True)
        load(str(csv), str(db))
        build(str(db))
    finally:
        os.chdir(cwd)
    return str(db)


@pytest.fixture(scope="session")
def synth_db(tmp_path_factory):
    return make_db(synthetic_rows(), tmp_path_factory.mktemp("synth"))


@pytest.fixture(scope="session")
def trained_model(synth_db, tmp_path_factory):
    """A tiny XGBoost model trained on the synthetic data (MLflow logs go to a temp folder)."""
    from src.models.train_xgb import main as train

    work = tmp_path_factory.mktemp("train")
    cwd = os.getcwd()
    os.chdir(work)
    try:
        train(synth_db, max_rounds=30, scale_pos_weight=1.0, seed=0, out_dir=str(work / "xgb"))
    finally:
        os.chdir(cwd)
    return str(work / "xgb")
