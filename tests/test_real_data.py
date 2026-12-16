"""Checks on the REAL dataset. They run on your laptop, and skip automatically
wherever the data isn't available (e.g. GitHub Actions)."""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

DB = "data/aml.duckdb"
pytestmark = pytest.mark.skipif(not Path(DB).exists() or not list(Path("artifacts").glob("xgb*/model.json")),
                                reason="real data / trained models not available")


def test_real_data_sanity():
    con = duckdb.connect(DB, read_only=True)
    n, pos = con.execute("SELECT count(*), sum(is_laundering) FROM transactions").fetchall()[0]
    con.close()
    assert n == 5_078_345 and pos == 5_177


def test_served_model_reproduces_training_predictions():
    """Replay real test transactions through the API code path: features AND
    probabilities must equal what training produced."""
    from api.main import _category_lists
    from src.features.online import OnlineFeatureBuilder
    from src.serving.model import XGBScorer, pick_best_xgb

    con = duckdb.connect(DB, read_only=True)
    sample = con.execute("""
        (SELECT * FROM transactions WHERE split='test' AND is_laundering=1 ORDER BY hash(tx_id) LIMIT 50)
        UNION ALL
        (SELECT * FROM transactions WHERE split='test' AND is_laundering=0 ORDER BY hash(tx_id) LIMIT 150)
    """).df().sort_values("tx_id").reset_index(drop=True)
    expected = con.execute("SELECT f.* FROM features f JOIN sample USING (tx_id) ORDER BY tx_id").df()
    test_ids = con.execute("SELECT tx_id FROM transactions WHERE split='test' ORDER BY tx_id").df().tx_id.to_numpy()
    con.close()

    got = OnlineFeatureBuilder(DB).build(sample, exclude_tx_ids=sample.tx_id.tolist())
    cols = [c for c in got.columns if c != "req_idx"]
    pd.testing.assert_frame_equal(got[cols], expected[cols], check_dtype=False, rtol=1e-9)

    model_dir = pick_best_xgb()
    probs, _ = XGBScorer(model_dir, _category_lists(DB)).score(got)
    ref = np.load(f"{model_dir}/test_probs.npy")[np.searchsorted(test_ids, sample.tx_id.to_numpy())]
    np.testing.assert_allclose(probs, ref, atol=1e-6)
