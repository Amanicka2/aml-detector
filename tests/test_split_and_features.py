"""Data split and feature correctness, including the most important property:
features never use information from the future."""
import duckdb
import pandas as pd
import pytest

from tests.conftest import make_db, synthetic_rows


def q(db, sql):
    con = duckdb.connect(db, read_only=True)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def test_split_is_chronological_60_20_20(synth_db):
    s = q(synth_db, """SELECT split, count(*) n, min(ts) lo, max(ts) hi
                       FROM transactions GROUP BY split""").set_index("split")
    n = s.n.sum()
    assert abs(s.n["train"] - 0.6 * n) <= 1 and abs(s.n["val"] - 0.2 * n) <= 1
    assert s.hi["train"] <= s.lo["val"] and s.hi["val"] <= s.lo["test"]


def test_features_table_has_one_row_per_transaction(synth_db):
    counts = q(synth_db, "SELECT (SELECT count(*) FROM transactions) a, (SELECT count(*) FROM features) b")
    assert counts.a[0] == counts.b[0]


def test_hand_computed_account_features(tmp_path):
    # Account 001_A pays three different accounts within 2 hours, then B once more 2 days later.
    rows = [
        ("2022/09/01 10:00", 1, "A", 2, "B", 100, "US Dollar", "ACH", 0),
        ("2022/09/01 11:00", 1, "A", 3, "C", 100, "US Dollar", "ACH", 0),
        ("2022/09/01 12:00", 1, "A", 4, "D", 100, "US Dollar", "ACH", 0),
        ("2022/09/01 13:00", 2, "B", 1, "A", 100, "US Dollar", "ACH", 0),
        ("2022/09/03 12:00", 1, "A", 2, "B", 100, "US Dollar", "ACH", 0),
    ]
    db = make_db(rows, tmp_path)
    f = q(db, "SELECT * FROM features ORDER BY ts")

    third = f.iloc[2]  # A -> D at 12:00 on day 1
    assert third.src_out_cnt_24h == 3 and third.src_out_uniq_24h == 3
    assert third.dst_in_cnt_24h == 1
    assert third.src_acct_age_min == 120  # A was first seen at 10:00

    last = f.iloc[4]  # A -> B on day 3: the day 1 payments are outside the 24h window
    assert last.src_out_cnt_24h == 1
    assert last.src_out_cnt_7d == 4 and last.src_out_uniq_7d == 3
    assert last.src_in_cnt_7d == 1  # B -> A
    assert last.src_out_cnt_all == 4
    assert last.src_acct_age_min == 2 * 1440 + 120
    assert last.dst_in_cnt_7d == 2 and last.dst_out_cnt_7d == 1  # B received twice, sent once


def test_future_transactions_do_not_change_past_features(tmp_path):
    """Leakage check: append transactions AFTER the last timestamp, rebuild,
    and every earlier transaction must keep exactly the same graph features."""
    rows = synthetic_rows(n=1500, seed=1)
    base = make_db(rows, tmp_path / "base")
    accounts = [(r[1], r[2]) for r in rows[:50]]
    future = [("2022/09/15 12:00", b, a, 1, "FFFFFFFF", 5000, "US Dollar", "ACH", 1) for b, a in accounts]
    more = make_db(rows + future, tmp_path / "more")

    # Only count / distinct / age features: amount features also depend on the train-split
    # currency medians, and adding rows shifts the 60/20/20 boundary slightly.
    cols = [c for c in q(base, "SELECT * FROM features LIMIT 1").columns
            if any(k in c for k in ("_cnt_", "_uniq_", "acct_age"))]
    sel = f"SELECT tx_id, {', '.join(cols)} FROM features ORDER BY tx_id"
    a = q(base, sel)
    b = q(more, sel + f" LIMIT {len(a)}")
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True), check_dtype=False)


@pytest.mark.parametrize("n_replay", [1, 40])
def test_online_features_match_training_features(synth_db, n_replay):
    """Training/serving skew check: replay existing test transactions through the
    API's feature code and compare with the training features table."""
    from src.features.online import OnlineFeatureBuilder

    sample = q(synth_db, f"SELECT * FROM transactions WHERE split = 'test' ORDER BY hash(tx_id) LIMIT {n_replay}")
    sample = sample.sort_values("tx_id").reset_index(drop=True)
    expected = q(synth_db, "SELECT * FROM features WHERE tx_id IN (" +
                 ",".join(map(str, sample.tx_id)) + ") ORDER BY tx_id").reset_index(drop=True)
    got = OnlineFeatureBuilder(synth_db).build(sample, exclude_tx_ids=sample.tx_id.tolist())
    cols = [c for c in got.columns if c != "req_idx"]
    pd.testing.assert_frame_equal(got[cols], expected[cols], check_dtype=False, rtol=1e-9)
