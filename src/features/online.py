"""Compute features for NEW transactions at scoring time.

Uses the exact same SQL definitions as training (src/features/build_features.py),
so the model sees identical features in training and in production. This avoids
"training/serving skew", where features are computed slightly differently in
the two places and the model quietly gets worse.

How it works for a batch of incoming transactions:
  1. find every account involved in the batch
  2. pull those accounts' past transactions from the history table
  3. stack history + the new batch, aggregate each account's events up to each new row
  4. keep only the rows of the new batch
"""
import duckdb
import pandas as pd

from src.features.build_features import CURRENCY_STATS_SQL, online_agg_exprs, tx_feature_exprs

REQUEST_COLUMNS = [
    "ts", "from_bank", "from_account", "to_bank", "to_account",
    "amount_received", "receiving_currency", "amount_paid", "payment_currency", "payment_format",
]


class OnlineFeatureBuilder:
    def __init__(self, db_path: str):
        self.con = duckdb.connect(db_path, read_only=True)
        self.con.execute("SET memory_limit = '1GB'")
        self.cur_stats = self.con.execute(CURRENCY_STATS_SQL).df()

    def build(self, req: pd.DataFrame, exclude_tx_ids=None) -> pd.DataFrame:
        """req: one row per new transaction with REQUEST_COLUMNS.
        exclude_tx_ids: history transactions to ignore (only used by tests that
        replay existing transactions as if they were new)."""
        con = self.con.cursor()  # separate cursor so concurrent requests don't collide
        req = req[REQUEST_COLUMNS].copy()
        req["ts"] = pd.to_datetime(req["ts"])
        req["req_idx"] = range(len(req))
        con.register("req_raw", req)
        con.register("cur_stats", self.cur_stats)
        con.register("excl", pd.DataFrame({"tx_id": list(exclude_tx_ids or [])}, dtype="int64"))

        con.execute("""
            CREATE TEMP TABLE req AS
            SELECT *, -1 - req_idx AS tx_id,
                   CAST(from_bank AS VARCHAR) || '_' || from_account AS src_id,
                   CAST(to_bank AS VARCHAR)   || '_' || to_account   AS dst_id
            FROM req_raw
        """)
        con.execute("""
            CREATE TEMP TABLE accts AS
            SELECT src_id AS id FROM req UNION SELECT dst_id FROM req
        """)
        # History for the involved accounts only, up to the latest new transaction.
        con.execute("""
            CREATE TEMP TABLE all_tx AS
            SELECT tx_id, ts, src_id, dst_id, amount_paid, payment_currency
            FROM transactions
            WHERE (src_id IN (SELECT id FROM accts) OR dst_id IN (SELECT id FROM accts))
              AND ts <= (SELECT max(ts) FROM req)
              AND tx_id NOT IN (SELECT tx_id FROM excl)
            UNION ALL
            SELECT tx_id, ts, src_id, dst_id, amount_paid, payment_currency FROM req
        """)
        con.execute("""
            CREATE TEMP TABLE tx AS
            SELECT a.tx_id, a.ts, a.src_id, a.dst_id,
                   ln(1 + a.amount_paid) - coalesce(c.med_log_amt, 0) AS amt_rel
            FROM all_tx a LEFT JOIN cur_stats c ON a.payment_currency = c.currency
        """)
        con.execute("""
            CREATE TEMP TABLE events AS
            SELECT tx_id, ts, src_id AS account, dst_id AS counterparty, 'out' AS dir, amt_rel FROM tx
            UNION ALL
            SELECT tx_id, ts, dst_id, src_id, 'in', amt_rel FROM tx
        """)
        # Aggregate only for the NEW rows (r), over each account's events up to that moment (e).
        # Much faster than windowing every history row of busy "hub" accounts.
        con.execute(f"""
            CREATE TEMP TABLE acct_feats AS
            SELECT r.tx_id, r.dir, {', '.join(online_agg_exprs())}
            FROM events r
            JOIN events e ON e.account = r.account AND e.ts <= r.ts
            WHERE r.tx_id < 0
            GROUP BY r.tx_id, r.dir, r.ts
        """)
        out = con.execute(f"""
            SELECT t.req_idx, {', '.join(tx_feature_exprs())}
            FROM req t
            JOIN tx x USING (tx_id)
            JOIN acct_feats s ON s.tx_id = t.tx_id AND s.dir = 'out'
            JOIN acct_feats d ON d.tx_id = t.tx_id AND d.dir = 'in'
            ORDER BY t.req_idx
        """).df()
        con.close()
        return out
