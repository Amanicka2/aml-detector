"""Build leak-free transaction features for the tabular baseline.

Every feature for a transaction at time T only uses transactions at or before T.
That is exactly what a live scoring service would know, so there is no peeking
into the future.

Usage:
    python -m src.features.build_features --db data/aml.duckdb
"""
import argparse
import time

import duckdb

# Rolling windows (in hours) for the per-account graph features.
WINDOWS = {"24h": 24, "7d": 24 * 7}

# Typical (median) log amount per currency, from TRAIN only. Shared with the API.
CURRENCY_STATS_SQL = """
    SELECT payment_currency AS currency, median(ln(1 + amount_paid)) AS med_log_amt
    FROM transactions WHERE split = 'train' GROUP BY ALL
"""


# Single source of truth for the per-account features: (name, kind, direction, window hours).
# Both the training SQL (window functions) and the API SQL (join + group by) are generated
# from this list, so the two can never drift apart.
def account_feature_spec():
    spec = []
    for name, hours in WINDOWS.items():
        spec += [(f"out_cnt_{name}", "count", "out", hours), (f"in_cnt_{name}", "count", "in", hours),
                 (f"out_uniq_{name}", "uniq", "out", hours), (f"in_uniq_{name}", "uniq", "in", hours),
                 (f"out_amt_mean_{name}", "amt", "out", hours), (f"in_amt_mean_{name}", "amt", "in", hours)]
    spec += [("out_cnt_all", "count", "out", None), ("in_cnt_all", "count", "in", None),
             ("acct_age_min", "age", None, None)]
    return spec


def window_parts():
    """Training version: window functions over every account event."""
    win_defs = [f"w_{n} AS (PARTITION BY account ORDER BY ts "
                f"RANGE BETWEEN INTERVAL {h} HOURS PRECEDING AND CURRENT ROW)" for n, h in WINDOWS.items()]
    win_defs.append("w_all AS (PARTITION BY account ORDER BY ts "
                    "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)")
    wname = {h: f"w_{n}" for n, h in WINDOWS.items()} | {None: "w_all"}
    agg = {"count": "count(*)", "uniq": "count(DISTINCT counterparty)", "amt": "avg(amt_rel)"}
    win_cols = []
    for name, kind, d, h in account_feature_spec():
        if kind == "age":
            win_cols.append(f"date_diff('minute', min(ts) OVER w_all, ts) AS {name}")
        else:
            win_cols.append(f"{agg[kind]} FILTER (WHERE dir = '{d}') OVER {wname[h]} AS {name}")
    return win_cols, win_defs


def online_agg_exprs():
    """API version: aggregates over e = past events of the same account, r = the row being scored.
    Same semantics as the windows above (window includes every event with e.ts <= r.ts)."""
    agg = {"count": "count(*)", "uniq": "count(DISTINCT e.counterparty)", "amt": "avg(e.amt_rel)"}
    cols = []
    for name, kind, d, h in account_feature_spec():
        if kind == "age":
            cols.append(f"date_diff('minute', min(e.ts), r.ts) AS {name}")
        else:
            cond = f"e.dir = '{d}'" + (f" AND e.ts >= r.ts - INTERVAL {h} HOURS" if h else "")
            cols.append(f"{agg[kind]} FILTER (WHERE {cond}) AS {name}")
    return cols


def account_feature_names():
    return [c.split(" AS ")[-1] for c in window_parts()[0]]


def tx_feature_exprs():
    """Final per-transaction feature columns. Expects aliases: t = transaction row,
    x = row with amt_rel, s / d = sender ('out') / receiver ('in') account features."""
    names = account_feature_names()
    return [
        "ln(1 + t.amount_paid) AS log_amt_paid",
        "x.amt_rel",
        "ln(1 + t.amount_received) - ln(1 + t.amount_paid) AS log_recv_minus_paid",
        "t.payment_format", "t.payment_currency", "t.receiving_currency",
        "CAST(t.from_bank <> t.to_bank AS INTEGER) AS cross_bank",
        "CAST(t.payment_currency <> t.receiving_currency AS INTEGER) AS cross_currency",
        "CAST(t.src_id = t.dst_id AS INTEGER) AS self_transfer",
        "hour(t.ts) AS hour", "dayofweek(t.ts) AS dow",
    ] + [f"s.{c} AS src_{c}" for c in names] + [f"d.{c} AS dst_{c}" for c in names]



def build(db_path: str, memory_limit: str = "2GB") -> None:
    con = duckdb.connect(db_path)
    con.execute(f"SET memory_limit = '{memory_limit}'")
    con.execute("SET temp_directory = 'data/duckdb_tmp'")
    con.execute("SET preserve_insertion_order = false")
    t0 = time.time()

    # 1) Currency-aware amount. Amounts come in different currencies (Bitcoin is
    #    tiny, Yen is huge), so we compare each amount with the typical amount in
    #    its own currency. The "typical" value is the median log amount on the
    #    TRAIN split only, so val/test never influence it.
    con.execute(f"CREATE OR REPLACE TEMP TABLE cur_stats AS {CURRENCY_STATS_SQL}")
    con.execute("""
        CREATE OR REPLACE TEMP TABLE tx AS
        SELECT t.tx_id, t.ts, t.src_id, t.dst_id, t.split, t.is_laundering,
               ln(1 + t.amount_paid) - coalesce(c.med_log_amt, 0) AS amt_rel
        FROM transactions t LEFT JOIN cur_stats c ON t.payment_currency = c.currency
    """)
    print(f"[{time.time() - t0:5.1f}s] relative amounts done")

    # 2) Turn every transaction into two "account events": the sender sees an
    #    outgoing payment, the receiver sees an incoming one. Then a window over
    #    each account's own events gives its recent behaviour.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE events AS
        SELECT tx_id, ts, src_id AS account, dst_id AS counterparty, 'out' AS dir, amt_rel FROM tx
        UNION ALL
        SELECT tx_id, ts, dst_id, src_id, 'in', amt_rel FROM tx
    """)

    win_cols, win_defs = window_parts()

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE acct_feats AS
        SELECT tx_id, dir, {', '.join(win_cols)}
        FROM events
        WINDOW {', '.join(win_defs)}
    """)
    print(f"[{time.time() - t0:5.1f}s] rolling account features done")

    # 3) Join the sender's view (dir = 'out') and the receiver's view (dir = 'in')
    #    back onto each transaction, next to the plain transaction columns.
    con.execute(f"""
        CREATE OR REPLACE TABLE features AS
        SELECT t.tx_id, t.split, t.is_laundering, t.ts,
               {', '.join(tx_feature_exprs())}
        FROM transactions t
        JOIN tx x USING (tx_id)
        JOIN acct_feats s ON s.tx_id = t.tx_id AND s.dir = 'out'
        JOIN acct_feats d ON d.tx_id = t.tx_id AND d.dir = 'in'
        ORDER BY t.tx_id
    """)
    n, ncol = con.execute(
        "SELECT count(*), (SELECT count(*) FROM information_schema.columns WHERE table_name='features') FROM features"
    ).fetchall()[0]
    print(f"[{time.time() - t0:5.1f}s] features table: {n:,} rows x {ncol} columns")
    con.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", default="data/aml.duckdb")
    p.add_argument("--memory-limit", default="2GB")
    a = p.parse_args()
    build(a.db, a.memory_limit)
