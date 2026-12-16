# Anti-Money-Laundering Detection: XGBoost vs Graph Neural Networks

[![CI](https://github.com/Amanicka2/aml-detector/actions/workflows/ci.yml/badge.svg)](https://github.com/Amanicka2/aml-detector/actions/workflows/ci.yml)

Detecting laundering transactions in IBM's synthetic AML benchmark (**HI-Small: 5,078,345 transactions, 515,088 accounts, 5,177 laundering, 0.10%**). I compare a gradient-boosted tree model with hand-built, leak-free graph features against a GNN that learns the transaction graph directly, check both against published results, break the errors down by laundering pattern, and serve the winning model through a tested FastAPI endpoint.

## Headline results

Minority-class (laundering) F1 and PR-AUC on the test split. Chronological 60/20/20 split, decision threshold tuned on validation only, mean ± std over 3 seeds.

| Model | Test F1 (%) | Test PR-AUC (%) | Test F1, no tail days (%) | Val F1 (%) |
|---|---|---|---|---|
| **XGBoost + rolling graph features (ours)** | **59.38 ± 1.50** | **58.10 ± 1.25** | **46.85 ± 1.67** | **57.28 ± 1.20** |
| GINE + edge updates + reverse message passing (ours) | 57.39 ± 2.99 | 56.55 ± 2.42 | 45.94 ± 2.79 | 46.85 ± 1.62 |
| XGBoost + graph features (paper) | 63.23 ± 0.17 | | | |
| GIN (paper) | 28.70 ± 1.13 | | | |
| GIN + edge updates (paper) | 47.73 ± 7.86 | | | |
| GIN + reverse MP (paper) | 46.79 ± 4.97 | | | |
| PNA (paper) | 56.77 ± 2.41 | | | |
| Multi-GIN + edge updates (paper) | 64.79 ± 1.22 | | | |
| Multi-PNA + edge updates (paper, best) | 68.16 ± 2.65 | | | |

Paper numbers: Egressy et al., *Provably Powerful Graph Neural Networks for Directed Multigraphs*, AAAI 2024, Table 2 (AML Small HI). Our preprocessing, split boundaries and tuning are not identical to theirs, so treat those rows as a reference point rather than an exact head-to-head.

**"No tail days"**: from Sep 11 onward the data has only a few hundred transactions per day and about 60% of them are laundering (the tail ends of schemes after normal activity stops). Those easy cases inflate the official test score, so I always report both.

## Key findings

1. **XGBoost wins narrowly but consistently**, with half the seed-to-seed variance. A single GNN run scored 60.6 F1; the other two seeds scored 56.9 and 54.7. One run would have told the wrong story.
2. **The GNN catches more schemes, XGBoost catches more transactions.** Counting a laundering scheme as detected when at least one of its transactions is flagged, the GNN wins on 7 of 8 pattern types, most of all on bipartite schemes (92.1% vs 55.6%).
3. **A quarter of test laundering (459 of 1,798 transactions) belongs to no listed pattern**, and both models almost never catch it (0.5% and 2.8% recall). These transactions look much closer to normal activity: smaller amounts, quiet senders (median 2 payments in the past week vs 10 for pattern laundering), and 31% are not ACH.
4. **Long-range patterns are hardest** (cycle, stack, bipartite): the hand-built features see 1 hop, the GNN 2 hops.
5. **The errors are complementary**: 699 laundering transactions caught by both, 206 only by XGBoost, 202 only by the GNN, 691 by neither. An ensemble is the obvious next step.

Per-pattern tables: [`results/error_analysis.md`](results/error_analysis.md). Full comparison: [`results/results_table.md`](results/results_table.md).

## Architecture

```mermaid
flowchart LR
    CSV["HI-Small_Trans.csv"] --> DB[("DuckDB<br/>chronological 60/20/20 split")]
    DB --> SPEC["Feature spec<br/>(one definition per feature)"]
    SPEC --> BATCH["Training features<br/>SQL window functions"]
    SPEC --> ONLINE["Serving features<br/>SQL join + group by"]
    BATCH --> XGB["XGBoost<br/>3 seeds"]
    DB --> GRAPH["Graph arrays<br/>515k accounts, 5.1M edges"]
    GRAPH --> GNN["GINE + edge updates<br/>custom neighbor sampler, 3 seeds"]
    XGB --> EVAL["Comparison + error analysis<br/>by laundering pattern"]
    GNN --> EVAL
    XGB --> API["FastAPI POST /score<br/>probability + SHAP reasons"]
    ONLINE --> API
    CI["GitHub Actions<br/>ruff + pytest on synthetic data"] -.-> API
```

## Approach

**Data and split.** Each node is a (bank, account) pair, so the same account string at two banks is never merged. Transactions are sorted by time and split 60/20/20, so models always train on the past and are scored on the future.

**XGBoost baseline (45 features).** Raw transaction fields plus rolling per-account features for the sender and the receiver over 24 hours, 7 days and all history: payment counts, distinct counterparties (fan-in / fan-out), average amount, account age. Every feature for a transaction at time T uses only transactions at or before T. Amounts are compared with the median amount in their own currency (computed on train only), since Bitcoin and Yen amounts are not comparable. Early stopping on validation PR-AUC.

**GNN.** Edge classification: score transaction u → v from [account u, account v, transaction] embeddings. 2 GINE layers (sum aggregation keeps the counts that fan-in / fan-out depend on), edge updates after each layer, and every transaction passes messages in both directions with a direction flag. The GNN only gets raw transaction fields (30 edge features), not the hand-built graph features, so the comparison tests whether it can learn the patterns itself. Training uses a hand-written 2-hop neighbor sampler (fanouts 15 and 10), all positives plus 30x fresh random negatives each epoch, and checkpoint/resume. Temporal protocol as in the IBM benchmark: message passing on train edges for training, train + val for validation, everything for test.

**Serving.** `POST /score` takes a batch of transactions, pulls each involved account's history from DuckDB, computes the same 45 features and returns a probability, a flag at the validation-tuned threshold, and the top 5 SHAP contributions. The served model is the XGBoost seed with the best **validation** F1. Training and serving SQL are both generated from one feature spec, and tests prove they agree (0 feature mismatches, identical probabilities on replayed real transactions). Computing aggregates only for the new rows instead of windowing each account's whole history cut a single-transaction request touching a hub account (about 170k historical transactions) from 5.78 s to 0.12 s.

**Tests and CI.** 23 pytest tests: hand-computed feature values, a leakage test (adding future transactions must not change any past feature), training/serving parity, API behavior and input validation, metric math, the GNN sampler, and real-data checks. The tests generate their own synthetic data, so they run in GitHub Actions where the real data is not available; real-data and GNN tests skip automatically when their inputs are missing. I also checked that the parity test fails when the serving window is deliberately broken (24h → 25h).

## Repository layout

```
src/
  data/load.py              CSV -> DuckDB, node ids, chronological split
  eda.py                    SQL exploratory analysis
  features/build_features.py  feature spec + training features (window functions)
  features/online.py        serving features for new transactions (same spec)
  models/train_xgb.py       XGBoost baseline, MLflow logging
  gnn/                      graph export, neighbor sampler, GINE model, resumable training
  compare.py                multi-seed results table vs paper
  analysis/error_analysis.py  detection by laundering pattern
  serving/model.py          model loading, scoring, SHAP explanations
  metrics.py                F1 / PR-AUC / threshold tuning shared by every model
api/main.py                 FastAPI app
tests/                      pytest suite (synthetic data fixtures)
results/                    result tables committed to the repo
.github/workflows/ci.yml    lint + tests on every push
```

## How to run

```bash
conda create -n aml python=3.11 -y && conda activate aml
pip install -r requirements.txt          # add -r requirements-gnn.txt for the GNN
# macOS only: XGBoost needs OpenMP
conda install -c conda-forge llvm-openmp -y
```

Download `HI-Small_Trans.csv` and `HI-Small_Patterns.txt` from [Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) into `data/`.

```bash
python -m src.data.load                       # CSV -> data/aml.duckdb with split
python -m src.eda                             # SQL EDA
python -m src.features.build_features         # 45 leak-free features
python -m src.models.train_xgb --seed 42 --out artifacts/xgb
python -m src.models.train_xgb --seed 1  --out artifacts/xgb_seed1

python -m src.gnn.prepare_graph               # graph arrays for the GNN
python -u -m src.gnn.train_gnn --seed 42 --out artifacts/gnn   # re-run to resume if it stops

python -m src.compare                         # results/results_table.md
python -m src.analysis.error_analysis         # results/error_analysis.md
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse every run

uvicorn api.main:app                          # then open http://127.0.0.1:8000/docs
pytest                                        # test suite
```

## Limitations

1. **Synthetic data.** Labels are complete here; in real banking most laundering is never labeled, so real-world precision and recall would look different.
2. **Below the paper's best models.** Their tree baseline uses richer graph features (cycle and scatter-gather detectors) and their Multi-GNN adds port numbering and ego IDs. Both are natural next steps, as is an XGBoost + GNN ensemble.
3. **One dataset, 3 seeds, limited tuning.** Only HI-Small was used; the GNN was trained on a 4-core CPU sandbox with little hyperparameter search; the best seed used the full 25-epoch budget, so longer training may help.
4. **Slightly different information sets.** XGBoost features use strictly past (and same-minute) transactions; the GNN follows the benchmark protocol, where message passing within a split can see that split's later edges.
5. **Local serving only.** The API reads history from a local DuckDB file and does not add scored transactions back into that history; there is no streaming ingestion, authentication or load testing.
6. **Pattern-free laundering is nearly invisible** to both models (see Key findings).

## References

1. Altman et al., *Realistic Synthetic Financial Transactions for Anti-Money Laundering Models*, NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.16424](https://arxiv.org/abs/2306.16424)
2. Egressy et al., *Provably Powerful Graph Neural Networks for Directed Multigraphs*, AAAI 2024. [arXiv:2306.11586](https://arxiv.org/abs/2306.11586)
3. Dataset: [IBM Transactions for Anti Money Laundering (Kaggle)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
