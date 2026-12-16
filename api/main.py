"""Local scoring API.

Run:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.
"""
import os
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List

import duckdb
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features.online import OnlineFeatureBuilder
from src.models.train_xgb import CATEGORICAL
from src.serving.model import XGBScorer, pick_best_xgb

MAX_BATCH = 10_000


class Transaction(BaseModel):
    timestamp: datetime = Field(examples=["2022-09-08 17:30:00"])
    from_bank: int = Field(examples=[70])
    from_account: str = Field(examples=["100428660"])
    to_bank: int = Field(examples=[1124])
    to_account: str = Field(examples=["800825340"])
    amount_received: float = Field(gt=0, examples=[12000.0])
    receiving_currency: str = Field(examples=["US Dollar"])
    amount_paid: float = Field(gt=0, examples=[12000.0])
    payment_currency: str = Field(examples=["US Dollar"])
    payment_format: str = Field(examples=["ACH"])


class ScoreRequest(BaseModel):
    transactions: List[Transaction] = Field(min_length=1, max_length=MAX_BATCH)


class FeatureContribution(BaseModel):
    feature: str
    value: float | int | str | None
    contribution: float


class ScoredTransaction(BaseModel):
    index: int
    probability: float
    flagged: bool
    top_features: List[FeatureContribution]


class ScoreResponse(BaseModel):
    model: str
    threshold: float
    results: List[ScoredTransaction]


def _category_lists(db_path):
    con = duckdb.connect(db_path, read_only=True)
    lists = {c: [r[0] for r in con.execute(
        f"SELECT DISTINCT {c} FROM features WHERE split = 'train' ORDER BY 1").fetchall()]
        for c in CATEGORICAL}
    con.close()
    return lists


state = {}


@asynccontextmanager
async def lifespan(app):
    # Load the model and open the history database once, when the server starts.
    # Both can be overridden with environment variables (the tests use this).
    db_path = os.environ.get("AML_DB", "data/aml.duckdb")
    model_dir = os.environ.get("AML_MODEL_DIR") or pick_best_xgb()
    state["features"] = OnlineFeatureBuilder(db_path)
    state["scorer"] = XGBScorer(model_dir, _category_lists(db_path))
    yield
    state.clear()


app = FastAPI(title="AML transaction scoring", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    s = state.get("scorer")
    return {"status": "ok" if s else "loading", "model": s.model_dir if s else None}


@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    df = pd.DataFrame([t.model_dump() for t in req.transactions]).rename(columns={"timestamp": "ts"})
    try:
        feats = state["features"].build(df)
    except Exception as e:  # bad input that slipped past validation, DB issues, ...
        raise HTTPException(status_code=422, detail=f"could not build features: {e}") from e
    scorer = state["scorer"]
    _, scored = scorer.score(feats)
    return {
        "model": scorer.model_dir,
        "threshold": scorer.threshold,
        "results": [{"index": i, **r} for i, r in enumerate(scored)],
    }
