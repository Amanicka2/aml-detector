"""Load the served XGBoost model and score feature rows (with explanations)."""
import json
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.models.train_xgb import CATEGORICAL


def pick_best_xgb(pattern="artifacts/xgb*"):
    """Serve the seed with the best VALIDATION F1 (never pick on test)."""
    dirs = [d for d in sorted(glob(pattern)) if Path(d, "results.json").exists()]
    if not dirs:
        raise FileNotFoundError("no trained XGBoost model found under artifacts/")
    return max(dirs, key=lambda d: json.loads(Path(d, "results.json").read_text())["val"]["f1"])


class XGBScorer:
    def __init__(self, model_dir: str, category_lists: dict):
        self.model_dir = model_dir
        res = json.loads(Path(model_dir, "results.json").read_text())
        self.threshold = float(res["threshold"])
        self.iters = (0, int(res["best_iteration"]) + 1)
        self.booster = xgb.Booster()
        self.booster.load_model(str(Path(model_dir, "model.json")))
        self.feature_names = list(self.booster.feature_names)
        self.feature_types = ["c" if c in CATEGORICAL else "q" for c in self.feature_names]
        self.category_lists = category_lists

    def _matrix(self, feats: pd.DataFrame):
        X = np.empty((len(feats), len(self.feature_names)), dtype=np.float32)
        for j, c in enumerate(self.feature_names):
            if c in CATEGORICAL:
                codes = pd.Categorical(feats[c], categories=self.category_lists[c]).codes
                X[:, j] = np.where(codes < 0, np.nan, codes)  # unseen category -> missing
            else:
                X[:, j] = pd.to_numeric(feats[c], errors="coerce").astype("float32")
        return xgb.DMatrix(X, feature_names=self.feature_names,
                           feature_types=self.feature_types, enable_categorical=True)

    def score(self, feats: pd.DataFrame, top_k: int = 5):
        dm = self._matrix(feats)
        probs = self.booster.predict(dm, iteration_range=self.iters)
        # SHAP values: how much each feature pushed this prediction up or down (log-odds).
        contribs = self.booster.predict(dm, iteration_range=self.iters, pred_contribs=True)[:, :-1]
        out = []
        for i, p in enumerate(probs):
            top = np.argsort(-np.abs(contribs[i]))[:top_k]
            out.append({
                "probability": float(p),
                "flagged": bool(p >= self.threshold),
                "top_features": [
                    {"feature": self.feature_names[j],
                     "value": _clean(feats.iloc[i][self.feature_names[j]]),
                     "contribution": round(float(contribs[i, j]), 4)}
                    for j in top
                ],
            })
        return probs, out


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v
