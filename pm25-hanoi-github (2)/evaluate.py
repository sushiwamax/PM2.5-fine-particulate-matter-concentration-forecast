"""Train on the first 70% of the data, report validation (70-85%) and test (last 15%) errors over 3 seeds."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from features import features

SEEDS = (42, 123, 2026)
TREES = {1: 137, 6: 90, 24: 69}  # same values as app.py


def build(name, H, seed):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 2, 11), cv=TimeSeriesSplit(4)))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    return XGBRegressor(n_estimators=TREES[H], max_depth=6, learning_rate=0.05, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=5, tree_method="hist",
                        random_state=seed, n_jobs=-1)


d = pd.read_csv("hanoi_air_quality_weather_hourly.csv", index_col=0)
d["time"] = pd.to_datetime(d["timestamp_utc"], utc=True).dt.tz_convert("Asia/Ho_Chi_Minh")
d = d.set_index("time").drop(columns="timestamp_utc").sort_index()
F = features(d)
t70, t85 = d.index[int(len(d) * 0.70)], d.index[int(len(d) * 0.85)]
Path("models").mkdir(exist_ok=True)
rows = []

for H in (1, 6, 24):
    y = d["pm25"].shift(-H)
    has = y.notna() & F["pm25_lag0"].notna()
    gap = pd.Timedelta(hours=H)  # keeps each target inside its own split
    masks = {"train": has & (F.index < t70 - gap),
             "val": has & (F.index >= t70) & (F.index < t85 - gap),
             "test": has & (F.index >= t85)}
    med = F[masks["train"]].median().fillna(0)
    X = {k: F[m].fillna(med) for k, m in masks.items()}

    def score(split, pred):
        err = pred - y[masks[split]].values
        return np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err))

    for split in ("val", "test"):
        rmse, mae = score(split, X[split]["pm25_lag0"].values)
        rows.append((H, "Persistence", False, split, 0, rmse, mae))
    for delta in (False, True):
        target = y[masks["train"]] - (X["train"]["pm25_lag0"] if delta else 0)
        for name in ("Ridge", "Random Forest", "XGBoost"):
            for seed in SEEDS:
                model = build(name, H, seed).fit(X["train"], target)
                for split in ("val", "test"):
                    pred = model.predict(X[split]) + (X[split]["pm25_lag0"].values if delta else 0)
                    rows.append((H, name, delta, split, seed, *score(split, pred)))
                joblib.dump((model, med), f"models/{name.replace(' ', '_')}_h{H}_delta{int(delta)}_s{seed}.joblib", compress=3)

res = pd.DataFrame(rows, columns=["horizon", "model", "delta", "split", "seed", "rmse", "mae"])
summary = res.groupby(["horizon", "split", "model", "delta"])[["rmse", "mae"]].agg(["mean", "std"]).round(2)
summary.columns = ["_".join(c) for c in summary.columns]
summary.to_csv("results.csv")
print(summary.to_string())
