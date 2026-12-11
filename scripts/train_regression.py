"""Delivery duration regression with a shared holdout and fold-local preprocessing."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUM = ["distance_km", "Delivery_person_Age", "Delivery_person_Ratings", "Vehicle_condition"]
CAT = ["Road_traffic_density", "Weatherconditions"]
COORDS = ["Restaurant_latitude", "Restaurant_longitude",
          "Delivery_location_latitude", "Delivery_location_longitude"]
TARGET = "Time_taken(min)"


def load_data(path):
    df = pd.read_csv(path)
    required = COORDS + NUM[1:] + CAT + [TARGET]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[required].copy()
    for col in COORDS + NUM[1:]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    df[TARGET] = pd.to_numeric(
        df[TARGET].astype(str).str.replace("(min)", "", regex=False).str.strip(),
        errors="coerce")
    for col in CAT:
        values = df[col].astype("string").str.strip().str.replace("conditions ", "", regex=False)
        df[col] = values.replace({"": pd.NA, "NaN": pd.NA, "nan": pd.NA}).fillna("Unknown").astype(str)
    a, b, c, d = (df[col] for col in COORDS)
    valid = (a.between(-90, 90) & c.between(-90, 90)
             & b.between(-180, 180) & d.between(-180, 180)
             & ~((a == 0) & (b == 0)) & ~((c == 0) & (d == 0))
             & np.isfinite(df[TARGET]) & (df[TARGET] > 0))
    df = df.loc[valid].copy()
    lat1, lon1, lat2, lon2 = np.radians(df[COORDS].to_numpy()).T
    h = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    df["distance_km"] = 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    print(f"Valid records: {len(df)}")
    return df


def forest(**kwargs):
    prep = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), NUM),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CAT),
    ])
    return Pipeline([("preprocess", prep),
                     ("model", RandomForestRegressor(n_estimators=100, random_state=42,
                                                     n_jobs=-1, **kwargs))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/regression"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    if len(df) < 30:
        raise ValueError("At least 30 valid records required for holdout and 5-fold CV.")
    X_train, X_test, y_train, y_test = train_test_split(
        df[NUM + CAT], df[TARGET], test_size=0.2, random_state=42)
    models = {
        "linear_distance": (LinearRegression(), ["distance_km"]),
        "random_forest": (forest(), NUM + CAT),
        "random_forest_limited": (forest(max_depth=10, min_samples_split=5,
                                         min_samples_leaf=3), NUM + CAT),
    }
    results = []
    predictions = pd.DataFrame({"actual_min": y_test})
    for name, (model, cols) in models.items():
        cv = -cross_val_score(model, X_train[cols], y_train, cv=5,
                              scoring="neg_mean_absolute_error").mean()
        model.fit(X_train[cols], y_train)
        pred = model.predict(X_test[cols])
        predictions[name] = pred
        results.append({
            "model": name, "train_mae_min": mean_absolute_error(y_train, model.predict(X_train[cols])),
            "test_mae_min": mean_absolute_error(y_test, pred),
            "test_rmse_min": np.sqrt(mean_squared_error(y_test, pred)),
            "test_r2": r2_score(y_test, pred), "cv_mae_min": cv,
        })
    metrics = pd.DataFrame(results)
    print(metrics.to_string(index=False))
    metrics.to_csv(args.output / "metrics.csv", index=False)
    best = min(results, key=lambda r: r["cv_mae_min"])["model"]
    pred = predictions[best]
    predictions["residual_min"] = predictions["actual_min"] - pred
    predictions.to_csv(args.output / "predictions.csv", index=False)
    fig, ax = plt.subplots()
    ax.scatter(y_test, pred, alpha=.25, s=8)
    lo, hi = min(y_test.min(), pred.min()), max(y_test.max(), pred.max())
    ax.plot([lo, hi], [lo, hi], "--", color="gray")
    ax.set(xlabel="Actual (min)", ylabel="Predicted (min)", title=best)
    fig.tight_layout()
    fig.savefig(args.output / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.hist(predictions["residual_min"], bins=40)
    ax.set(xlabel="Actual - predicted (min)", ylabel="Count", title="Residuals")
    fig.tight_layout()
    fig.savefig(args.output / "residuals.png", dpi=150)
    plt.close(fig)
    rf = models["random_forest_limited"][0]
    names = rf.named_steps["preprocess"].get_feature_names_out()
    importance = pd.Series(rf.named_steps["model"].feature_importances_, index=names).sort_values()
    importance.to_csv(args.output / "feature_importance.csv", header=["importance"])
    fig, ax = plt.subplots(figsize=(9, 6))
    importance.tail(15).plot.barh(ax=ax)
    ax.set(xlabel="Impurity-based importance", title="Limited random forest")
    fig.tight_layout()
    fig.savefig(args.output / "feature_importance.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
