"""Cluster delivery-person characteristics; profile weather and traffic afterwards."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler

FEATURES = ["Delivery_person_Age", "Delivery_person_Ratings", "Vehicle_condition"]
PROFILE = ["Weatherconditions", "Road_traffic_density"]
TARGET = "Time_taken(min)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/train.csv"))
    parser.add_argument("--output", type=Path, default=Path("outputs/clustering"))
    parser.add_argument("--clusters", type=int, default=7)
    parser.add_argument("--silhouette-sample", type=int, default=5000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data)
    missing = sorted(set(FEATURES + PROFILE + [TARGET]) - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    df = df[FEATURES + PROFILE + [TARGET]].copy()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if df[col].isna().all():
            raise ValueError(f"No numeric values in {col}")
    df[TARGET] = pd.to_numeric(df[TARGET].astype(str).str.replace("(min)", "", regex=False).str.strip(),
                               errors="coerce")
    for col in PROFILE:
        df[col] = (df[col].astype("string").str.strip().str.replace("conditions ", "", regex=False)
                   .replace({"": pd.NA, "NaN": pd.NA, "nan": pd.NA}).fillna("Unknown"))
    if not 2 <= args.clusters < len(df) or args.silhouette_sample < 2:
        raise ValueError("Need 2 <= clusters < row count and a silhouette sample >= 2.")
    imputed = SimpleImputer(strategy="median").fit_transform(df[FEATURES])
    df[FEATURES] = imputed
    X = MinMaxScaler().fit_transform(imputed)
    distinct = len(np.unique(X, axis=0))
    if distinct < args.clusters:
        raise ValueError("Too few distinct observations for requested clusters.")
    ks = range(1, min(10, distinct) + 1)
    inertia = [KMeans(n_clusters=k, n_init=10, random_state=42).fit(X).inertia_ for k in ks]
    model = KMeans(n_clusters=args.clusters, n_init=10, random_state=42)
    df["cluster"] = model.fit_predict(X)
    sample_size = min(args.silhouette_sample, len(df))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), sample_size, replace=False)
    score = (silhouette_score(X[idx], df["cluster"].to_numpy()[idx])
             if 2 <= df["cluster"].to_numpy()[idx].max() + 1
             and 2 <= df["cluster"].iloc[idx].nunique() < sample_size else float("nan"))
    print(f"Silhouette score ({sample_size} sampled rows): {score:.4f}")
    pd.DataFrame([{"clusters": args.clusters, "sample_size": sample_size,
                   "silhouette": score}]).to_csv(args.output / "metrics.csv", index=False)
    summary = df.groupby("cluster")[FEATURES + [TARGET]].mean()
    summary.insert(0, "count", df.groupby("cluster").size())
    summary.to_csv(args.output / "cluster_summary.csv")
    print(summary.to_string())
    for col in PROFILE:
        pd.crosstab(df["cluster"], df[col], normalize="index").to_csv(args.output / f"{col}_distribution.csv")
    fig, ax = plt.subplots()
    ax.plot(list(ks), inertia, marker="o")
    ax.set(xlabel="Number of clusters", ylabel="Inertia", title="Elbow method")
    fig.tight_layout()
    fig.savefig(args.output / "elbow.png", dpi=150)
    plt.close(fig)
    embedding = PCA(n_components=2).fit_transform(X)
    fig, ax = plt.subplots()
    scatter = ax.scatter(embedding[:, 0], embedding[:, 1], c=df["cluster"], s=8,
                         alpha=.45, cmap="viridis")
    fig.colorbar(scatter, ax=ax, label="Cluster")
    ax.set(xlabel="PC 1", ylabel="PC 2", title="Delivery-person characteristics")
    fig.tight_layout()
    fig.savefig(args.output / "pca_clusters.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
