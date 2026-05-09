"""
Preprocess raw UCI data:
1. Load 15-min data, resample to hourly
2. Classify each consumer as low / medium / high consumption
3. Per-consumer normalization (z-score by consumer's own mean/std)
4. Save class_info for correct inverse transform at generation time
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROC_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RAW_FILE = RAW_DIR / "LD2011_2014.txt"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

LOW_PCT = 33
HIGH_PCT = 67


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_FILE, sep=";", decimal=",", low_memory=False)
    df = df.rename(columns={"Unnamed: 0": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"], dayfirst=False)
    df = df.set_index("timestamp")
    df = df.replace(0, np.nan)
    df = df * 1000
    return df


def resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    hourly = df.resample("h").mean()
    before = hourly.shape[1]
    hourly = hourly.dropna(axis=1, thresh=len(hourly) * 0.5)
    after = hourly.shape[1]
    print(f"Dropped {before - after} clients with >50% missing data.")
    return hourly


def classify_profiles(df: pd.DataFrame) -> dict:
    daily_kwh = df.resample("D").sum() / 1000.0
    means = daily_kwh.mean().sort_values()
    low_thresh = means.quantile(LOW_PCT / 100)
    high_thresh = means.quantile(HIGH_PCT / 100)
    print(f"Profile thresholds: low < {low_thresh:.1f} < medium < {high_thresh:.1f} < high kWh/day")
    profiles = {}
    for col in df.columns:
        m = means[col]
        if m <= low_thresh:
            profiles[col] = "low"
        elif m >= high_thresh:
            profiles[col] = "high"
        else:
            profiles[col] = "medium"
    counts = pd.Series(profiles).value_counts()
    print(f"Profile distribution: {counts.to_dict()}")
    return profiles


def build_and_normalize(df: pd.DataFrame, profiles: dict) -> tuple:
    """
    Per-consumer normalization: each consumer's 24h sequences are
    normalized by that consumer's own mean and std.
    Also saves per-class average stats for correct inverse transform.
    """
    n_full_days = len(df) // 24
    df_trimmed = df.iloc[: n_full_days * 24]
    label_map = {"low": 0, "medium": 1, "high": 2}

    class_means = {0: [], 1: [], 2: []}
    class_stds = {0: [], 1: [], 2: []}

    X_list = []
    y_list = []

    for col in df_trimmed.columns:
        label = label_map[profiles[col]]
        vals = df_trimmed[col].values.reshape(-1, 24)
        valid = ~np.any(np.isnan(vals), axis=1)
        vals = vals[valid]
        if len(vals) == 0:
            continue

        consumer_mean = vals.mean()
        consumer_std = vals.std()
        if consumer_std < 1e-6:
            continue

        vals_norm = (vals - consumer_mean) / consumer_std
        class_means[label].append(consumer_mean)
        class_stds[label].append(consumer_std)
        X_list.append(vals_norm)
        y_list.append(np.full(len(vals_norm), label, dtype=np.int64))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)
    X = X[:, :, np.newaxis]

    class_info = {}
    for li in range(3):
        if class_means[li]:
            class_info[li] = {
                "mean": float(np.mean(class_means[li])),
                "std": float(np.mean(class_stds[li])),
                "n_consumers": len(class_means[li]),
            }
    print(f"Total sequences: {X.shape[0]}")
    for li, l in enumerate(["low", "medium", "high"]):
        if li in class_info:
            print(f"  {l}: count={np.sum(y == li):,}  n_consumers={class_info[li]['n_consumers']}  "
                  f"mean={class_info[li]['mean']:.0f} W  std={class_info[li]['std']:.0f} W")
    return X, y, class_info


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading raw data ...")
    df_raw = load_raw()
    print(f"Raw shape: {df_raw.shape}")

    print("Resampling to hourly ...")
    df_hourly = resample_hourly(df_raw)
    print(f"Hourly shape: {df_hourly.shape}")

    print("Classifying consumption profiles ...")
    profiles = classify_profiles(df_hourly)

    print("Building training data with per-consumer normalization ...")
    X_norm, y, class_info = build_and_normalize(df_hourly, profiles)

    np.save(PROC_DIR / "X.npy", X_norm.astype(np.float32))
    np.save(PROC_DIR / "y.npy", y.astype(np.int64))
    with open(PROC_DIR / "class_info.pkl", "wb") as f:
        pickle.dump(class_info, f)
    with open(PROC_DIR / "profiles.pkl", "wb") as f:
        pickle.dump(profiles, f)

    print(f"Saved: X {X_norm.shape}, y {y.shape}")
    print(f"Profile classes: {np.unique(y, return_counts=True)}")


if __name__ == "__main__":
    main()
