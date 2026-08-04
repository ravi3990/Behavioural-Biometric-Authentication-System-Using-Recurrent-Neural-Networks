"""
Step 1 - build features from the CMU keystroke dataset (DSL-StrongPasswordData.csv)

Dataset info: http://www.cs.cmu.edu/~keystroke/
51 subjects, 400 reps each, password is .tie5Roanl

Column prefixes in the raw csv:
  H.key  -> hold time (press to release)
  DD.x.y -> down-down time between two keys
  UD.x.y -> up-down time (flight time) between two keys

Turns the raw per-key timings into summary stats per row (one row =
one password attempt). Output goes to data/cmu_features.csv, picked
up by step3.
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

RAW_DATA_PATH = "data/DSL-StrongPassword.csv"
OUTPUT_PATH = "data/cmu_features.csv"
os.makedirs("data", exist_ok=True)


def download_cmu_dataset(save_path):
    import urllib.request
    url = "https://www.cs.cmu.edu/~keystroke/DSL-StrongPasswordData.csv"
    print(f"downloading CMU dataset from {url}")
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"saved to {save_path}")
    except Exception as exc:
        print(f"download failed: {exc}")
        print(f"grab it manually and place it at {save_path}")


def load_raw(path):
    if not Path(path).exists():
        download_cmu_dataset(path)

    df = pd.read_csv(path)
    print(f"loaded {len(df)} rows, {len(df.columns)} cols")
    print(f"subjects: {df['subject'].nunique()}  sessions: {df['sessionIndex'].nunique()}")
    print(f"first few cols: {list(df.columns[:6])}")
    return df


def categorise_columns(df):
    h_cols = [c for c in df.columns if c.startswith("H.")]
    ud_cols = [c for c in df.columns if c.startswith("UD.")]
    dd_cols = [c for c in df.columns if c.startswith("DD.")]

    print(f"hold: {len(h_cols)}  flight: {len(ud_cols)}  digraph: {len(dd_cols)}")
    return h_cols, ud_cols, dd_cols


def extract_features(df, h_cols, ud_cols, dd_cols):
    # one row per password rep - just summarizing across the timing
    # columns rather than keeping every single key pair
    feat = pd.DataFrame()
    feat["subject"] = df["subject"]
    feat["sessionIndex"] = df["sessionIndex"]
    feat["rep"] = df["rep"]

    h = df[h_cols]
    feat["dwell_mean"] = h.mean(axis=1)
    feat["dwell_std"] = h.std(axis=1)
    feat["dwell_min"] = h.min(axis=1)
    feat["dwell_max"] = h.max(axis=1)

    ud = df[ud_cols]
    feat["flight_mean"] = ud.mean(axis=1)
    feat["flight_std"] = ud.std(axis=1)
    feat["flight_min"] = ud.min(axis=1)
    feat["flight_max"] = ud.max(axis=1)

    dd = df[dd_cols]
    feat["digraph_mean"] = dd.mean(axis=1)
    feat["digraph_std"] = dd.std(axis=1)
    feat["digraph_min"] = dd.min(axis=1)
    feat["digraph_max"] = dd.max(axis=1)

    feat["total_duration"] = h.sum(axis=1) + ud.sum(axis=1)
    feat["typing_speed"] = 10.0 / feat["total_duration"].replace(0, np.nan)

    # a handful of UD values come back negative in the raw data (bad
    # measurements, not real flight times) - just clip to zero
    timing_cols = [c for c in feat.columns if c not in ("subject", "sessionIndex", "rep")]
    feat[timing_cols] = feat[timing_cols].clip(lower=0)

    print(f"features shape: {feat.shape}")
    return feat


def sanity_check(feat):
    print(feat.describe().round(4).to_string())
    nulls = feat.isnull().sum().sum()
    print(f"nulls: {nulls}")
    if nulls:
        print("(these get dropped in step3)")


def main():
    print("Step 1: CMU keystroke feature extraction")

    df = load_raw(RAW_DATA_PATH)
    h_cols, ud_cols, dd_cols = categorise_columns(df)
    feat = extract_features(df, h_cols, ud_cols, dd_cols)
    sanity_check(feat)

    feat.to_csv(OUTPUT_PATH, index=False)
    print(f"saved -> {OUTPUT_PATH}  {feat.shape}")
    print("done, run step2_mouse_features.py next")


if __name__ == "__main__":
    main()
