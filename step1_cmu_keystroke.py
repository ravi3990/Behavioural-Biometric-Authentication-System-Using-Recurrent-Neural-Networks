"""
============================================================
STEP 1 — CMU Keystroke Dynamics Benchmark Dataset
============================================================
Dataset: DSL-StrongPassword.csv
Source : http://www.cs.cmu.edu/~keystroke/
Subjects: 51 users, 400 password repetitions per user
Password typed: ".tie5Roanl"

Column naming convention in CMU dataset:
  H.key   = Hold time      (Dwell time: key-press to key-release)
  DD.a.b  = Down-Down time (time between key-a pressed to key-b pressed)
  UD.a.b  = Up-Down time   (time between key-a released to key-b pressed = Flight time)

What this script does:
  1. Downloads / loads the CSV
  2. Extracts per-repetition features:
       - Mean & Std Dwell Time
       - Mean & Std Flight Time (UD columns)
       - Mean & Std Down-Down latency (digraph latency)
       - Typing speed (total duration of the repetition)
  3. Saves a clean feature DataFrame for use in Step 3 (windowing pipeline)
============================================================
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path


# ── Configuration ────────────────────────────────────────────────────────────
RAW_DATA_PATH = "data/DSL-StrongPassword.csv"   # put your downloaded CSV here
OUTPUT_PATH   = "data/cmu_features.csv"
os.makedirs("data", exist_ok=True)


# ── Helper: Download dataset if not present ───────────────────────────────────
def download_cmu_dataset(save_path: str) -> None:
    """
    The CMU dataset is publicly available. This function attempts a direct
    download. If that fails, it prints manual instructions.
    """
    import urllib.request
    url = "http://www.cs.cmu.edu/~keystroke/DSL-StrongPassword.csv"
    print(f"Downloading CMU dataset from:\n  {url}")
    try:
        urllib.request.urlretrieve(url, save_path)
        print(f"  Saved to: {save_path}")
    except Exception as e:
        print(f"\n[!] Auto-download failed: {e}")
        print("    Please download manually:")
        print(f"    1. Visit: {url}")
        print(f"    2. Save as: {save_path}")


# ── Load Raw Data ─────────────────────────────────────────────────────────────
def load_raw(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        download_cmu_dataset(path)
    df = pd.read_csv(path)
    print(f"\n[CMU] Loaded {len(df):,} rows × {len(df.columns)} cols")
    print(f"      Subjects : {df['subject'].nunique()}")
    print(f"      Sessions : {df['sessionIndex'].nunique()}")
    print(f"      Columns  : {list(df.columns[:6])} ...")
    return df


# ── Column Categoriser ────────────────────────────────────────────────────────
def categorise_columns(df: pd.DataFrame):
    """
    Split the timing columns into three groups:
      H   → Hold / Dwell time columns
      UD  → Up-Down / Flight time columns
      DD  → Down-Down / Digraph latency columns
    """
    h_cols  = [c for c in df.columns if c.startswith("H.")]
    ud_cols = [c for c in df.columns if c.startswith("UD.")]
    dd_cols = [c for c in df.columns if c.startswith("DD.")]
    print(f"\n[CMU] Timing columns found:")
    print(f"      Hold (H)  : {len(h_cols)}  e.g. {h_cols[:3]}")
    print(f"      Flight(UD): {len(ud_cols)}  e.g. {ud_cols[:3]}")
    print(f"      Digraph(DD): {len(dd_cols)} e.g. {dd_cols[:3]}")
    return h_cols, ud_cols, dd_cols


# ── Feature Extraction (per repetition row) ───────────────────────────────────
def extract_features(df: pd.DataFrame,
                     h_cols: list,
                     ud_cols: list,
                     dd_cols: list) -> pd.DataFrame:
    """
    Derive summary statistics across the timing columns for every
    single password-repetition row in the CMU dataset.

    Each row in CMU = one full typing of the 10-character password.
    We summarise across characters within that typing event.

    Features produced per row
    ──────────────────────────
    dwell_mean    : average key-hold duration (ms) → captures typing speed
    dwell_std     : variability in hold times     → captures rhythm consistency
    flight_mean   : average inter-key gap (ms)    → transition speed
    flight_std    : variability in flight times
    digraph_mean  : average down-down latency (ms) → coordination speed
    digraph_std   : variability in digraph timing
    total_duration: sum of all hold + flight times → overall typing speed proxy
    typing_speed  : characters per second (10 chars / total_duration)
    """
    features = pd.DataFrame()

    # Metadata
    features["subject"]      = df["subject"]
    features["sessionIndex"] = df["sessionIndex"]
    features["rep"]          = df["rep"]

    # ── Dwell Time (Hold) ─────────────────────────────────────────────────────
    h_data = df[h_cols]
    features["dwell_mean"]  = h_data.mean(axis=1)
    features["dwell_std"]   = h_data.std(axis=1)
    features["dwell_min"]   = h_data.min(axis=1)
    features["dwell_max"]   = h_data.max(axis=1)

    # ── Flight Time (Up-Down) ─────────────────────────────────────────────────
    ud_data = df[ud_cols]
    features["flight_mean"] = ud_data.mean(axis=1)
    features["flight_std"]  = ud_data.std(axis=1)
    features["flight_min"]  = ud_data.min(axis=1)
    features["flight_max"]  = ud_data.max(axis=1)

    # ── Digraph Latency (Down-Down) ───────────────────────────────────────────
    dd_data = df[dd_cols]
    features["digraph_mean"] = dd_data.mean(axis=1)
    features["digraph_std"]  = dd_data.std(axis=1)
    features["digraph_min"]  = dd_data.min(axis=1)
    features["digraph_max"]  = dd_data.max(axis=1)

    # ── Typing Speed ──────────────────────────────────────────────────────────
    # total_duration = sum of all hold times + sum of all flight times (seconds)
    features["total_duration"] = (h_data.sum(axis=1) + ud_data.sum(axis=1))

    # Avoid division by zero; password is 10 characters
    features["typing_speed"] = 10.0 / features["total_duration"].replace(0, np.nan)

    # ── Negative-time Guard ───────────────────────────────────────────────────
    # CMU dataset occasionally has slightly negative values (measurement artifact)
    timing_cols = [c for c in features.columns
                   if c not in ["subject", "sessionIndex", "rep"]]
    features[timing_cols] = features[timing_cols].clip(lower=0)

    print(f"\n[CMU] Feature extraction complete: {features.shape}")
    print(f"      Feature columns: {timing_cols}")
    return features


# ── Sanity Check ──────────────────────────────────────────────────────────────
def sanity_check(features: pd.DataFrame) -> None:
    print("\n[CMU] Sanity check — feature statistics:")
    print(features.describe().round(4).to_string())

    null_count = features.isnull().sum().sum()
    print(f"\n      Null values total: {null_count}")
    if null_count > 0:
        print("      Rows with nulls will be dropped in Step 3.")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  STEP 1 — CMU Keystroke Feature Extraction")
    print("=" * 60)

    # 1. Load
    df = load_raw(RAW_DATA_PATH)

    # 2. Identify timing columns
    h_cols, ud_cols, dd_cols = categorise_columns(df)

    # 3. Extract features
    features = extract_features(df, h_cols, ud_cols, dd_cols)

    # 4. Sanity check
    sanity_check(features)

    # 5. Save
    features.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[CMU] Features saved → {OUTPUT_PATH}")
    print(f"      Shape: {features.shape}")
    print("\n  ✓  Step 1 complete. Run step2_mouse_features.py next.\n")


if __name__ == "__main__":
    main()
