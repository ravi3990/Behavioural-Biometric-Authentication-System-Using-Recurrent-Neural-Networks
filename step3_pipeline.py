"""
============================================================
STEP 3 — Full Preprocessing Pipeline
============================================================
Inputs  : data/cmu_features.csv   (from step1_cmu_keystroke.py)
          data/mouse_features.csv (from step2_mouse_features.py)
          [Mouse features optional — keystroke-only mode also supported]

What this script does:
  1. Merge keystroke + mouse features into one multi-modal dataset
  2. Create sliding windows over CMU keystroke repetitions
  3. Simulate session-hijacking labels
       1 = Legitimate user (genuine typing sequences)
       0 = Impersonator (another subject's data injected mid-session)
  4. Apply Min-Max normalisation (fit on train, applied to val/test)
  5. Stratified 70 / 15 / 15 split by user
  6. Save ready-to-train NumPy arrays + metadata CSV

Output files:
  data/processed/X_train.npy, y_train.npy
  data/processed/X_val.npy,   y_val.npy
  data/processed/X_test.npy,  y_test.npy
  data/processed/feature_names.txt
  data/processed/scaler_params.csv   (min/max per feature for reproducibility)
  data/processed/label_summary.csv
============================================================
"""

import os
import json
import random
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import MinMaxScaler

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── Configuration ────────────────────────────────────────────────────────────
CMU_FEATURES_PATH   = "data/cmu_features.csv"
MOUSE_FEATURES_PATH = "data/mouse_features.csv"   # set to None to skip mouse
OUTPUT_DIR          = "data/processed"

WINDOW_SIZE         = 5      # number of CMU repetitions per sequence window
STEP_SIZE           = 1      # sliding step (1 = maximum overlap)
IMPERSONATION_RATIO = 0.3    # 30% of windows will be labelled as impersonators

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
# TEST_RATIO  = 0.15 (implicit: 1 - TRAIN - VAL)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ──────────────────────────────────────────────────────────────────────────────
# 1.  LOAD & MERGE FEATURES
# ──────────────────────────────────────────────────────────────────────────────
def load_keystroke(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"\n[Pipeline] Keystroke features loaded: {df.shape}")
    return df


def load_mouse(path: str | None) -> pd.DataFrame | None:
    if path is None or not Path(path).exists():
        print("[Pipeline] Mouse features not found — running keystroke-only mode.")
        return None
    df = pd.read_csv(path)
    # Rename user_id to subject for join
    if "user_id" in df.columns:
        df.rename(columns={"user_id": "subject"}, inplace=True)
    print(f"[Pipeline] Mouse features loaded: {df.shape}")
    return df


def merge_modalities(ks_df: pd.DataFrame,
                     mouse_df: pd.DataFrame | None) -> pd.DataFrame:
    """
    Merge keystroke and mouse data on (subject, session_id).
    If mouse data is absent, returns keystroke features only.

    CMU has no session concept beyond (subject, sessionIndex, rep).
    We treat each (subject, sessionIndex) group as one session.
    """
    if mouse_df is None:
        print("[Pipeline] Using keystroke features only.")
        return ks_df

    # Aggregate mouse features per (subject, session) — one row per session
    mouse_agg = (mouse_df
                 .drop(columns=["window_start"], errors="ignore")
                 .groupby(["subject", "session_id"])
                 .mean()
                 .reset_index())

    # Rename mouse session_id to sessionIndex for merge
    mouse_agg.rename(columns={"session_id": "sessionIndex"}, inplace=True)

    merged = pd.merge(ks_df, mouse_agg,
                      on=["subject", "sessionIndex"],
                      how="left")

    print(f"[Pipeline] After merge: {merged.shape}  "
          f"(null mouse rows: {merged.isnull().any(axis=1).sum()})")

    # Fill mouse nulls with column means (sessions with no mouse data)
    mouse_cols = [c for c in mouse_agg.columns
                  if c not in ["subject", "sessionIndex"]]
    merged[mouse_cols] = merged[mouse_cols].fillna(merged[mouse_cols].mean())
    return merged


# ──────────────────────────────────────────────────────────────────────────────
# 2.  FEATURE COLUMNS
# ──────────────────────────────────────────────────────────────────────────────
META_COLS = {"subject", "sessionIndex", "rep"}

def get_feature_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in META_COLS]


# ──────────────────────────────────────────────────────────────────────────────
# 3.  SLIDING WINDOW CREATION
# ──────────────────────────────────────────────────────────────────────────────
def create_windows(df: pd.DataFrame,
                   feature_cols: list,
                   window_size: int = 5,
                   step_size: int = 1) -> tuple[np.ndarray, np.ndarray, list]:
    """
    Produce overlapping sliding windows over each user's repetition sequence.

    For CMU: each row = one password repetition.
    A window of size 5 = 5 consecutive repetitions from the same user/session.

    Returns
    -------
    X        : ndarray shape (N_windows, window_size, n_features)
    subjects : list  (subject ID for each window — used for stratified split)
    indices  : list  (window start index in the original df — for debugging)
    """
    print(f"\n[Pipeline] Creating sliding windows "
          f"(size={window_size}, step={step_size})...")

    X_list  = []
    sub_list = []

    # Group by subject → preserve each user's temporal order
    for subject, grp in df.groupby("subject"):
        grp_vals = grp[feature_cols].values   # shape (n_reps, n_features)
        n        = len(grp_vals)

        for start in range(0, n - window_size + 1, step_size):
            window = grp_vals[start : start + window_size]
            X_list.append(window)
            sub_list.append(subject)

    X = np.array(X_list, dtype=np.float32)   # (N, window_size, n_features)
    print(f"[Pipeline] Windows created: {X.shape[0]:,} "
          f"of shape ({window_size}, {len(feature_cols)})")
    return X, sub_list


# ──────────────────────────────────────────────────────────────────────────────
# 4.  IMPERSONATION LABELLING (Session Hijacking Simulation)
# ──────────────────────────────────────────────────────────────────────────────
def create_labels(X: np.ndarray,
                  subjects: list,
                  df: pd.DataFrame,
                  feature_cols: list,
                  impersonation_ratio: float = 0.30,
                  window_size: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Simulate session-hijacking events by replacing a proportion of windows
    with data from a DIFFERENT subject.

    Label assignment:
      1 = Legitimate user    (window belongs to the expected subject)
      0 = Impersonator        (window contains data from a different subject)

    Approach:
      For each window marked as 'impersonator', we randomly pick a second
      subject and substitute the full window with their data. This mimics
      an attacker taking over the session mid-way.

    Returns
    -------
    X_labelled : ndarray (N, window_size, n_features) — X with some replaced
    y          : ndarray (N,) of int labels (1 or 0)
    """
    print(f"\n[Pipeline] Generating labels "
          f"(impersonation_ratio={impersonation_ratio:.0%})...")

    n_windows  = len(X)
    y          = np.ones(n_windows, dtype=np.int32)   # default: legitimate

    # Build a lookup: subject → list of feature arrays
    subj_data = {}
    for subject, grp in df.groupby("subject"):
        subj_data[subject] = grp[feature_cols].values

    unique_subjects = list(subj_data.keys())
    n_impersonated  = int(n_windows * impersonation_ratio)

    # Randomly select windows to impersonate
    imposter_indices = random.sample(range(n_windows), n_impersonated)

    for idx in imposter_indices:
        original_subject = subjects[idx]

        # Pick a different subject as the impersonator
        candidates = [s for s in unique_subjects if s != original_subject]
        if not candidates:
            continue
        imposter_subject = random.choice(candidates)

        # Replace the window with the impersonator's data
        imp_data = subj_data[imposter_subject]
        if len(imp_data) >= window_size:
            start = random.randint(0, len(imp_data) - window_size)
            X[idx] = imp_data[start : start + window_size]
        else:
            # Repeat available rows if impersonator has fewer reps
            X[idx] = np.resize(imp_data, (window_size, imp_data.shape[1]))

        y[idx] = 0   # label as impersonator

    print(f"[Pipeline] Labels: {np.sum(y==1):,} legitimate  |  "
          f"{np.sum(y==0):,} impersonators")
    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# 5.  NORMALISATION (Min-Max, fit on train only)
# ──────────────────────────────────────────────────────────────────────────────
def normalise(X_train: np.ndarray,
              X_val:   np.ndarray,
              X_test:  np.ndarray,
              feature_cols: list) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                           dict]:
    """
    Apply Min-Max normalisation to scale each feature to [0, 1].

    CRITICAL: The scaler is fit ONLY on training data, then applied to
    validation and test. This prevents data leakage.

    We reshape (N, T, F) → (N*T, F) for the scaler, then reshape back.
    """
    print("\n[Pipeline] Normalising features (Min-Max, fit on train)...")

    n_train, T, F = X_train.shape

    # Flatten the time dimension for fitting
    X_tr_flat = X_train.reshape(-1, F)
    X_vl_flat = X_val.reshape(-1, F)
    X_te_flat = X_test.reshape(-1, F)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(X_tr_flat)

    X_train_norm = scaler.transform(X_tr_flat).reshape(X_train.shape)
    X_val_norm   = scaler.transform(X_vl_flat).reshape(X_val.shape)
    X_test_norm  = scaler.transform(X_te_flat).reshape(X_test.shape)

    # Save scaler params for reproducibility
    scaler_params = {
        "feature":  feature_cols,
        "data_min": scaler.data_min_.tolist(),
        "data_max": scaler.data_max_.tolist(),
        "scale":    scaler.scale_.tolist(),
    }

    print(f"[Pipeline] Train range after norm: "
          f"[{X_train_norm.min():.3f}, {X_train_norm.max():.3f}]")
    print(f"[Pipeline] Val   range after norm: "
          f"[{X_val_norm.min():.3f},  {X_val_norm.max():.3f}]")
    print(f"[Pipeline] Test  range after norm: "
          f"[{X_test_norm.min():.3f},  {X_test_norm.max():.3f}]")

    return X_train_norm, X_val_norm, X_test_norm, scaler_params


# ──────────────────────────────────────────────────────────────────────────────
# 6.  STRATIFIED TRAIN / VAL / TEST SPLIT
# ──────────────────────────────────────────────────────────────────────────────
def stratified_split(X: np.ndarray,
                     y: np.ndarray,
                     subjects: list,
                     train_ratio: float = 0.70,
                     val_ratio:   float = 0.15):
    """
    Split windows into train / val / test maintaining the class balance
    (stratify on label y) so impersonator windows appear in all three splits.

    We do NOT split by subject — each subject's windows may appear in any
    split. This tests the model's ability to learn general behavioral patterns,
    not just per-user memorisation.

    For per-user evaluation (leave-one-subject-out), see optional variant below.
    """
    print(f"\n[Pipeline] Splitting: "
          f"{train_ratio:.0%} train / {val_ratio:.0%} val / "
          f"{1-train_ratio-val_ratio:.0%} test  (stratified on label)")

    # Step 1: split off test set
    test_ratio = 1.0 - train_ratio - val_ratio
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=test_ratio,
        stratify=y,
        random_state=42
    )

    # Step 2: split train / val from the remainder
    val_ratio_adj = val_ratio / (train_ratio + val_ratio)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=val_ratio_adj,
        stratify=y_trainval,
        random_state=42
    )

    for name, xs, ys in [("Train", X_train, y_train),
                          ("Val",   X_val,   y_val),
                          ("Test",  X_test,  y_test)]:
        pos = np.sum(ys == 1)
        neg = np.sum(ys == 0)
        print(f"  {name:5s}: {len(xs):6,} windows  "
              f"(legit={pos:,} | impostor={neg:,}  "
              f"ratio={neg/len(ys):.1%} impersonation)")

    return X_train, X_val, X_test, y_train, y_val, y_test


# ──────────────────────────────────────────────────────────────────────────────
# 7.  SAVE OUTPUTS
# ──────────────────────────────────────────────────────────────────────────────
def save_outputs(X_train, X_val, X_test,
                 y_train, y_val, y_test,
                 feature_cols: list,
                 scaler_params: dict,
                 output_dir: str):

    np.save(f"{output_dir}/X_train.npy", X_train)
    np.save(f"{output_dir}/X_val.npy",   X_val)
    np.save(f"{output_dir}/X_test.npy",  X_test)
    np.save(f"{output_dir}/y_train.npy", y_train)
    np.save(f"{output_dir}/y_val.npy",   y_val)
    np.save(f"{output_dir}/y_test.npy",  y_test)

    # Feature names
    with open(f"{output_dir}/feature_names.txt", "w") as f:
        f.write("\n".join(feature_cols))

    # Scaler params
    pd.DataFrame({
        "feature": scaler_params["feature"],
        "min":     scaler_params["data_min"],
        "max":     scaler_params["data_max"],
        "scale":   scaler_params["scale"],
    }).to_csv(f"{output_dir}/scaler_params.csv", index=False)

    # Label summary
    summary = {
        "split":            ["train",    "val",    "test"],
        "n_windows":        [len(y_train), len(y_val), len(y_test)],
        "n_legitimate":     [int((y_train==1).sum()), int((y_val==1).sum()),   int((y_test==1).sum())],
        "n_impersonator":   [int((y_train==0).sum()), int((y_val==0).sum()),   int((y_test==0).sum())],
    }
    pd.DataFrame(summary).to_csv(f"{output_dir}/label_summary.csv", index=False)

    print(f"\n[Pipeline] All files saved to: {output_dir}/")
    for fname in sorted(os.listdir(output_dir)):
        size = Path(f"{output_dir}/{fname}").stat().st_size
        print(f"  {fname:40s}  {size/1024:.1f} KB")


# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  STEP 3 — Full Preprocessing Pipeline")
    print("=" * 60)

    # 1. Load
    ks_df    = load_keystroke(CMU_FEATURES_PATH)
    mouse_df = load_mouse(MOUSE_FEATURES_PATH)

    # 2. Merge modalities
    df = merge_modalities(ks_df, mouse_df)

    # 3. Feature columns
    feature_cols = get_feature_cols(df)
    print(f"\n[Pipeline] Feature columns ({len(feature_cols)}): {feature_cols}")

    # Drop rows with any NaN in feature columns
    before = len(df)
    df = df.dropna(subset=feature_cols)
    print(f"[Pipeline] Dropped {before - len(df)} rows with NaN values.")

    # 4. Sliding windows
    X, subjects = create_windows(df, feature_cols,
                                  window_size=WINDOW_SIZE,
                                  step_size=STEP_SIZE)

    # 5. Labels (simulate impersonation)
    X, y = create_labels(X, subjects, df, feature_cols,
                          impersonation_ratio=IMPERSONATION_RATIO,
                          window_size=WINDOW_SIZE)

    # 6. Stratified split (BEFORE normalisation — prevents leakage)
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X, y, subjects,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO
    )

    # 7. Normalise (fit on train ONLY)
    X_train, X_val, X_test, scaler_params = normalise(
        X_train, X_val, X_test, feature_cols
    )

    # 8. Save
    save_outputs(X_train, X_val, X_test,
                 y_train, y_val, y_test,
                 feature_cols, scaler_params,
                 OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  ✓  Step 3 complete!")
    print(f"     X_train shape: {X_train.shape}  (samples, timesteps, features)")
    print(f"     X_val   shape: {X_val.shape}")
    print(f"     X_test  shape: {X_test.shape}")
    print("     Ready for step4_lstm_model.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
