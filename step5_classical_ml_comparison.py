"""
============================================================
STEP 5 — Classical ML Comparison Models (Random Forest / XGBoost)
============================================================
Purpose: An independent, non-deep-learning comparison model to test
against the LSTM baselines from Step 4. Uses the SAME leakage-safe
data splits produced by Step 3, so results are directly comparable.

Since tree-based models don't natively process sequences, each
(window_size, n_features) window is aggregated into summary statistics
(mean, std, min, max per feature) — a standard technique for adapting
sequential data to non-sequential classifiers.

Outputs:
  models/random_forest.pkl
  models/xgboost.pkl              (if xgboost is installed)
  plots/rf_feature_importance.png
  plots/xgb_feature_importance.png (if xgboost is installed)
  models/results_summary.csv       (merged with Step 4's LSTM results)

Install: pip install scikit-learn xgboost joblib
============================================================
"""

from __future__ import annotations

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, confusion_matrix, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

warnings.filterwarnings("ignore")
np.random.seed(42)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[Step5] xgboost not installed — skipping XGBoost variant.")
    print("        Install with: pip install xgboost")

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR   = "data/processed"
MODEL_DIR  = "models"
PLOT_DIR   = "plots"

LATENCY_TRIALS      = 200
LATENCY_MAX_WINDOWS = 20
WINDOW_SECONDS      = 30
GREEN_THRESHOLD     = 0.80

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)


# ── Load Data (same splits as Step 4) ─────────────────────────────────────────
def load_data():
    print("[Step5] Loading preprocessed data (same splits as Step 4)...")
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_val   = np.load(f"{DATA_DIR}/X_val.npy")
    X_test  = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_val   = np.load(f"{DATA_DIR}/y_val.npy")
    y_test  = np.load(f"{DATA_DIR}/y_test.npy")

    with open(f"{DATA_DIR}/feature_names.txt") as f:
        feature_names = [l.strip() for l in f.readlines()]

    print(f"  X_train: {X_train.shape}  X_val: {X_val.shape}  X_test: {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


# ── Window Aggregation (sequence -> flat feature vector) ─────────────────────
def aggregate_windows(X: np.ndarray, feature_names: list) -> tuple[np.ndarray, list]:
    """
    Converts (N, timesteps, n_features) -> (N, n_features * 4) by computing
    mean, std, min, max across the timestep axis for each feature.

    This is the standard approach for feeding sequential data into
    non-sequential classifiers like Random Forest / XGBoost, and keeps
    the resulting feature count manageable and individually interpretable
    (unlike naive flattening, which loses the "which stat mattered" signal).
    """
    mean_feats = X.mean(axis=1)
    std_feats  = X.std(axis=1)
    min_feats  = X.min(axis=1)
    max_feats  = X.max(axis=1)

    X_agg = np.concatenate([mean_feats, std_feats, min_feats, max_feats], axis=1)

    agg_names = ([f"{f}_mean" for f in feature_names] +
                 [f"{f}_std"  for f in feature_names] +
                 [f"{f}_min"  for f in feature_names] +
                 [f"{f}_max"  for f in feature_names])

    print(f"[Step5] Aggregated window shape: {X.shape} -> {X_agg.shape}")
    return X_agg, agg_names


# ── Metrics (identical definitions to Step 4, for apples-to-apples comparison)
def compute_eer(y_true: np.ndarray, y_scores: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr
    eer_idx   = np.argmin(np.abs(fpr - fnr))
    eer       = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    threshold = thresholds[eer_idx]
    return float(eer), float(threshold)


def compute_far_frr(y_true: np.ndarray, y_scores: np.ndarray,
                    threshold: float) -> tuple[float, float]:
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return float(far), float(frr)


def simulate_detection_latency(predict_fn, X_test: np.ndarray, y_test: np.ndarray,
                               window_seconds: int = WINDOW_SECONDS,
                               n_trials: int = LATENCY_TRIALS,
                               max_windows: int = LATENCY_MAX_WINDOWS) -> dict:
    """Same logic as Step 4's fixed version — samples DIFFERENT impostor
    windows per trial rather than repeatedly scoring one static window."""
    imposter_idx = np.where(y_test == 0)[0]
    if len(imposter_idx) == 0:
        return {}

    trials = min(n_trials, len(imposter_idx))
    rng = np.random.default_rng(42)
    sampled_idx = rng.choice(imposter_idx, size=(trials, max_windows), replace=True)

    X_batch = X_test[sampled_idx.reshape(-1)]
    scores = predict_fn(X_batch).reshape(trials, max_windows)

    latencies  = []
    undetected = 0
    for t in range(trials):
        below = np.where(scores[t] < GREEN_THRESHOLD)[0]
        if len(below) > 0:
            latencies.append((int(below[0]) + 1) * window_seconds)
        else:
            undetected += 1

    return {
        "mean_latency_s"  : float(np.mean(latencies)) if latencies else None,
        "median_latency_s": float(np.median(latencies)) if latencies else None,
        "detection_rate"  : len(latencies) / trials,
        "n_undetected"    : undetected,
    }


# ── Feature Importance Plot ───────────────────────────────────────────────────
def plot_feature_importance(importances: np.ndarray, feature_names: list,
                            model_name: str, top_n: int = 15):
    idx = np.argsort(importances)[::-1][:top_n]
    top_feats = [feature_names[i] for i in idx]
    top_vals  = importances[idx]

    plt.figure(figsize=(9, 6))
    plt.barh(range(len(top_feats)), top_vals[::-1])
    plt.yticks(range(len(top_feats)), top_feats[::-1])
    plt.xlabel("Feature Importance")
    plt.title(f"Top {top_n} Feature Importances — {model_name}")
    plt.tight_layout()
    path = f"{PLOT_DIR}/{model_name.lower().replace(' ', '_')}_feature_importance.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")

    print(f"\n[Step5] Top 10 features for {model_name}:")
    for i in idx[:10]:
        print(f"    {feature_names[i]:35s}  {importances[i]:.4f}")


# ── Train + Evaluate One Model ────────────────────────────────────────────────
def train_and_evaluate(model, model_name: str,
                       X_train, y_train, X_val, y_val, X_test, y_test,
                       feature_names: list) -> dict:
    print(f"\n{'='*60}")
    print(f"  Training: {model_name}")
    print(f"{'='*60}")

    # Combine train+val for classical ML (no early-stopping mechanism needed
    # the way Keras uses a validation set; more training data is beneficial)
    X_fit = np.concatenate([X_train, X_val], axis=0)
    y_fit = np.concatenate([y_train, y_val], axis=0)

    model.fit(X_fit, y_fit)

    trust_scores = model.predict_proba(X_test)[:, 1]   # P(class == legitimate)

    eer, eer_threshold = compute_eer(y_test, trust_scores)
    far, frr           = compute_far_frr(y_test, trust_scores, eer_threshold)
    roc_auc             = roc_auc_score(y_test, trust_scores)
    fpr, tpr, _          = roc_curve(y_test, trust_scores, pos_label=1)

    print(f"\n  ── Results for {model_name} ──")
    print(f"  EER      : {eer:.4f}  ({eer:.1%})")
    print(f"  FAR      : {far:.4f}  ({far:.1%})")
    print(f"  FRR      : {frr:.4f}  ({frr:.1%})")
    print(f"  ROC AUC  : {roc_auc:.4f}")

    def predict_fn(X):
        return model.predict_proba(X)[:, 1]

    latency_stats = simulate_detection_latency(predict_fn, X_test, y_test)
    if latency_stats:
        print(f"  Mean detection latency: {latency_stats.get('mean_latency_s', 'N/A')}")

    if hasattr(model, "feature_importances_"):
        plot_feature_importance(model.feature_importances_, feature_names, model_name)

    model_path = f"{MODEL_DIR}/{model_name.lower().replace(' ', '_')}.pkl"
    joblib.dump(model, model_path)
    print(f"[Step5] Model saved: {model_path}")

    return {
        "model": model_name, "eer": eer, "far": far, "frr": frr,
        "roc_auc": roc_auc, "threshold": eer_threshold,
        "fpr": fpr, "tpr": tpr, **latency_stats,
    }


# ── Merge with Step 4's LSTM results ─────────────────────────────────────────
def merge_with_lstm_results(new_results: list):
    lstm_path = f"{MODEL_DIR}/results_summary.csv"
    new_df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("fpr", "tpr")}
                           for r in new_results])

    if Path(lstm_path).exists():
        lstm_df = pd.read_csv(lstm_path)
        # Avoid duplicate rows if this script is re-run
        lstm_df = lstm_df[~lstm_df["model"].isin(new_df["model"])]
        combined = pd.concat([lstm_df, new_df], ignore_index=True)
    else:
        combined = new_df

    combined.to_csv(lstm_path, index=False)
    print(f"\n[Step5] Combined results saved -> {lstm_path}")
    return combined


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  STEP 5 — Classical ML Comparison (Random Forest / XGBoost)")
    print("=" * 60)

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_data()

    X_train_agg, agg_names = aggregate_windows(X_train, feature_names)
    X_val_agg,   _         = aggregate_windows(X_val,   feature_names)
    X_test_agg,  _         = aggregate_windows(X_test,  feature_names)

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"\n[Step5] Class weights: {class_weight_dict}")

    results = []

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3,
        class_weight=class_weight_dict, random_state=42, n_jobs=-1
    )
    results.append(train_and_evaluate(
        rf, "Random Forest", X_train_agg, y_train, X_val_agg, y_val,
        X_test_agg, y_test, agg_names
    ))

    if XGBOOST_AVAILABLE:
        scale_pos_weight = class_weight_dict[0] / class_weight_dict[1]
        xgb = XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            scale_pos_weight=scale_pos_weight, eval_metric="logloss",
            random_state=42, n_jobs=-1
        )
        results.append(train_and_evaluate(
            xgb, "XGBoost", X_train_agg, y_train, X_val_agg, y_val,
            X_test_agg, y_test, agg_names
        ))

    combined = merge_with_lstm_results(results)

    print("\n" + "=" * 60)
    print("  FULL COMBINED COMPARISON TABLE (LSTM + Classical ML)")
    print("=" * 60)
    display_cols = ["model", "eer", "far", "frr", "roc_auc"]
    display_cols = [c for c in display_cols if c in combined.columns]
    print(combined[display_cols].to_string(index=False))

    print("\n  ✓  Step 5 complete!\n")


if __name__ == "__main__":
    main()
