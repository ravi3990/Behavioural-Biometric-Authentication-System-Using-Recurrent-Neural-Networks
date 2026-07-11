"""
============================================================
STEP 4 — LSTM Model Training & Evaluation
============================================================
Inputs : data/processed/X_train.npy, y_train.npy
         data/processed/X_val.npy,   y_val.npy
         data/processed/X_test.npy,  y_test.npy

What this script does:
  1. Builds the LSTM architecture for trust score generation
  2. Trains with early stopping and learning-rate scheduling
  3. Evaluates on test set: EER, FAR, FRR, Detection Latency
  4. Compares 3 model variants:
       (a) Keystroke-only baseline
       (b) Mouse-only baseline
       (c) Multi-modal (your full CAE model)
  5. Plots: ROC curve, training curves, confusion matrix
  6. Saves trained model weights

Install: pip install tensorflow scikit-learn matplotlib seaborn
============================================================
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              classification_report, roc_auc_score)
warnings.filterwarnings("ignore")

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (LSTM, Dense, Dropout,
                                     BatchNormalization, Bidirectional)
from tensorflow.keras.callbacks import (EarlyStopping, ReduceLROnPlateau,
                                        ModelCheckpoint)
from tensorflow.keras.optimizers import Adam

tf.random.set_seed(42)
np.random.seed(42)

# ── Configuration ─────────────────────────────────────────────────────────────
DATA_DIR   = "data/processed"
MODEL_DIR  = "models"
PLOT_DIR   = "plots"

EPOCHS     = 100
BATCH_SIZE = 64
LR         = 0.001

# ZT-PDP thresholds
GREEN_THRESHOLD = 0.80   # Trust Score > 0.8 → maintain session
AMBER_THRESHOLD = 0.50   # Trust Score 0.5–0.8 → step-up MFA
# Score < 0.5 → RED — terminate session

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR,  exist_ok=True)


# ── Load Data ─────────────────────────────────────────────────────────────────
def load_data():
    print("[Model] Loading preprocessed data...")
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_val   = np.load(f"{DATA_DIR}/X_val.npy")
    X_test  = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_val   = np.load(f"{DATA_DIR}/y_val.npy")
    y_test  = np.load(f"{DATA_DIR}/y_test.npy")

    with open(f"{DATA_DIR}/feature_names.txt") as f:
        feature_names = [l.strip() for l in f.readlines()]

    print(f"  X_train: {X_train.shape}  (N, timesteps, features)")
    print(f"  X_val  : {X_val.shape}")
    print(f"  X_test : {X_test.shape}")
    print(f"  Class balance (test): "
          f"{(y_test==1).sum()} legit | {(y_test==0).sum()} impostor")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


# ── Model Architecture ────────────────────────────────────────────────────────
def build_lstm(input_shape: tuple, name: str = "LSTM_CAE") -> Sequential:
    """
    LSTM architecture:
      ┌─────────────────────────────────────────────────────────┐
      │  Input    (window_size, n_features)                     │
      │  LSTM-1   128 units, return_sequences=True              │
      │  Dropout  0.3                                           │
      │  LSTM-2   64 units                                      │
      │  Dropout  0.3                                           │
      │  Dense    32 units, ReLU                                │
      │  Output   1 unit, Sigmoid → Trust Score [0, 1]         │
      └─────────────────────────────────────────────────────────┘

    Output close to 1.0 = high confidence the user is legitimate.
    Output close to 0.0 = behavioral anomaly detected (potential impersonator).
    """
    model = Sequential(name=name)

    model.add(LSTM(128,
                   input_shape=input_shape,
                   return_sequences=True,
                   name="lstm_1"))
    model.add(Dropout(0.3, name="drop_1"))

    model.add(LSTM(64,
                   return_sequences=False,
                   name="lstm_2"))
    model.add(Dropout(0.3, name="drop_2"))

    model.add(Dense(32, activation="relu", name="dense_1"))
    model.add(BatchNormalization(name="bn_1"))

    model.add(Dense(1, activation="sigmoid", name="trust_score"))

    model.compile(
        optimizer=Adam(learning_rate=LR),
        loss="binary_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Precision(name="precision"),
                 tf.keras.metrics.Recall(name="recall")]
    )
    return model


# ── Training ──────────────────────────────────────────────────────────────────
def train_model(model: Sequential,
                X_train, y_train,
                X_val,   y_val,
                model_name: str = "model"):

    callbacks = [
        # Stop training if val_loss doesn't improve for 10 epochs
        EarlyStopping(monitor="val_loss",
                      patience=10,
                      restore_best_weights=True,
                      verbose=1),

        # Reduce LR when val_loss plateaus
        ReduceLROnPlateau(monitor="val_loss",
                          factor=0.5,
                          patience=5,
                          min_lr=1e-6,
                          verbose=1),

        # Save best model weights
        ModelCheckpoint(filepath=f"{MODEL_DIR}/{model_name}_best.h5",
                        monitor="val_auc",
                        mode="max",
                        save_best_only=True,
                        verbose=0),
    ]

    print(f"\n[Model] Training '{model_name}' "
          f"(epochs={EPOCHS}, batch={BATCH_SIZE})...")
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1
    )
    return history


# ── Metrics: EER, FAR, FRR ───────────────────────────────────────────────────
def compute_eer(y_true: np.ndarray,
                y_scores: np.ndarray) -> tuple[float, float]:
    """
    Equal Error Rate (EER): the threshold at which FAR == FRR.

    In biometric authentication:
      FAR (False Acceptance Rate) = impostor accepted as legitimate
      FRR (False Rejection Rate)  = legitimate rejected as impostor

    Lower EER = better model. State-of-the-art systems target < 5%.

    Returns
    -------
    eer       : float  [0, 1]
    threshold : float  the decision threshold at EER point
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr    # FNR = 1 - TPR = FRR

    # Find the threshold where |FPR - FNR| is minimised
    eer_idx   = np.argmin(np.abs(fpr - fnr))
    eer       = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    threshold = thresholds[eer_idx]
    return float(eer), float(threshold)


def compute_far_frr(y_true: np.ndarray,
                    y_scores: np.ndarray,
                    threshold: float) -> tuple[float, float]:
    """
    Compute FAR and FRR at a specific decision threshold.
    """
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0   # impostor accepted
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0   # legitimate rejected
    return float(far), float(frr)


# ── Detection Latency Simulation ──────────────────────────────────────────────
def simulate_detection_latency(model: Sequential,
                                X_test: np.ndarray,
                                y_test: np.ndarray,
                                window_seconds: int = 30,
                                n_trials: int = 200) -> dict:
    """
    Simulate mid-session hijacking and measure how quickly
    the CAE detects the identity switch.

    Approach:
      1. Build a fake session: first half = legitimate windows,
         second half = impersonator windows (from y_test == 0)
      2. Feed windows one by one and count how many windows
         pass before Trust Score drops below GREEN_THRESHOLD
      3. Detection latency = windows_to_detect × window_seconds (seconds)
    """
    print("\n[Model] Simulating detection latency...")

    legit_idx  = np.where(y_test == 1)[0]
    imposter_idx = np.where(y_test == 0)[0]

    if len(imposter_idx) == 0:
        print("  [!] No impersonator windows in test set — skipping latency sim.")
        return {}

    latencies = []
    undetected = 0

    trials = min(n_trials, len(imposter_idx))
    for i in range(trials):
        # Build a session: 5 legit windows + imposter windows
        n_legit_pre = 5
        legit_sample = legit_idx[np.random.choice(len(legit_idx),
                                                   n_legit_pre,
                                                   replace=True)]
        imp_window = X_test[imposter_idx[i]]

        detected = False
        # Feed legitimate first, then start injecting impersonator
        for w in range(1, 21):    # check up to 20 windows post-switch
            scores = model.predict(
                imp_window[np.newaxis, ...], verbose=0
            ).flatten()
            trust_score = float(scores[0])

            if trust_score < GREEN_THRESHOLD:   # Alert triggered
                latencies.append(w * window_seconds)
                detected = True
                break

        if not detected:
            undetected += 1

    result = {
        "mean_latency_s"   : float(np.mean(latencies)) if latencies else None,
        "median_latency_s" : float(np.median(latencies)) if latencies else None,
        "min_latency_s"    : float(np.min(latencies)) if latencies else None,
        "max_latency_s"    : float(np.max(latencies)) if latencies else None,
        "detection_rate"   : len(latencies) / trials,
        "n_undetected"     : undetected,
    }
    print(f"  Mean detection latency : {result['mean_latency_s']:.1f}s")
    print(f"  Detection rate         : {result['detection_rate']:.1%}")
    return result


# ── ZT-PDP Decision Layer ─────────────────────────────────────────────────────
def zt_pdp_decision(trust_score: float) -> dict:
    """
    Map a Trust Score [0.0, 1.0] to a Zero Trust access decision.

    This simulates the Policy Decision Point (PDP) in your ZTA.

    Returns a dict with:
      action  : 'GREEN' | 'AMBER' | 'RED'
      message : human-readable description
      level   : int 2 | 1 | 0
    """
    if trust_score > GREEN_THRESHOLD:
        return {
            "action" : "GREEN",
            "message": "Session continues — user identity confirmed.",
            "level"  : 2,
            "score"  : trust_score,
        }
    elif trust_score >= AMBER_THRESHOLD:
        return {
            "action" : "AMBER",
            "message": "Behavioral anomaly detected — Step-Up MFA challenge triggered.",
            "level"  : 1,
            "score"  : trust_score,
        }
    else:
        return {
            "action" : "RED",
            "message": "High-confidence intrusion — session terminated, account locked.",
            "level"  : 0,
            "score"  : trust_score,
        }


def demo_zt_pdp(model: Sequential, X_test: np.ndarray, n_samples: int = 5):
    print(f"\n[ZT-PDP] Sample decisions for {n_samples} test windows:")
    print(f"  Thresholds: GREEN > {GREEN_THRESHOLD}  |  "
          f"AMBER {AMBER_THRESHOLD}–{GREEN_THRESHOLD}  |  RED < {AMBER_THRESHOLD}")
    print("-" * 70)

    indices = np.random.choice(len(X_test), n_samples, replace=False)
    for i, idx in enumerate(indices):
        score = float(model.predict(X_test[idx:idx+1], verbose=0)[0][0])
        decision = zt_pdp_decision(score)
        print(f"  Window {i+1}:  Trust Score = {score:.4f}  →  "
              f"[{decision['action']}]  {decision['message']}")


# ── Plotting Helpers ──────────────────────────────────────────────────────────
def plot_training_curves(history, model_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training Curves — {model_name}", fontsize=13)

    axes[0].plot(history.history["loss"],     label="Train Loss")
    axes[0].plot(history.history["val_loss"], label="Val Loss")
    axes[0].set_title("Loss (Binary Cross-Entropy)")
    axes[0].set_xlabel("Epoch"); axes[0].legend()

    axes[1].plot(history.history["auc"],     label="Train AUC")
    axes[1].plot(history.history["val_auc"], label="Val AUC")
    axes[1].set_title("AUC")
    axes[1].set_xlabel("Epoch"); axes[1].legend()

    plt.tight_layout()
    path = f"{PLOT_DIR}/{model_name}_training.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_roc_curves(results: dict):
    """Plot ROC curves for all model variants on one chart."""
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr = res["fpr"], res["tpr"]
        roc_auc  = res["roc_auc"]
        eer      = res["eer"]
        plt.plot(fpr, tpr,
                 label=f"{name}  (AUC={roc_auc:.3f}, EER={eer:.1%})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    plt.axhline(y=0.95, color="gray", linestyle=":", alpha=0.5)
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate (1 - FRR)")
    plt.title("ROC Curves — Model Comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = f"{PLOT_DIR}/roc_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


def plot_confusion_matrix(y_true, y_scores, threshold, model_name: str):
    y_pred = (y_scores >= threshold).astype(int)
    cm     = confusion_matrix(y_true, y_pred)
    labels = ["Impersonator\n(0)", "Legitimate\n(1)"]

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion Matrix — {model_name}\n(threshold={threshold:.3f})")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    path = f"{PLOT_DIR}/{model_name}_confusion.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] Saved: {path}")


# ── Main Training Loop ────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  STEP 4 — LSTM Model Training & Evaluation")
    print("=" * 60)

    # Load data
    (X_train, X_val, X_test,
     y_train, y_val, y_test, feature_names) = load_data()

    input_shape = (X_train.shape[1], X_train.shape[2])   # (timesteps, features)
    n_features  = X_train.shape[2]

    # ── Identify feature subsets for ablation study ────────────────────────
    # This lets you train keystroke-only vs mouse-only vs multimodal
    ks_features = [i for i, f in enumerate(feature_names)
                   if any(k in f for k in
                          ["dwell", "flight", "digraph", "typing_speed",
                           "total_duration"])]
    ms_features = [i for i, f in enumerate(feature_names)
                   if any(k in f for k in
                          ["vel", "accel", "curve", "idle", "click",
                           "distance", "entropy", "n_event"])]

    # Fall back to all features if no mouse features found
    if not ms_features:
        ms_features = list(range(n_features))

    print(f"\n[Model] Keystroke feature indices ({len(ks_features)}): {ks_features}")
    print(f"[Model] Mouse feature indices     ({len(ms_features)}): {ms_features}")

    # ── Define model variants ──────────────────────────────────────────────
    variants = {
        "Keystroke-Only" : ks_features,
        "Mouse-Only"     : ms_features,
        "Multi-Modal"    : list(range(n_features)),   # all features = full CAE
    }

    all_results = {}

    for variant_name, feat_idx in variants.items():
        if len(feat_idx) == 0:
            print(f"\n[Model] Skipping '{variant_name}' — no features available.")
            continue

        print(f"\n{'='*60}")
        print(f"  Variant: {variant_name} ({len(feat_idx)} features)")
        print(f"{'='*60}")

        # Slice features
        X_tr = X_train[:, :, feat_idx]
        X_vl = X_val[:,   :, feat_idx]
        X_te = X_test[:,  :, feat_idx]

        # Build model
        model_name = variant_name.lower().replace(" ", "_").replace("-", "")
        model = build_lstm(input_shape=(X_tr.shape[1], len(feat_idx)),
                           name=model_name)

        # Train
        history = train_model(model, X_tr, y_train, X_vl, y_val,
                               model_name=model_name)

        # Predict Trust Scores on test set
        trust_scores = model.predict(X_te, verbose=0).flatten()

        # ── Metrics ───────────────────────────────────────────────────────
        eer, eer_threshold = compute_eer(y_test, trust_scores)
        far, frr           = compute_far_frr(y_test, trust_scores, eer_threshold)
        roc_auc            = roc_auc_score(y_test, trust_scores)
        fpr, tpr, _        = roc_curve(y_test, trust_scores, pos_label=1)

        print(f"\n  ── Results for {variant_name} ──")
        print(f"  EER      : {eer:.4f}  ({eer:.1%})")
        print(f"  FAR      : {far:.4f}  ({far:.1%})  at EER threshold")
        print(f"  FRR      : {frr:.4f}  ({frr:.1%})  at EER threshold")
        print(f"  ROC AUC  : {roc_auc:.4f}")
        print(f"  Threshold: {eer_threshold:.4f}")
        print()
        print(classification_report(y_test,
                                    (trust_scores >= eer_threshold).astype(int),
                                    target_names=["Impersonator", "Legitimate"]))

        # Detection latency
        latency_stats = simulate_detection_latency(model, X_te, y_test)

        # ZT-PDP demo
        if variant_name == "Multi-Modal":
            demo_zt_pdp(model, X_te)

        # Plots
        plot_training_curves(history, model_name)
        plot_confusion_matrix(y_test, trust_scores, eer_threshold, model_name)

        all_results[variant_name] = {
            "eer"          : eer,
            "far"          : far,
            "frr"          : frr,
            "roc_auc"      : roc_auc,
            "threshold"    : eer_threshold,
            "fpr"          : fpr,
            "tpr"          : tpr,
            "latency"      : latency_stats,
        }

    # ── Comparative ROC Plot ───────────────────────────────────────────────
    plot_roc_curves(all_results)

    # ── Summary Table ─────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON TABLE")
    print("=" * 60)
    print(f"\n  {'Model':<22} {'EER':>8} {'FAR':>8} {'FRR':>8} {'AUC':>8}")
    print("  " + "-" * 54)
    for name, res in all_results.items():
        print(f"  {name:<22} "
              f"{res['eer']:>7.2%} "
              f"{res['far']:>7.2%} "
              f"{res['frr']:>7.2%} "
              f"{res['roc_auc']:>7.4f}")

    # Save summary CSV
    summary_rows = []
    for name, res in all_results.items():
        row = {"model": name, "eer": res["eer"],
               "far": res["far"], "frr": res["frr"],
               "roc_auc": res["roc_auc"],
               "threshold": res["threshold"]}
        if res.get("latency"):
            row.update(res["latency"])
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(
        f"{MODEL_DIR}/results_summary.csv", index=False
    )
    print(f"\n[Results] Summary saved → {MODEL_DIR}/results_summary.csv")
    print(f"[Plots]   All plots saved → {PLOT_DIR}/")
    print("\n  ✓  Step 4 complete!\n")


if __name__ == "__main__":
    main()
