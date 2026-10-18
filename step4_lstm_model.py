"""
Step 4 - train and evaluate the LSTM trust-score model

Reads data/processed/{X,y}_{train,val,test}.npy and feature_names.txt.

Builds three variants (keystroke-only, mouse-only, multi-modal), trains
each with early stopping / LR scheduling / class balancing, evaluates
EER/FAR/FRR/detection latency, and dumps plots + a results csv.

pip install tensorflow scikit-learn matplotlib seaborn

macOS note: TensorFlow is imported FIRST (before numpy/pandas/sklearn/
matplotlib) and runs on CPU by default. Importing it after the other
scientific libraries, or using the Metal GPU plugin with LSTMs, can
cause "zsh: segmentation fault". Set STEP4_USE_GPU=1 to opt back in.
"""

from __future__ import annotations

import os

# These must be set before TensorFlow is imported.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")   # tolerate duplicate OpenMP runtimes

import tensorflow as tf   # keep this ahead of numpy/pandas/sklearn/matplotlib

if os.environ.get("STEP4_USE_GPU", "0") != "1":
    try:
        tf.config.set_visible_devices([], "GPU")
        print("[Step4] running on CPU (set STEP4_USE_GPU=1 to use GPU)")
    except Exception as e:
        print(f"[Step4] could not disable GPU: {e}")

import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")                 # no GUI backend, plots are only saved to disk
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (roc_curve, confusion_matrix,
                              classification_report, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

warnings.filterwarnings("ignore")

tf.keras.utils.set_random_seed(42)    # seeds python, numpy and tensorflow together
np.random.seed(42)

DATA_DIR = "data/processed"
MODEL_DIR = "models"
PLOT_DIR = "plots"

EPOCHS = 100
BATCH_SIZE = 64
LR = 0.001

LATENCY_TRIALS = 200
LATENCY_MAX_WINDOWS = 20  # how many windows we let through before giving up

# ZT-PDP thresholds
GREEN_THRESHOLD = 0.80   # score > 0.8, session continues
AMBER_THRESHOLD = 0.50   # 0.5-0.8, step-up MFA
# below 0.5 -> terminate session

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def load_data():
    print("loading preprocessed data...")
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    X_val = np.load(f"{DATA_DIR}/X_val.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    y_val = np.load(f"{DATA_DIR}/y_val.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")

    with open(f"{DATA_DIR}/feature_names.txt") as f:
        feature_names = [l.strip() for l in f.readlines()]

    print(f"X_train {X_train.shape}, X_val {X_val.shape}, X_test {X_test.shape}")
    print(f"test class balance: {(y_test==1).sum()} legit / {(y_test==0).sum()} impostor")
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names


def get_modality_indices(feature_names):
    """
    Split feature indices into keystroke-only / mouse-only / all.
    Mainly relies on the "mouse_" prefix that step3 writes, with a
    fuzzy fallback in case an older step3 output doesn't have it.
    """
    n_features = len(feature_names)
    ms_idx = [i for i, f in enumerate(feature_names) if f.startswith("mouse_")]

    if not ms_idx:
        print("no 'mouse_' prefix found, falling back to keyword matching")
        mouse_keywords = ["vel", "accel", "curve", "idle", "click", "distance", "entropy", "n_event"]
        ms_idx = [i for i, f in enumerate(feature_names) if any(k in f for k in mouse_keywords)]

    ks_idx = [i for i in range(n_features) if i not in set(ms_idx)]

    return {
        "Keystroke-Only": ks_idx,
        "Mouse-Only": ms_idx,
        "Multi-Modal": list(range(n_features)),
    }


def build_lstm(input_shape, name="LSTM_CAE"):
    # 2 LSTM layers -> dense -> sigmoid trust score
    # output near 1 = legit, near 0 = anomaly
    model = Sequential(name=name)
    model.add(Input(shape=input_shape, name="input"))

    model.add(LSTM(128, return_sequences=True, name="lstm_1"))
    model.add(Dropout(0.3, name="drop_1"))

    model.add(LSTM(64, return_sequences=False, name="lstm_2"))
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


def train_model(model, X_train, y_train, X_val, y_val, model_name="model"):
    # legit/impostor split is roughly 70/30, so balance the classes
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"class weights: {class_weight_dict}")

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=f"{MODEL_DIR}/{model_name}_best.h5",
                         monitor="val_auc", mode="max", save_best_only=True, verbose=0),
    ]

    print(f"training '{model_name}' (epochs={EPOCHS}, batch={BATCH_SIZE})")
    model.summary()

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1
    )
    return history


def compute_eer(y_true, y_scores):
    # threshold where FAR == FRR, lower is better (target < 5% for this project)
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1.0 - tpr

    eer_idx = np.argmin(np.abs(fpr - fnr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2.0
    threshold = thresholds[eer_idx]
    return float(eer), float(threshold)


def compute_far_frr(y_true, y_scores, threshold):
    y_pred = (y_scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    return float(far), float(frr)


def simulate_detection_latency(model, X_test, y_test, window_seconds=30,
                                n_trials=LATENCY_TRIALS, max_windows=LATENCY_MAX_WINDOWS):
    """
    Simulate a session hijack by feeding a sequence of different
    impostor windows and see how many pass before the trust score
    drops below GREEN_THRESHOLD. (An earlier version of this rescored
    the same static window repeatedly which is deterministic and not
    a real latency signal - this samples a fresh window each step.)
    """
    print("simulating detection latency...")

    imposter_idx = np.where(y_test == 0)[0]
    if len(imposter_idx) == 0:
        print("no impostor windows in test set, skipping")
        return {}

    trials = min(n_trials, len(imposter_idx))
    rng = np.random.default_rng(42)

    sampled_idx = rng.choice(imposter_idx, size=(trials, max_windows), replace=True)
    X_batch = X_test[sampled_idx.reshape(-1)]

    scores = model.predict(X_batch, batch_size=256, verbose=0).flatten()
    scores = scores.reshape(trials, max_windows)

    latencies = []
    undetected = 0
    for t in range(trials):
        below = np.where(scores[t] < GREEN_THRESHOLD)[0]
        if len(below) > 0:
            w = int(below[0]) + 1
            latencies.append(w * window_seconds)
        else:
            undetected += 1

    result = {
        "mean_latency_s": float(np.mean(latencies)) if latencies else None,
        "median_latency_s": float(np.median(latencies)) if latencies else None,
        "min_latency_s": float(np.min(latencies)) if latencies else None,
        "max_latency_s": float(np.max(latencies)) if latencies else None,
        "detection_rate": len(latencies) / trials,
        "n_undetected": undetected,
    }

    if latencies:
        print(f"mean latency: {result['mean_latency_s']:.1f}s")
    else:
        print("model never dropped below GREEN_THRESHOLD in any trial")
    print(f"detection rate: {result['detection_rate']:.1%}")
    return result


def zt_pdp_decision(trust_score):
    if trust_score > GREEN_THRESHOLD:
        return {"action": "GREEN", "level": 2, "score": trust_score,
                "message": "session continues, identity confirmed"}
    elif trust_score >= AMBER_THRESHOLD:
        return {"action": "AMBER", "level": 1, "score": trust_score,
                "message": "anomaly detected, step-up MFA triggered"}
    else:
        return {"action": "RED", "level": 0, "score": trust_score,
                "message": "high-confidence intrusion, session terminated"}


def demo_zt_pdp(model, X_test, n_samples=5):
    print(f"\nsample ZT-PDP decisions ({n_samples} windows):")
    print(f"thresholds: green > {GREEN_THRESHOLD}, amber {AMBER_THRESHOLD}-{GREEN_THRESHOLD}, red < {AMBER_THRESHOLD}")

    indices = np.random.choice(len(X_test), n_samples, replace=False)
    scores = model.predict(X_test[indices], verbose=0).flatten()
    for i, score in enumerate(scores):
        decision = zt_pdp_decision(float(score))
        print(f"  window {i+1}: score={score:.4f} -> [{decision['action']}] {decision['message']}")


def plot_training_curves(history, model_name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"Training curves - {model_name}")

    axes[0].plot(history.history["loss"], label="train loss")
    axes[0].plot(history.history["val_loss"], label="val loss")
    axes[0].set_title("loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(history.history["auc"], label="train auc")
    axes[1].plot(history.history["val_auc"], label="val auc")
    axes[1].set_title("auc")
    axes[1].set_xlabel("epoch")
    axes[1].legend()

    plt.tight_layout()
    path = f"{PLOT_DIR}/{model_name}_training.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def plot_roc_curves(results):
    plt.figure(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr = res["fpr"], res["tpr"]
        plt.plot(fpr, tpr, label=f"{name} (AUC={res['roc_auc']:.3f}, EER={res['eer']:.1%})")

    plt.plot([0, 1], [0, 1], "k--", alpha=0.4, label="random")
    plt.xlabel("FAR")
    plt.ylabel("1 - FRR")
    plt.title("ROC comparison")
    plt.legend(loc="lower right")
    plt.tight_layout()
    path = f"{PLOT_DIR}/roc_comparison.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def plot_confusion_matrix(y_true, y_scores, threshold, model_name):
    y_pred = (y_scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    labels = ["Impersonator\n(0)", "Legitimate\n(1)"]

    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(f"Confusion matrix - {model_name}\nthreshold={threshold:.3f}")
    plt.ylabel("actual")
    plt.xlabel("predicted")
    plt.tight_layout()
    path = f"{PLOT_DIR}/{model_name}_confusion.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"saved {path}")


def main():
    print("Step 4: LSTM training and evaluation")
    print(f"tensorflow {tf.__version__}, numpy {np.__version__}")

    X_train, X_val, X_test, y_train, y_val, y_test, feature_names = load_data()
    modality_indices = get_modality_indices(feature_names)

    print(f"keystroke idx ({len(modality_indices['Keystroke-Only'])}): {modality_indices['Keystroke-Only']}")
    print(f"mouse idx ({len(modality_indices['Mouse-Only'])}): {modality_indices['Mouse-Only']}")

    n_features = X_train.shape[2]
    all_results = {}

    for variant_name, feat_idx in modality_indices.items():
        if len(feat_idx) == 0:
            print(f"skipping '{variant_name}', no features")
            continue

        if variant_name != "Multi-Modal" and len(feat_idx) == n_features:
            print(f"skipping '{variant_name}', subset equals full feature set")
            continue

        print(f"\n--- {variant_name} ({len(feat_idx)} features) ---")

        X_tr = np.ascontiguousarray(X_train[:, :, feat_idx], dtype=np.float32)
        X_vl = np.ascontiguousarray(X_val[:, :, feat_idx], dtype=np.float32)
        X_te = np.ascontiguousarray(X_test[:, :, feat_idx], dtype=np.float32)

        model_name = variant_name.lower().replace(" ", "_").replace("-", "")
        model = build_lstm(input_shape=(X_tr.shape[1], len(feat_idx)), name=model_name)

        history = train_model(model, X_tr, y_train, X_vl, y_val, model_name=model_name)

        trust_scores = model.predict(X_te, verbose=0).flatten()

        eer, eer_threshold = compute_eer(y_test, trust_scores)
        far, frr = compute_far_frr(y_test, trust_scores, eer_threshold)
        roc_auc = roc_auc_score(y_test, trust_scores)
        fpr, tpr, _ = roc_curve(y_test, trust_scores, pos_label=1)

        print(f"\n{variant_name} results:")
        print(f"EER: {eer:.4f} ({eer:.1%})")
        print(f"FAR: {far:.4f}  FRR: {frr:.4f}  (at EER threshold)")
        print(f"ROC AUC: {roc_auc:.4f}")
        print(f"threshold: {eer_threshold:.4f}\n")
        print(classification_report(
            y_test, (trust_scores >= eer_threshold).astype(int),
            target_names=["Impersonator", "Legitimate"]
        ))

        latency_stats = simulate_detection_latency(model, X_te, y_test)

        if variant_name == "Multi-Modal":
            demo_zt_pdp(model, X_te)

        plot_training_curves(history, model_name)
        plot_confusion_matrix(y_test, trust_scores, eer_threshold, model_name)

        all_results[variant_name] = {
            "eer": eer, "far": far, "frr": frr, "roc_auc": roc_auc,
            "threshold": eer_threshold, "fpr": fpr, "tpr": tpr,
            "latency": latency_stats,
        }

    plot_roc_curves(all_results)

    print("\nfinal comparison:")
    print(f"{'model':<22}{'eer':>8}{'far':>8}{'frr':>8}{'auc':>8}")
    for name, res in all_results.items():
        print(f"{name:<22}{res['eer']:>7.2%} {res['far']:>7.2%} {res['frr']:>7.2%} {res['roc_auc']:>7.4f}")

    summary_rows = []
    for name, res in all_results.items():
        row = {"model": name, "eer": res["eer"], "far": res["far"],
               "frr": res["frr"], "roc_auc": res["roc_auc"], "threshold": res["threshold"]}
        if res.get("latency"):
            row.update(res["latency"])
        summary_rows.append(row)

    pd.DataFrame(summary_rows).to_csv(f"{MODEL_DIR}/results_summary.csv", index=False)
    print(f"\nsaved -> {MODEL_DIR}/results_summary.csv")
    print(f"plots -> {PLOT_DIR}/")
    print("Step 4 complete")


if __name__ == "__main__":
    main()
