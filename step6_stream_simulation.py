"""
STEP 6 - Stream-level mid-session substitution simulation

Purpose: evaluate the trained models as genuine stream-level (Type B)
detectors. Each simulated session is:

    [ N legitimate windows ] -> SWITCH -> [ M impostor windows ]

The raw trust score is passed through E causal smoothing methods and an
alarm is raised when the smoothed score drops below a threshold.

Reported per (model, smoother, threshold):
  - detection delay (seconds, after the switch)
  - pre-switch false-alarm rate (per session, per window, per hour)
  - missed-detection rate (no alarm within M post-switch windows)

Inputs : data/processed/{X_test,y_test}.npy, feature_names.txt
         (optional) data/processed/subj_test.npy  -> per-subject sessions
         models/*_best.h5, models/random_forest.pkl, models/xgboost.pkl
         (optional) models/results_summary.csv    -> EER thresholds
Outputs: models/stream_results.csv
         models/stream_sweep.csv
         plots/stream_tradeoff_<model>.png
         plots/stream_trace_<model>.png

Usage:
    python step6_stream_simulation.py --selftest
    python step6_stream_simulation.py --trials 1000 --n-pre 20 --n-post 20
"""

from __future__ import annotations

import os
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from pathlib import Path

warnings.filterwarnings("ignore")

DATA_DIR = "data/processed"
MODEL_DIR = "models"
PLOT_DIR = "plots"

GREEN_THRESHOLD = 0.80   # below this -> Amber (step-up MFA)
RED_THRESHOLD = 0.50     # below this -> Red (terminate)

# (label, method, parameter)
SMOOTHERS = [
    ("Raw",       "raw",     None),
    ("SMA-3",     "sma",     3),
    ("SMA-5",     "sma",     5),
    ("EMA-0.3",   "ema",     0.3),
    ("Median-3",  "median",  3),
    ("Persist-2", "persist", 2),   # alarm only if last 2 raw scores are both below threshold
]

LSTM_FILES = {
    "Keystroke-Only": "keystrokeonly",
    "Mouse-Only": "mouseonly",
    "Multi-Modal": "multimodal",
}
CLASSICAL_FILES = {
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl",
}

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


# ----------------------------------------------------------------------------
# Data + models
# ----------------------------------------------------------------------------
def load_test_data():
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    with open(f"{DATA_DIR}/feature_names.txt") as f:
        feature_names = [l.strip() for l in f.readlines()]

    subj_path = Path(f"{DATA_DIR}/subj_test.npy")
    subj_test = np.load(subj_path, allow_pickle=True) if subj_path.exists() else None
    if subj_test is None:
        print("[Step6] subj_test.npy not found -> sessions drawn from a GLOBAL pool "
              "(see patch for step3 to enable per-subject sessions)")
    else:
        print(f"[Step6] per-subject sessions enabled ({len(np.unique(subj_test))} subjects)")

    print(f"[Step6] X_test {X_test.shape}  legit={int((y_test==1).sum())}  "
          f"impostor={int((y_test==0).sum())}")
    return X_test, y_test, subj_test, feature_names


def get_modality_indices(feature_names):
    n = len(feature_names)
    ms_idx = [i for i, f in enumerate(feature_names) if f.startswith("mouse_")]
    ks_idx = [i for i in range(n) if i not in set(ms_idx)]
    return {"Keystroke-Only": ks_idx, "Mouse-Only": ms_idx, "Multi-Modal": list(range(n))}


def aggregate_windows(X):
    # identical ordering to step5: mean, std, min, max
    return np.concatenate([X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1)], axis=1)


def score_all_windows(X_test, feature_names):
    """Score every test window once per model. Streams then just index into these."""
    all_scores = {}
    modality = get_modality_indices(feature_names)

    try:
        import tensorflow as tf
        have_tf = True
    except ImportError:
        have_tf = False
        print("[Step6] tensorflow not available, skipping LSTM models")

    if have_tf:
        for name, key in LSTM_FILES.items():
            path = f"{MODEL_DIR}/{key}_best.h5"
            if not Path(path).exists():
                print(f"[Step6] missing {path}, skipping {name}")
                continue
            model = tf.keras.models.load_model(path, compile=False)
            idx = modality[name]
            all_scores[name] = model.predict(X_test[:, :, idx], batch_size=256, verbose=0).flatten()
            print(f"[Step6] scored with {name}")

    X_agg = None
    for name, fname in CLASSICAL_FILES.items():
        path = f"{MODEL_DIR}/{fname}"
        if not Path(path).exists():
            print(f"[Step6] missing {path}, skipping {name}")
            continue
        if X_agg is None:
            X_agg = aggregate_windows(X_test)
        all_scores[name] = joblib.load(path).predict_proba(X_agg)[:, 1]
        print(f"[Step6] scored with {name}")

    return all_scores


def load_eer_thresholds():
    p = Path(f"{MODEL_DIR}/results_summary.csv")
    if not p.exists():
        return {}
    df = pd.read_csv(p)
    if "threshold" not in df.columns:
        return {}
    return dict(zip(df["model"], df["threshold"]))


# ----------------------------------------------------------------------------
# Stream construction
# ----------------------------------------------------------------------------
def build_streams(y_test, subj_test, n_trials, n_pre, n_post, rng):
    """
    Returns index array (n_trials, n_pre + n_post) into the test set.
    First n_pre indices are legitimate windows, the rest impostor windows.
    With subject ids, both come from the same subject (the impostor-labelled
    windows are scored against that subject's baseline).
    """
    legit_all = np.where(y_test == 1)[0]
    imp_all = np.where(y_test == 0)[0]
    streams = np.empty((n_trials, n_pre + n_post), dtype=np.int64)

    if subj_test is None:
        streams[:, :n_pre] = rng.choice(legit_all, size=(n_trials, n_pre), replace=True)
        streams[:, n_pre:] = rng.choice(imp_all, size=(n_trials, n_post), replace=True)
        return streams

    subjects = np.unique(subj_test)
    pools = {}
    for s in subjects:
        l = np.where((subj_test == s) & (y_test == 1))[0]
        i = np.where((subj_test == s) & (y_test == 0))[0]
        if len(l) > 0 and len(i) > 0:
            pools[s] = (l, i)
    keys = list(pools.keys())
    for t in range(n_trials):
        l, i = pools[keys[rng.integers(len(keys))]]
        streams[t, :n_pre] = rng.choice(l, size=n_pre, replace=True)
        streams[t, n_pre:] = rng.choice(i, size=n_post, replace=True)
    return streams


# ----------------------------------------------------------------------------
# Smoothing (strictly causal: output at t uses only scores <= t)
# ----------------------------------------------------------------------------
def causal_smooth(S, method, param):
    if method == "raw":
        return S.copy()

    T, L = S.shape
    out = np.empty_like(S, dtype=np.float64)

    if method == "ema":
        out[:, 0] = S[:, 0]
        for t in range(1, L):
            out[:, t] = param * S[:, t] + (1.0 - param) * out[:, t - 1]
        return out

    k = int(param)
    for t in range(L):
        w = S[:, max(0, t - k + 1): t + 1]
        if method == "sma":
            out[:, t] = w.mean(axis=1)
        elif method == "median":
            out[:, t] = np.median(w, axis=1)
        elif method == "persist":
            out[:, t] = w.max(axis=1)     # < thr  <=>  all of last k raw scores < thr
        else:
            raise ValueError(f"unknown smoothing method: {method}")
    return out


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def evaluate_streams(S_smooth, n_pre, thr, window_seconds):
    n_trials = S_smooth.shape[0]
    below = S_smooth < thr
    pre, post = below[:, :n_pre], below[:, n_pre:]

    pre_alarm_session = pre.any(axis=1)
    pre_alarm_window = pre.mean()

    detected = post.any(axis=1)
    first = post.argmax(axis=1)                     # index of first alarm after switch
    delays = (first[detected] + 1) * window_seconds
    clean = detected & ~pre_alarm_session
    delays_clean = (first[clean] + 1) * window_seconds

    def ci95(x):
        return 1.96 * np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan

    return {
        "pre_fa_session_rate": float(pre_alarm_session.mean()),
        "pre_fa_window_rate": float(pre_alarm_window),
        "pre_fa_per_hour": float(pre_alarm_window * 3600.0 / window_seconds),
        "missed_rate": float(1.0 - detected.mean()),
        "mean_delay_s": float(delays.mean()) if len(delays) else np.nan,
        "median_delay_s": float(np.median(delays)) if len(delays) else np.nan,
        "p95_delay_s": float(np.percentile(delays, 95)) if len(delays) else np.nan,
        "delay_ci95_s": float(ci95(delays)) if len(delays) else np.nan,
        "mean_delay_clean_s": float(delays_clean.mean()) if len(delays_clean) else np.nan,
        "n_trials": int(n_trials),
    }


# ----------------------------------------------------------------------------
# Plots
# ----------------------------------------------------------------------------
def plot_tradeoff(sweep_df, model_name):
    d = sweep_df[sweep_df["model"] == model_name]
    plt.figure(figsize=(8, 5.5))
    for sm, g in d.groupby("smoother", sort=False):
        g = g.sort_values("pre_fa_per_hour")
        plt.plot(g["pre_fa_per_hour"], g["mean_delay_s"], marker="o", ms=3, label=sm)
    plt.xlabel("pre-switch false alarms per hour (legitimate user)")
    plt.ylabel("mean detection delay after switch (s)")
    plt.title(f"Delay vs false-alarm trade-off - {model_name}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    path = f"{PLOT_DIR}/stream_tradeoff_{model_name.lower().replace(' ', '_').replace('-', '')}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] saved {path}")


def plot_trace(S_raw_row, n_pre, model_name, thr, window_seconds):
    plt.figure(figsize=(9, 4.5))
    t = np.arange(1, len(S_raw_row) + 1)
    plt.plot(t, S_raw_row, color="lightgray", marker="o", ms=3, label="raw")
    for label, method, param in [s for s in SMOOTHERS if s[0] in ("SMA-3", "EMA-0.3", "Persist-2")]:
        plt.plot(t, causal_smooth(S_raw_row[None, :], method, param)[0], label=label)
    plt.axvline(n_pre + 0.5, color="red", ls="--", label="substitution")
    plt.axhline(thr, color="k", ls=":", label=f"threshold {thr:.2f}")
    plt.xlabel(f"window index (1 window = {window_seconds}s)")
    plt.ylabel("trust score")
    plt.title(f"Example session trace - {model_name}")
    plt.legend(loc="lower left", fontsize=8)
    plt.tight_layout()
    path = f"{PLOT_DIR}/stream_trace_{model_name.lower().replace(' ', '_').replace('-', '')}.png"
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[Plot] saved {path}")


# ----------------------------------------------------------------------------
# Self-test: oracle classifier with analytically known delays
# ----------------------------------------------------------------------------
def selftest():
    print("[Step6] running self-test (oracle scores: 1.0 pre-switch, 0.0 post-switch, thr=0.75)")
    n_pre, n_post, ws = 20, 20, 30
    S = np.concatenate([np.ones((5, n_pre)), np.zeros((5, n_post))], axis=1)
    expected = {"Raw": 1, "SMA-3": 1, "SMA-5": 2, "EMA-0.3": 1, "Median-3": 2, "Persist-2": 2}

    for label, method, param in SMOOTHERS:
        m = evaluate_streams(causal_smooth(S, method, param), n_pre, 0.75, ws)
        assert m["pre_fa_session_rate"] == 0.0, f"{label}: false alarm on oracle stream"
        assert m["missed_rate"] == 0.0, f"{label}: missed detection on oracle stream"
        assert m["mean_delay_s"] == expected[label] * ws, \
            f"{label}: delay {m['mean_delay_s']} != {expected[label] * ws}"
        print(f"  ok  {label:<10} delay={m['mean_delay_s']:.0f}s")

    # constant low score: every window is below threshold -> pre-switch FA, delay of 1 window
    S_low = np.full((5, n_pre + n_post), 0.4)
    m = evaluate_streams(causal_smooth(S_low, "sma", 3), n_pre, 0.75, ws)
    assert m["pre_fa_session_rate"] == 1.0 and m["mean_delay_s"] == ws
    print("  ok  constant-low-score stream")

    # causality: changing future scores must not change past smoothed values
    rng = np.random.default_rng(0)
    A = rng.random((4, 30))
    B = A.copy()
    B[:, 15:] = rng.random((4, 15))
    for _, method, param in SMOOTHERS:
        assert np.allclose(causal_smooth(A, method, param)[:, :15],
                           causal_smooth(B, method, param)[:, :15]), f"{method} is not causal"
    print("  ok  causality")
    print("[Step6] self-test passed")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=1000)
    ap.add_argument("--n-pre", type=int, default=20, help="legitimate windows before the switch")
    ap.add_argument("--n-post", type=int, default=20, help="impostor windows after the switch")
    ap.add_argument("--window-seconds", type=int, default=30)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    print("=" * 60)
    print("  STEP 6 - Stream-level substitution simulation")
    print("=" * 60)

    X_test, y_test, subj_test, feature_names = load_test_data()
    scores = score_all_windows(X_test, feature_names)
    if not scores:
        raise SystemExit("no models could be loaded, run step4/step5 first")
    eer_thr = load_eer_thresholds()

    rng = np.random.default_rng(args.seed)
    # one shared set of sessions for every model/smoother -> paired comparison
    streams = build_streams(y_test, subj_test, args.trials, args.n_pre, args.n_post, rng)
    print(f"[Step6] {args.trials} sessions of {args.n_pre} legit + {args.n_post} impostor windows "
          f"({args.n_pre * args.window_seconds}s + {args.n_post * args.window_seconds}s)")

    sweep_thresholds = np.round(np.arange(0.30, 0.96, 0.05), 2)
    main_rows, sweep_rows = [], []

    for model_name, s_all in scores.items():
        S_raw = s_all[streams]                         # (trials, n_pre + n_post)

        op_points = {"GREEN": GREEN_THRESHOLD, "RED": RED_THRESHOLD}
        if model_name in eer_thr:
            op_points["EER"] = float(eer_thr[model_name])

        for label, method, param in SMOOTHERS:
            S_sm = causal_smooth(S_raw, method, param)

            for thr_name, thr in op_points.items():
                r = evaluate_streams(S_sm, args.n_pre, thr, args.window_seconds)
                main_rows.append({"model": model_name, "smoother": label,
                                  "threshold_name": thr_name, "threshold": thr, **r})

            for thr in sweep_thresholds:
                r = evaluate_streams(S_sm, args.n_pre, float(thr), args.window_seconds)
                sweep_rows.append({"model": model_name, "smoother": label,
                                   "threshold": float(thr), **r})

        plot_trace(S_raw[0], args.n_pre, model_name, GREEN_THRESHOLD, args.window_seconds)

    main_df = pd.DataFrame(main_rows)
    sweep_df = pd.DataFrame(sweep_rows)
    main_df.to_csv(f"{MODEL_DIR}/stream_results.csv", index=False)
    sweep_df.to_csv(f"{MODEL_DIR}/stream_sweep.csv", index=False)
    print(f"[Step6] saved {MODEL_DIR}/stream_results.csv and stream_sweep.csv")

    for model_name in scores:
        plot_tradeoff(sweep_df, model_name)

    cols = ["model", "smoother", "mean_delay_s", "median_delay_s", "p95_delay_s",
            "pre_fa_session_rate", "pre_fa_per_hour", "missed_rate"]
    for thr_name in ["GREEN", "RED", "EER"]:
        sub = main_df[main_df["threshold_name"] == thr_name]
        if sub.empty:
            continue
        print(f"\n--- operating point: {thr_name} ---")
        print(sub[cols].round(3).to_string(index=False))

    print("\n  Step 6 complete\n")


if __name__ == "__main__":
    main()
