"""
Step 3 - full preprocessing pipeline (multi-modal, synthetic subject pairing)
plus baseline deviation features and leakage-safe mouse fusion.

Inputs: data/cmu_features.csv, data/mouse_features.csv

Note on the mouse fusion approach - an earlier version of this attached
mouse features by keying directly off the label (e.g. "if legit, use the
subject's averaged genuine mouse fingerprint"). That's leaky for two
reasons: the averaged fingerprint is basically a noise-free readout of
the label itself, and the same fixed vector would show up in both train
and test for a given user. This version instead:
  - splits raw mouse windows (not averages) into disjoint train/val/test
    pools per (user, label) before anything gets attached
  - assigns each keystroke window to a split first, then samples a real
    mouse window from that split's matching pool

Known limitations:
  1. CMU and KMT don't share real subjects - pairing is synthetic
  2. Keystroke baselines are computed over each subject's full rep set,
     which includes rows that later land in val/test. A stricter
     enrollment/verification split would separate these out.
  3. Mouse features get tiled identically across all timesteps within a
     window (KMT windows are 30s aggregates, not per-rep), so the LSTM
     doesn't see real mouse temporal variation inside one window.

Extra outputs (for step 6):
  data/processed/subj_{train,val,test}.npy - owner subject id of each window
"""

import os
import random
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

CMU_FEATURES_PATH = "data/cmu_features.csv"
MOUSE_FEATURES_PATH = "data/mouse_features.csv"  # None to skip mouse entirely
OUTPUT_DIR = "data/processed"

WINDOW_SIZE = 5
STEP_SIZE = 1
IMPERSONATION_RATIO = 0.3

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
# test ratio is whatever's left, 0.15

MOUSE_FEATURE_COLS = [
    "vel_mean", "vel_std", "vel_max",
    "accel_mean", "accel_std",
    "curve_mean", "curve_std",
    "idle_mean", "idle_total",
    "click_count", "click_rate",
    "total_distance", "direction_entropy", "n_events",
]

RNG_SEED = 42
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_keystroke(path):
    df = pd.read_csv(path)
    print(f"keystroke features loaded: {df.shape}")
    return df


def load_mouse(path):
    if path is None or not Path(path).exists():
        print("no mouse features found, running keystroke-only")
        return None
    df = pd.read_csv(path)
    print(f"mouse features loaded: {df.shape}")
    print(f"label distribution: {df['session_id'].value_counts().to_dict()}")
    return df


def build_subject_mapping(ks_df, mouse_df):
    cmu_subjects = sorted(ks_df["subject"].unique())
    kmt_users = sorted(mouse_df["user_id"].unique())

    if len(kmt_users) == 0:
        raise ValueError("no KMT users in mouse data")

    mapping = {subject: kmt_users[i % len(kmt_users)] for i, subject in enumerate(cmu_subjects)}

    print(f"subject mapping: {len(cmu_subjects)} CMU subjects -> {len(kmt_users)} KMT users")
    if len(kmt_users) > len(cmu_subjects):
        print(f"  ({len(kmt_users) - len(cmu_subjects)} KMT users unused)")

    mapping_df = pd.DataFrame({
        "cmu_subject": list(mapping.keys()),
        "kmt_user": list(mapping.values()),
    })
    mapping_df.to_csv(f"{OUTPUT_DIR}/subject_mapping.csv", index=False)
    print(f"saved -> {OUTPUT_DIR}/subject_mapping.csv")

    return mapping


def build_subject_baselines(ks_df, ks_feature_cols):
    # each subject's average typing profile, used as an "enrollment
    # baseline" for deviation features (see limitation #2 up top)
    baselines = ks_df.groupby("subject")[ks_feature_cols].mean()
    print(f"baselines computed for {len(baselines)} subjects")
    return baselines


def build_mouse_split_pools(mouse_df, mouse_feature_cols, train_ratio, val_ratio, seed=RNG_SEED):
    """
    Split raw mouse windows into disjoint train/val/test pools per
    (user, label) so no individual recording ever ends up in more than
    one split. Also keeps a "__global__" fallback pool per split/label
    (built only from rows already assigned there) for users missing
    data for a given label in a given split.
    """
    rng = np.random.default_rng(seed)
    pools = {"train": {}, "val": {}, "test": {}}
    global_rows = {
        "train": {"genuine": [], "impostor": []},
        "val": {"genuine": [], "impostor": []},
        "test": {"genuine": [], "impostor": []},
    }

    for (user, label), grp in mouse_df.groupby(["user_id", "session_id"]):
        vals = grp[mouse_feature_cols].values.astype(np.float32)
        n = len(vals)
        if n == 0:
            continue

        idx = rng.permutation(n)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))

        train_idx = idx[:n_train]
        val_idx = idx[n_train:n_train + n_val]
        test_idx = idx[n_train + n_val:]

        pools["train"][(user, label)] = vals[train_idx]
        pools["val"][(user, label)] = vals[val_idx]
        pools["test"][(user, label)] = vals[test_idx]

        if label in ("genuine", "impostor"):
            if len(train_idx) > 0:
                global_rows["train"][label].append(vals[train_idx])
            if len(val_idx) > 0:
                global_rows["val"][label].append(vals[val_idx])
            if len(test_idx) > 0:
                global_rows["test"][label].append(vals[test_idx])

    for split in ("train", "val", "test"):
        for label in ("genuine", "impostor"):
            rows = global_rows[split][label]
            pools[split][("__global__", label)] = (
                np.concatenate(rows, axis=0) if rows
                else np.empty((0, len(mouse_feature_cols)), dtype=np.float32)
            )

    print("mouse pools built (disjoint per user+label across splits)")
    for split in ("train", "val", "test"):
        g_gen = len(pools[split][("__global__", "genuine")])
        g_imp = len(pools[split][("__global__", "impostor")])
        print(f"  {split}: global pool sizes genuine={g_gen} impostor={g_imp}")

    return pools


def sample_mouse_vector(pools, split, kmt_user, label, rng):
    key = (kmt_user, label)
    arr = pools[split].get(key)
    if arr is not None and len(arr) > 0:
        return arr[rng.integers(len(arr))]

    arr = pools[split][("__global__", label)]
    if len(arr) > 0:
        return arr[rng.integers(len(arr))]

    raise ValueError(f"no mouse data for split={split} label={label}, check coverage")


META_COLS = {"subject", "sessionIndex", "rep"}


def get_ks_feature_cols(df):
    return [c for c in df.columns if c not in META_COLS]


def create_windows(df, feature_cols, window_size=5, step_size=1):
    print(f"creating sliding windows (size={window_size}, step={step_size})")

    X_list = []
    sub_list = []

    for subject, grp in df.groupby("subject"):
        grp_vals = grp[feature_cols].values
        n = len(grp_vals)

        for start in range(0, n - window_size + 1, step_size):
            window = grp_vals[start:start + window_size]
            X_list.append(window)
            sub_list.append(subject)

    X = np.array(X_list, dtype=np.float32)
    print(f"windows: {X.shape[0]} of shape ({window_size}, {len(feature_cols)})")
    return X, sub_list


def create_labels_and_deviation(X_ks, subjects, ks_df, ks_feature_cols, ks_baselines,
                                 impersonation_ratio=0.30, window_size=5):
    """
    Swap a fraction of windows with another subject's real typing data
    to simulate impersonation, then compute each window's deviation from
    its expected owner's baseline. This part only uses each subject's
    own stats, not anything test-set specific, so it doesn't introduce
    leakage on its own.
    """
    print(f"generating labels (impersonation_ratio={impersonation_ratio:.0%})")

    n_windows = len(X_ks)
    y = np.ones(n_windows, dtype=np.int32)

    subj_data = {s: g[ks_feature_cols].values for s, g in ks_df.groupby("subject")}
    unique_subjects = list(subj_data.keys())

    n_impersonated = int(n_windows * impersonation_ratio)
    imposter_indices = set(random.sample(range(n_windows), n_impersonated))

    for idx in imposter_indices:
        original_subject = subjects[idx]
        candidates = [s for s in unique_subjects if s != original_subject]
        if not candidates:
            continue
        imposter_subject = random.choice(candidates)
        imp_data = subj_data[imposter_subject]

        if len(imp_data) >= window_size:
            start = random.randint(0, len(imp_data) - window_size)
            X_ks[idx] = imp_data[start:start + window_size]
        else:
            X_ks[idx] = np.resize(imp_data, (window_size, imp_data.shape[1]))

        y[idx] = 0

    print(f"labels: {np.sum(y == 1)} legit, {np.sum(y == 0)} impersonator")

    X_deviation = np.zeros_like(X_ks)
    for idx in range(n_windows):
        owner_baseline = ks_baselines.loc[subjects[idx]].values
        X_deviation[idx] = X_ks[idx] - owner_baseline

    mean_dev_legit = np.abs(X_deviation[y == 1]).mean()
    mean_dev_impostor = np.abs(X_deviation[y == 0]).mean()
    print(f"mean |deviation| legit={mean_dev_legit:.3f} impostor={mean_dev_impostor:.3f} "
          f"(impostor should be higher)")

    return X_ks, X_deviation, y


def stratified_split_with_subjects(X, y, subjects, train_ratio=0.70, val_ratio=0.15):
    print(f"splitting {train_ratio:.0%}/{val_ratio:.0%}/{1-train_ratio-val_ratio:.0%} (stratified)")

    subjects_arr = np.array(subjects, dtype=object)
    test_ratio = 1.0 - train_ratio - val_ratio

    (X_trainval, X_test, y_trainval, y_test,
     subj_trainval, subj_test) = train_test_split(
        X, y, subjects_arr, test_size=test_ratio, stratify=y, random_state=42
    )

    val_ratio_adj = val_ratio / (train_ratio + val_ratio)
    (X_train, X_val, y_train, y_val,
     subj_train, subj_val) = train_test_split(
        X_trainval, y_trainval, subj_trainval,
        test_size=val_ratio_adj, stratify=y_trainval, random_state=42
    )

    for name, xs, ys in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        pos = np.sum(ys == 1)
        neg = np.sum(ys == 0)
        print(f"  {name}: {len(xs)} windows (legit={pos}, impostor={neg}, ratio={neg/len(ys):.1%})")

    return {
        "train": (X_train, y_train, subj_train),
        "val": (X_val, y_val, subj_val),
        "test": (X_test, y_test, subj_test),
    }


def attach_mouse_to_split(X_ks_split, y_split, subjects_split, split_name,
                           subject_mapping, mouse_pools, window_size, rng):
    n_windows = len(X_ks_split)
    n_mouse_feats = len(MOUSE_FEATURE_COLS)
    X_mouse = np.zeros((n_windows, window_size, n_mouse_feats), dtype=np.float32)

    for i in range(n_windows):
        subject = subjects_split[i]
        kmt_user = subject_mapping.get(subject, "__global__")
        label_str = "genuine" if y_split[i] == 1 else "impostor"

        mouse_vec = sample_mouse_vector(mouse_pools, split_name, kmt_user, label_str, rng)
        X_mouse[i] = np.tile(mouse_vec, (window_size, 1))

    return X_mouse


def normalise(X_train, X_val, X_test, feature_cols):
    print("normalising (min-max, fit on train only)")

    F = X_train.shape[2]
    X_tr_flat = X_train.reshape(-1, F)
    X_vl_flat = X_val.reshape(-1, F)
    X_te_flat = X_test.reshape(-1, F)

    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(X_tr_flat)

    X_train_norm = scaler.transform(X_tr_flat).reshape(X_train.shape)
    X_val_norm = scaler.transform(X_vl_flat).reshape(X_val.shape)
    X_test_norm = scaler.transform(X_te_flat).reshape(X_test.shape)

    scaler_params = {
        "feature": feature_cols,
        "data_min": scaler.data_min_.tolist(),
        "data_max": scaler.data_max_.tolist(),
        "scale": scaler.scale_.tolist(),
    }

    print(f"train range: [{X_train_norm.min():.3f}, {X_train_norm.max():.3f}]")
    print(f"val range:   [{X_val_norm.min():.3f}, {X_val_norm.max():.3f}]")
    print(f"test range:  [{X_test_norm.min():.3f}, {X_test_norm.max():.3f}]")

    return X_train_norm, X_val_norm, X_test_norm, scaler_params


def save_outputs(X_train, X_val, X_test, y_train, y_val, y_test,
                  feature_cols, scaler_params, output_dir):
    np.save(f"{output_dir}/X_train.npy", X_train)
    np.save(f"{output_dir}/X_val.npy", X_val)
    np.save(f"{output_dir}/X_test.npy", X_test)
    np.save(f"{output_dir}/y_train.npy", y_train)
    np.save(f"{output_dir}/y_val.npy", y_val)
    np.save(f"{output_dir}/y_test.npy", y_test)

    with open(f"{output_dir}/feature_names.txt", "w") as f:
        f.write("\n".join(feature_cols))

    pd.DataFrame({
        "feature": scaler_params["feature"],
        "min": scaler_params["data_min"],
        "max": scaler_params["data_max"],
        "scale": scaler_params["scale"],
    }).to_csv(f"{output_dir}/scaler_params.csv", index=False)

    summary = {
        "split": ["train", "val", "test"],
        "n_windows": [len(y_train), len(y_val), len(y_test)],
        "n_legitimate": [int((y_train == 1).sum()), int((y_val == 1).sum()), int((y_test == 1).sum())],
        "n_impersonator": [int((y_train == 0).sum()), int((y_val == 0).sum()), int((y_test == 0).sum())],
    }
    pd.DataFrame(summary).to_csv(f"{output_dir}/label_summary.csv", index=False)

    print(f"saved to {output_dir}/")
    for fname in sorted(os.listdir(output_dir)):
        size = Path(f"{output_dir}/{fname}").stat().st_size
        print(f"  {fname} ({size/1024:.1f} KB)")


def main():
    print("Step 3: preprocessing pipeline")

    ks_df = load_keystroke(CMU_FEATURES_PATH)
    mouse_df = load_mouse(MOUSE_FEATURES_PATH)

    ks_feature_cols = get_ks_feature_cols(ks_df)
    print(f"keystroke feature cols ({len(ks_feature_cols)}): {ks_feature_cols}")

    before = len(ks_df)
    ks_df = ks_df.dropna(subset=ks_feature_cols)
    print(f"dropped {before - len(ks_df)} NaN rows")

    ks_baselines = build_subject_baselines(ks_df, ks_feature_cols)

    subject_mapping = None
    mouse_pools = None
    if mouse_df is not None:
        subject_mapping = build_subject_mapping(ks_df, mouse_df)
        mouse_pools = build_mouse_split_pools(mouse_df, MOUSE_FEATURE_COLS, TRAIN_RATIO, VAL_RATIO, seed=RNG_SEED)

    X_ks, subjects = create_windows(ks_df, ks_feature_cols, window_size=WINDOW_SIZE, step_size=STEP_SIZE)

    X_ks, X_deviation, y = create_labels_and_deviation(
        X_ks, subjects, ks_df, ks_feature_cols, ks_baselines,
        impersonation_ratio=IMPERSONATION_RATIO, window_size=WINDOW_SIZE
    )

    X_ks_combined = np.concatenate([X_ks, X_deviation], axis=2)
    ks_feature_names = ks_feature_cols + [f"dev_{c}" for c in ks_feature_cols]

    splits = stratified_split_with_subjects(X_ks_combined, y, subjects, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO)

    # save the owner subject id of every window so step 6 can build per-subject sessions
    for _name, (_, _, _subj) in splits.items():
        np.save(f"{OUTPUT_DIR}/subj_{_name}.npy", np.array(_subj, dtype=str))

    if mouse_pools is not None:
        print("attaching mouse features per split...")
        rng = np.random.default_rng(RNG_SEED)
        final = {}
        for split_name, (X_split, y_split, subj_split) in splits.items():
            X_mouse_split = attach_mouse_to_split(
                X_split, y_split, subj_split, split_name,
                subject_mapping, mouse_pools, WINDOW_SIZE, rng
            )
            X_final_split = np.concatenate([X_split, X_mouse_split], axis=2)
            final[split_name] = (X_final_split, y_split)
            print(f"  {split_name}: fused shape {X_final_split.shape}")

        feature_names = ks_feature_names + [f"mouse_{c}" for c in MOUSE_FEATURE_COLS]
    else:
        print("no mouse data, keystroke (raw + deviation) only")
        final = {name: (X, y_s) for name, (X, y_s, _) in splits.items()}
        feature_names = ks_feature_names

    X_train, y_train = final["train"]
    X_val, y_val = final["val"]
    X_test, y_test = final["test"]

    X_train, X_val, X_test, scaler_params = normalise(X_train, X_val, X_test, feature_names)

    save_outputs(X_train, X_val, X_test, y_train, y_val, y_test, feature_names, scaler_params, OUTPUT_DIR)

    print("Step 3 complete")
    print(f"X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
    print("ready for step4_lstm_model.py")


if __name__ == "__main__":
    main()
