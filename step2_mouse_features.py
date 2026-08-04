"""
Step 2 - mouse dynamics features from KMT-style true/false_data json files

Each file looks roughly like:
{
  "user_id": "0001",
  "true_data":  [ {"Event":..., "Coordinates":[x,y], "Epoch":..., "Movement ID":...}, ... ],
  "false_data": [ {...same shape...}, ... ]
}

true_data is the genuine session, false_data is an impostor session, so we
actually get real impostor mouse data per user instead of having to fake
it later. Windows are built with searchsorted + gap skipping so this
doesn't choke on the long real-world gaps between events.
"""

from __future__ import annotations
import os
import re
import json
import glob
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

RAW_MOUSE_DIR = "data/raw/kmt_mouse"
OUTPUT_PATH = "data/mouse_features.csv"
WINDOW_SECONDS = 30
MIN_EVENTS_PER_WINDOW = 5

os.makedirs("data", exist_ok=True)


def extract_user_id_from_filename(path):
    match = re.search(r"(\d+)", Path(path).stem)
    return match.group(1) if match else Path(path).stem


def find_event_sources(obj, path=""):
    """
    Walk the json and grab every list of dicts that looks like a mouse
    event stream (has an 'Event' key). Handles slightly different json
    shapes without needing to hardcode "true_data"/"false_data" keys.
    """
    found = []
    if isinstance(obj, list):
        if len(obj) > 0 and isinstance(obj[0], dict) and "Event" in obj[0]:
            found.append((path, obj))
        else:
            for i, item in enumerate(obj):
                found.extend(find_event_sources(item, f"{path}[{i}]"))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            new_path = f"{path}.{k}" if path else k
            found.extend(find_event_sources(v, new_path))
    return found


def label_from_path(path):
    p = path.lower()
    if "true" in p or "genuine" in p:
        return "genuine"
    if "false" in p or "impostor" in p or "fake" in p:
        return "impostor"
    return "unknown"


def events_to_rows(event_list, user_id, session_label):
    rows = []
    for ev in event_list:
        coords = ev.get("Coordinates")
        if not coords or len(coords) < 2:
            continue
        try:
            x = float(coords[0])
            y = float(coords[1])
            ts = float(ev.get("Epoch"))
        except (TypeError, ValueError):
            continue  # bad row, just skip it

        rows.append({
            "user_id": user_id,
            "session_id": session_label,
            "timestamp": ts,
            "x": x,
            "y": y,
            "event_type": str(ev.get("Event", "movement")),
            "movement_id": ev.get("Movement ID", None),
        })
    return rows


def parse_json_file(path):
    with open(path, "r") as f:
        raw = json.load(f)

    user_id = str(raw.get("user_id") or extract_user_id_from_filename(path))
    sources = find_event_sources(raw)
    if not sources:
        print(f"no event lists found in {Path(path).name}, skipping")
        return pd.DataFrame()

    all_rows = []
    for path_str, event_list in sources:
        label = label_from_path(path_str)
        all_rows.extend(events_to_rows(event_list, user_id, label))

    return pd.DataFrame(all_rows)


def load_mouse_data(json_dir):
    files = sorted(glob.glob(os.path.join(json_dir, "*.json")))
    if not files:
        raise FileNotFoundError(f"no json files in '{json_dir}'")

    print(f"found {len(files)} json files, merging...")
    frames = []
    for i, fp in enumerate(files):
        df_file = parse_json_file(fp)
        if df_file.empty:
            continue
        frames.append(df_file)

        if i == 0:
            print(f"sample cols: {list(df_file.columns)}")
            print(df_file.head(3).to_string())
            print(f"session labels: {df_file['session_id'].value_counts().to_dict()}")

        if (i + 1) % 10 == 0:
            print(f"  ...{i+1}/{len(files)} files loaded")

    if not frames:
        raise ValueError("nothing usable came out of any file")

    df = pd.concat(frames, ignore_index=True)
    df.sort_values(["user_id", "session_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"final shape: {df.shape}")
    print(f"users: {df['user_id'].nunique()}")
    print(f"labels: {df['session_id'].value_counts().to_dict()}")

    span = (df.groupby(["user_id", "session_id"])["timestamp"]
              .agg(lambda t: t.max() - t.min()))
    print(f"median session span: {span.median():.1f}s  max: {span.max():.1f}s")

    return df


def compute_event_features(df):
    print("computing per-event kinematics...")
    result = []
    skipped = 0

    for (uid, sid), grp in df.groupby(["user_id", "session_id"], sort=False):
        grp = grp.copy().reset_index(drop=True)
        n = len(grp)
        if n < 2:
            skipped += 1
            continue

        dt = grp["timestamp"].diff().fillna(0).values
        dt = np.where(dt <= 0, 1e-6, dt)

        dx = grp["x"].diff().fillna(0).values
        dy = grp["y"].diff().fillna(0).values
        dist = np.sqrt(dx ** 2 + dy ** 2)

        velocity = dist / dt
        dv = np.diff(velocity, prepend=velocity[0])
        acceleration = dv / dt

        direction = np.arctan2(dy, dx)
        dir_unwrapped = np.unwrap(direction)
        curvature = np.abs(np.diff(dir_unwrapped, prepend=dir_unwrapped[0]))

        is_move = dist > 0
        idle_arr = np.where(~is_move, dt, 0.0)

        is_click = (grp["event_type"]
                    .fillna("move").astype(str).str.lower()
                    .isin(["click", "pressed", "down", "left press", "right press"])
                    .values.astype(int))

        grp["velocity"] = velocity
        grp["acceleration"] = acceleration
        grp["direction"] = direction
        grp["curvature"] = curvature
        grp["idle_time"] = idle_arr
        grp["is_click"] = is_click
        grp["dist"] = dist
        grp["dt"] = dt

        result.append(grp)

    if skipped:
        print(f"skipped {skipped} groups with <2 events")

    if not result:
        raise ValueError("no group had enough events")

    events = pd.concat(result, ignore_index=True)
    events["velocity"] = events["velocity"].clip(0, 5000)
    events["acceleration"] = events["acceleration"].clip(-10000, 10000)
    events["curvature"] = events["curvature"].clip(0, np.pi)

    print(f"event features: {events.shape}")
    return events


def aggregate_windows(events, window_seconds=30, min_events=5):
    print(f"aggregating into {window_seconds}s windows...")
    rows = []
    skipped_windows = 0
    total_groups = events.groupby(["user_id", "session_id"]).ngroups
    processed = 0

    for (uid, sid), grp in events.groupby(["user_id", "session_id"]):
        grp = grp.sort_values("timestamp").reset_index(drop=True)
        timestamps = grp["timestamp"].values
        n = len(timestamps)
        if n == 0:
            processed += 1
            continue

        t_end = timestamps[-1]
        w_start = timestamps[0]

        while w_start < t_end:
            w_end = w_start + window_seconds

            lo = np.searchsorted(timestamps, w_start, side="left")
            hi = np.searchsorted(timestamps, w_end, side="left")

            if hi - lo < min_events:
                skipped_windows += 1
                # skip ahead to the next real data point instead of
                # crawling 30s at a time through empty time
                if hi < n and timestamps[hi] > w_end:
                    w_start = timestamps[hi]
                else:
                    w_start = w_end
                continue

            win = grp.iloc[lo:hi]

            bins = np.linspace(-np.pi, np.pi, 9)
            hist, _ = np.histogram(win["direction"].dropna(), bins=bins)
            probs = hist / (hist.sum() + 1e-9)
            entropy = -np.sum(probs * np.log2(probs + 1e-9))

            rows.append({
                "user_id": uid,
                "session_id": sid,
                "window_start": w_start,
                "vel_mean": win["velocity"].mean(),
                "vel_std": win["velocity"].std(),
                "vel_max": win["velocity"].max(),
                "accel_mean": win["acceleration"].mean(),
                "accel_std": win["acceleration"].std(),
                "curve_mean": win["curvature"].mean(),
                "curve_std": win["curvature"].std(),
                "idle_mean": win["idle_time"].mean(),
                "idle_total": win["idle_time"].sum(),
                "click_count": win["is_click"].sum(),
                "click_rate": win["is_click"].sum() / window_seconds,
                "total_distance": win["dist"].sum(),
                "direction_entropy": entropy,
                "n_events": len(win),
            })
            w_start = w_end

        processed += 1
        if processed % 10 == 0 or processed == total_groups:
            print(f"  ...{processed}/{total_groups} groups done")

    if skipped_windows:
        print(f"skipped {skipped_windows} sparse windows")

    result = pd.DataFrame(rows)
    print(f"windows created: {len(result)}")
    if len(result) > 0:
        print(f"users: {result['user_id'].nunique()}")
        print(f"labels: {result['session_id'].value_counts().to_dict()}")
    return result


def sanity_check(df):
    if df.empty:
        print("no windows produced")
        return
    feature_cols = [c for c in df.columns if c not in ["user_id", "session_id", "window_start"]]
    print(df[feature_cols].describe().round(3).to_string())
    null_pct = df.isnull().mean().max() * 100
    print(f"max null% in a column: {null_pct:.1f}%")


def main():
    print("Step 2: mouse dynamics feature extraction")

    df = load_mouse_data(RAW_MOUSE_DIR)
    events = compute_event_features(df)
    windows = aggregate_windows(events, WINDOW_SECONDS, MIN_EVENTS_PER_WINDOW)
    sanity_check(windows)

    windows.to_csv(OUTPUT_PATH, index=False)
    print(f"saved -> {OUTPUT_PATH}  {windows.shape}")
    print("done, run step3_pipeline.py next")


if __name__ == "__main__":
    main()
