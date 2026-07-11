"""
============================================================
STEP 2 — Mouse Dynamics Feature Extraction
============================================================
Compatible with:
  • Mendeley KMT Dataset (multi-session keystroke + mouse)
  • Any CSV with columns: user_id, timestamp, x, y, button, event_type

Expected raw CSV columns (KMT / generic format):
  user_id      : subject identifier
  session_id   : recording session number
  timestamp    : Unix timestamp in milliseconds (or seconds)
  x, y         : cursor screen coordinates (pixels)
  button       : mouse button (left/right/none)
  event_type   : 'move', 'click', 'release', 'scroll'

What this script does:
  1. Loads raw mouse telemetry event logs
  2. Computes per-event derived features:
       - velocity    : Euclidean distance / time delta
       - acceleration: change in velocity / time delta
       - curvature   : angular change of movement direction
       - idle_time   : time since last movement event
  3. Segments events into fixed-size time windows (default 30 s)
  4. Aggregates each window into a feature vector
  5. Saves aggregated features for use in Step 3
============================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Configuration ────────────────────────────────────────────────────────────
RAW_MOUSE_PATH = "data/mouse_raw.csv"    # your KMT or generic mouse CSV
OUTPUT_PATH    = "data/mouse_features.csv"
WINDOW_SECONDS = 30                       # sliding window size in seconds
os.makedirs("data", exist_ok=True)


# ── KMT Dataset Column Adapter ────────────────────────────────────────────────
# The Mendeley KMT dataset uses slightly different column names.
# Map them to our standard names here:
KMT_COLUMN_MAP = {
    # KMT name     : standard name
    "userID"       : "user_id",
    "SessionID"    : "session_id",
    "Timestamp"    : "timestamp",
    "X"            : "x",
    "Y"            : "y",
    "State"        : "event_type",
    "Button"       : "button",
}


def load_mouse_data(path: str) -> pd.DataFrame:
    """
    Load mouse telemetry CSV. Handles both KMT column naming
    and the generic naming convention.
    """
    if not Path(path).exists():
        print(f"\n[!] Mouse data not found at: {path}")
        print("    Please download the Mendeley KMT Dataset:")
        print("    https://data.mendeley.com/datasets/9tjndpb6m2/3")
        print(f"    Extract and set RAW_MOUSE_PATH to your CSV file.\n")
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    print(f"\n[Mouse] Loaded {len(df):,} rows × {len(df.columns)} cols")
    print(f"        Columns: {list(df.columns)}")

    # Rename KMT columns if present
    df.rename(columns=KMT_COLUMN_MAP, inplace=True)

    # Ensure required columns exist
    required = {"user_id", "timestamp", "x", "y"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {missing}\n"
            f"Available: {list(df.columns)}\n"
            f"Update KMT_COLUMN_MAP to match your file's headers."
        )

    # Add session_id if not present
    if "session_id" not in df.columns:
        df["session_id"] = 0

    # Add event_type if not present
    if "event_type" not in df.columns:
        df["event_type"] = "move"

    # Sort by user, session, time
    df.sort_values(["user_id", "session_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # Normalise timestamp to seconds if it looks like milliseconds
    if df["timestamp"].max() > 1e10:
        df["timestamp"] = df["timestamp"] / 1000.0
        print("[Mouse] Timestamps converted: ms → seconds")

    print(f"        Users   : {df['user_id'].nunique()}")
    print(f"        Sessions: {df['session_id'].nunique()}")
    print(f"        Time range per user (approx): "
          f"{df.groupby('user_id')['timestamp'].apply(lambda t: t.max()-t.min()).mean():.1f} s")
    return df


# ── Per-Event Feature Computation ─────────────────────────────────────────────
def compute_event_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each row (mouse event), compute:

    velocity     : pixels per second between this and the previous event
    acceleration : change in velocity per second
    direction    : movement angle in radians (atan2)
    curvature    : |change in direction| in radians — high curvature = sharp turns
    idle_time    : seconds since last movement event
    """
    print("\n[Mouse] Computing per-event kinematic features...")
    result = []

    # Process per user + session to avoid boundary effects
    for (uid, sid), grp in df.groupby(["user_id", "session_id"], sort=False):
        grp = grp.copy().reset_index(drop=True)
        n   = len(grp)

        # ── Delta time ────────────────────────────────────────────────────────
        dt = grp["timestamp"].diff().fillna(0).values          # seconds
        dt = np.where(dt <= 0, 1e-6, dt)                       # avoid /0

        # ── Displacement ──────────────────────────────────────────────────────
        dx = grp["x"].diff().fillna(0).values
        dy = grp["y"].diff().fillna(0).values
        dist = np.sqrt(dx**2 + dy**2)                          # pixels

        # ── Velocity (pixels / second) ────────────────────────────────────────
        velocity = dist / dt

        # ── Acceleration (pixels / s²) ────────────────────────────────────────
        dv = np.diff(velocity, prepend=velocity[0])
        acceleration = dv / dt

        # ── Direction angle (radians) ─────────────────────────────────────────
        direction = np.arctan2(dy, dx)                          # -π to +π

        # ── Curvature (|change in direction| radians) ─────────────────────────
        # Unwrap to handle -π/+π boundary crossing
        dir_unwrapped = np.unwrap(direction)
        curvature     = np.abs(np.diff(dir_unwrapped, prepend=dir_unwrapped[0]))

        # ── Idle Time ─────────────────────────────────────────────────────────
        # Idle = dt only when there's no displacement
        is_move  = dist > 0
        idle_arr = np.where(~is_move, dt, 0.0)

        # ── Click Flag ────────────────────────────────────────────────────────
        is_click = (grp.get("event_type", pd.Series(["move"]*n))
                      .str.lower()
                      .isin(["click", "pressed", "down"])
                      .values.astype(int))

        grp["velocity"]     = velocity
        grp["acceleration"] = acceleration
        grp["direction"]    = direction
        grp["curvature"]    = curvature
        grp["idle_time"]    = idle_arr
        grp["is_click"]     = is_click
        grp["dist"]         = dist
        grp["dt"]           = dt

        result.append(grp)

    events = pd.concat(result, ignore_index=True)

    # Clip extreme outlier values (sensor noise / teleport events)
    events["velocity"]     = events["velocity"].clip(0, 5000)
    events["acceleration"] = events["acceleration"].clip(-10000, 10000)
    events["curvature"]    = events["curvature"].clip(0, np.pi)

    print(f"[Mouse] Event features computed: {events.shape}")
    return events


# ── Window Aggregation ────────────────────────────────────────────────────────
def aggregate_windows(events: pd.DataFrame,
                      window_seconds: int = 30) -> pd.DataFrame:
    """
    Divide each user+session into non-overlapping time windows of
    `window_seconds` seconds and aggregate event-level features
    into a fixed-size feature vector per window.

    Features per window:
      velocity_mean/std/max
      accel_mean/std
      curvature_mean/std
      idle_time_mean/total
      click_count
      total_distance
      direction_entropy    (uniformity of movement direction)
      n_events             (how many events in the window)
    """
    print(f"\n[Mouse] Aggregating into {window_seconds}s windows...")
    rows = []

    for (uid, sid), grp in events.groupby(["user_id", "session_id"]):
        t_start = grp["timestamp"].min()
        t_end   = grp["timestamp"].max()

        w_start = t_start
        while w_start < t_end:
            w_end = w_start + window_seconds
            mask  = (grp["timestamp"] >= w_start) & (grp["timestamp"] < w_end)
            win   = grp[mask]

            if len(win) < 5:       # skip near-empty windows
                w_start = w_end
                continue

            # ── Direction Entropy ─────────────────────────────────────────────
            # Bin directions into 8 sectors (N, NE, E, SE, S, SW, W, NW)
            bins  = np.linspace(-np.pi, np.pi, 9)
            hist, _ = np.histogram(win["direction"].dropna(), bins=bins)
            probs   = hist / (hist.sum() + 1e-9)
            entropy = -np.sum(probs * np.log2(probs + 1e-9))

            rows.append({
                "user_id"          : uid,
                "session_id"       : sid,
                "window_start"     : w_start,

                # Velocity features
                "vel_mean"         : win["velocity"].mean(),
                "vel_std"          : win["velocity"].std(),
                "vel_max"          : win["velocity"].max(),

                # Acceleration features
                "accel_mean"       : win["acceleration"].mean(),
                "accel_std"        : win["acceleration"].std(),

                # Curvature (sharpness of turns)
                "curve_mean"       : win["curvature"].mean(),
                "curve_std"        : win["curvature"].std(),

                # Idle time (pauses)
                "idle_mean"        : win["idle_time"].mean(),
                "idle_total"       : win["idle_time"].sum(),

                # Click behaviour
                "click_count"      : win["is_click"].sum(),
                "click_rate"       : win["is_click"].sum() / window_seconds,

                # Movement summary
                "total_distance"   : win["dist"].sum(),
                "direction_entropy": entropy,
                "n_events"         : len(win),
            })

            w_start = w_end

    result = pd.DataFrame(rows)
    print(f"[Mouse] Windows created: {len(result):,}")
    print(f"        Users           : {result['user_id'].nunique()}")
    return result


# ── Sanity Check ──────────────────────────────────────────────────────────────
def sanity_check(df: pd.DataFrame) -> None:
    print("\n[Mouse] Window feature statistics:")
    feature_cols = [c for c in df.columns
                    if c not in ["user_id", "session_id", "window_start"]]
    print(df[feature_cols].describe().round(3).to_string())

    null_pct = df.isnull().mean().max() * 100
    print(f"\n       Max null% in any column: {null_pct:.1f}%")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  STEP 2 — Mouse Dynamics Feature Extraction")
    print("=" * 60)

    # 1. Load
    df = load_mouse_data(RAW_MOUSE_PATH)

    # 2. Compute kinematic features per event
    events = compute_event_features(df)

    # 3. Aggregate into time windows
    windows = aggregate_windows(events, window_seconds=WINDOW_SECONDS)

    # 4. Sanity check
    sanity_check(windows)

    # 5. Save
    windows.to_csv(OUTPUT_PATH, index=False)
    print(f"\n[Mouse] Window features saved → {OUTPUT_PATH}")
    print(f"        Shape: {windows.shape}")
    print("\n  ✓  Step 2 complete. Run step3_pipeline.py next.\n")


if __name__ == "__main__":
    main()
