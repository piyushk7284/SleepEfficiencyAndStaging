"""
Cached vs. Uncached Feature Extraction Comparison Test
======================================================

Generates synthetic night data, runs ``extract_features_for_night`` with
and without whole-night caching, and compares the outputs.

The test validates:
1. Same feature names produced by both paths.
2. Same labels (y) in the same order.
3. Heart-rate and respiratory features are numerically identical
   (since the cached path uses the same algorithm, just pre-computed).
4. Motion features are close (approx. boundary-crossing tolerance for ZCM).

Usage
-----
    cd scripts/sleep_stage_prediction_classical
    python tests/test_cache_comparison.py
"""

import sys
import os
import logging
import time

import numpy as np
import pandas as pd

# Add the package root so relative imports work
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PKG_ROOT = os.path.dirname(_THIS_DIR)
if _PKG_ROOT not in sys.path:
    sys.path.insert(0, _PKG_ROOT)

from feature_extraction import (
    extract_features_for_night,
    extract_features_for_epoch,
    _resolve_window_sizes,
)


logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
#  Synthetic data generation
# ============================================================================

def generate_synthetic_night(
    duration_sec: int = 600,
    sampling_rate: float = 64.0,
    annotation_window: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Create a synthetic night with simple sinusoidal signals.

    Returns
    -------
    (df, grouped_sleep_stages)
        - df: DataFrame with columns date_time, acc_x, acc_y, acc_z, ppg
        - grouped_sleep_stages: Series of stage-label sets per epoch
    """
    rng = np.random.default_rng(seed)
    n_samples = int(duration_sec * sampling_rate)
    t = np.arange(n_samples) / sampling_rate

    # Synthetic accelerometer: gravity + small motion
    acc_x = 0.0 + 0.05 * np.sin(2 * np.pi * 0.5 * t) + rng.normal(0, 0.01, n_samples)
    acc_y = 0.0 + 0.03 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.01, n_samples)
    acc_z = 1.0 + 0.02 * np.sin(2 * np.pi * 0.7 * t) + rng.normal(0, 0.01, n_samples)

    # Synthetic PPG: heart-rate-like signal (~1 Hz pulse)
    ppg = (
        np.sin(2 * np.pi * 1.0 * t)
        + 0.5 * np.sin(2 * np.pi * 2.0 * t)
        + 0.2 * np.sin(2 * np.pi * 0.25 * t)  # respiratory modulation
        + rng.normal(0, 0.1, n_samples)
    )

    start_time = pd.Timestamp("2025-01-01 00:00:00")
    date_times = start_time + pd.to_timedelta(t, unit="s")

    df = pd.DataFrame({
        "date_time": date_times,
        "acc_x": acc_x,
        "acc_y": acc_y,
        "acc_z": acc_z,
        "ppg": ppg,
    })

    # Create grouped sleep stages
    n_epochs = duration_sec // annotation_window
    epoch_starts = [
        start_time + pd.Timedelta(seconds=i * annotation_window)
        for i in range(n_epochs)
    ]
    stages = ["wake", "light", "deep", "rem"]
    epoch_labels = [
        {stages[i % len(stages)]} for i in range(n_epochs)
    ]
    grouped_sleep_stages = pd.Series(
        epoch_labels,
        index=pd.DatetimeIndex(epoch_starts),
    )

    return df, grouped_sleep_stages


# ============================================================================
#  Comparison logic
# ============================================================================

def run_comparison(
    duration_sec: int = 600,
    sampling_rate: float = 64.0,
    annotation_window: int = 30,
):
    """Run extract_features_for_night with and without caching, compare results."""

    # ── Generate data ─────────────────────────────────────────────────────
    logger.info("Generating synthetic night data (%.0fs @ %.0f Hz) …", duration_sec, sampling_rate)
    df, grouped_sleep_stages = generate_synthetic_night(
        duration_sec=duration_sec,
        sampling_rate=sampling_rate,
        annotation_window=annotation_window,
    )

    feature_config = {
        "annotation_window": annotation_window,
        "annotation_window_extensions": [0, 1, 3, 9],
        "hr_features": {},
        "resp_features": {
            "annotation_window_extensions": [2, 5, 9],
        },
        "motion_features": {},
    }

    # ── Run WITH caching (the new default) ────────────────────────────────
    logger.info("Running extract_features_for_night WITH caching …")
    t_start = time.perf_counter()
    X_cached, y_cached, names_cached = extract_features_for_night(
        df, grouped_sleep_stages, sampling_rate, feature_config
    )
    t_cached = time.perf_counter() - t_start
    logger.info("  Cached:   %.3f s  →  X shape %s, %d features", t_cached, X_cached.shape, len(names_cached))

    # ── Run WITHOUT caching (set caches to None via monkey-patching) ──────
    # To simulate the uncached path we call extract_features_for_epoch
    # directly, without passing any cache objects (the original behavior).
    logger.info("Running extract_features_for_night WITHOUT caching …")

    default_extensions = feature_config["annotation_window_extensions"]
    hr_window_sizes = _resolve_window_sizes(
        feature_config, "hr_features", default_extensions, annotation_window
    )
    resp_window_sizes = _resolve_window_sizes(
        feature_config, "resp_features", default_extensions, annotation_window
    )
    motion_window_sizes = _resolve_window_sizes(
        feature_config, "motion_features", default_extensions, annotation_window
    )

    date_time_col = df["date_time"]
    t0 = date_time_col.iloc[0]
    signal_duration_sec_val = (date_time_col.iloc[-1] - t0).total_seconds()

    all_epoch_features = []
    labels = []

    t_start = time.perf_counter()
    for epoch_time, stage_set in grouped_sleep_stages.items():
        if not isinstance(stage_set, set):
            stage_set = {stage_set}
        stage_set_clean = stage_set - {"other"}
        if len(stage_set_clean) != 1:
            continue
        label = next(iter(stage_set_clean))
        epoch_offset_sec = (epoch_time - t0).total_seconds()
        epoch_centre_sec = epoch_offset_sec + annotation_window / 2.0

        feats = extract_features_for_epoch(
            df,
            epoch_centre_sec,
            signal_start_sec=0,
            signal_end_sec=signal_duration_sec_val,
            sampling_rate=sampling_rate,
            hr_window_sizes=hr_window_sizes,
            resp_window_sizes=resp_window_sizes,
            motion_window_sizes=motion_window_sizes,
            feature_config=feature_config,
            # No caches passed → uncached path
        )
        if feats:
            all_epoch_features.append(feats)
            labels.append(label)

    if not all_epoch_features:
        logger.error("No features extracted on uncached path!")
        return False

    all_keys = sorted({k for feats in all_epoch_features for k in feats})
    X_uncached = np.full((len(all_epoch_features), len(all_keys)), np.nan)
    for i, feats in enumerate(all_epoch_features):
        for j, key in enumerate(all_keys):
            X_uncached[i, j] = feats.get(key, np.nan)
    y_uncached = np.array(labels, dtype=str)
    names_uncached = all_keys
    t_uncached = time.perf_counter() - t_start
    logger.info("  Uncached: %.3f s  →  X shape %s, %d features", t_uncached, X_uncached.shape, len(names_uncached))

    # ── Compare ───────────────────────────────────────────────────────────
    ok = True

    # 1. Feature names
    if names_cached != names_uncached:
        logger.error("Feature names DIFFER!")
        logger.error("  Cached only:   %s", set(names_cached) - set(names_uncached))
        logger.error("  Uncached only: %s", set(names_uncached) - set(names_cached))
        ok = False
    else:
        logger.info("✓  Feature names match (%d features)", len(names_cached))

    # 2. Labels
    if not np.array_equal(y_cached, y_uncached):
        logger.error("Labels DIFFER!")
        ok = False
    else:
        logger.info("✓  Labels match (%d epochs)", len(y_cached))

    # 3. Shape
    if X_cached.shape != X_uncached.shape:
        logger.error("X shapes DIFFER! cached=%s uncached=%s", X_cached.shape, X_uncached.shape)
        ok = False
    else:
        logger.info("✓  X shapes match %s", X_cached.shape)

    # 4. Numeric comparison (per feature group)
    if X_cached.shape == X_uncached.shape and names_cached == names_uncached:
        for group_prefix, atol in [("hr_", 1e-6), ("resp_", 1e-6), ("motion_", 5.0)]:
            col_mask = [name.startswith(group_prefix) for name in names_cached]
            col_indices = [i for i, m in enumerate(col_mask) if m]
            if not col_indices:
                continue

            X_c = X_cached[:, col_indices]
            X_u = X_uncached[:, col_indices]

            # Handle NaN: both NaN → match; one NaN → mismatch
            both_nan = np.isnan(X_c) & np.isnan(X_u)
            one_nan = np.isnan(X_c) ^ np.isnan(X_u)
            n_one_nan = one_nan.sum()

            # Numeric comparison for non-NaN entries
            valid = ~np.isnan(X_c) & ~np.isnan(X_u)
            if valid.sum() > 0:
                max_diff = np.max(np.abs(X_c[valid] - X_u[valid]))
                mean_diff = np.mean(np.abs(X_c[valid] - X_u[valid]))
            else:
                max_diff = 0.0
                mean_diff = 0.0

            status = "✓" if (n_one_nan == 0 and max_diff <= atol) else "✗"
            logger.info(
                "%s  %s features: max_diff=%.6f  mean_diff=%.6f  "
                "nan_mismatch=%d  both_nan=%d  (atol=%.1f)",
                status, group_prefix.rstrip("_"), max_diff, mean_diff,
                n_one_nan, both_nan.sum(), atol,
            )
            if n_one_nan > 0 or max_diff > atol:
                ok = False

    # ── Summary ───────────────────────────────────────────────────────────
    speedup = t_uncached / t_cached if t_cached > 0 else float("inf")
    logger.info("")
    logger.info("═══ Summary ═══")
    logger.info("  Cached time:   %.3f s", t_cached)
    logger.info("  Uncached time: %.3f s", t_uncached)
    logger.info("  Speed-up:      %.2fx", speedup)
    logger.info("  Overall: %s", "PASS ✓" if ok else "FAIL ✗")

    return ok


# ============================================================================
#  Entry point
# ============================================================================

if __name__ == "__main__":
    success = run_comparison()
    sys.exit(0 if success else 1)
