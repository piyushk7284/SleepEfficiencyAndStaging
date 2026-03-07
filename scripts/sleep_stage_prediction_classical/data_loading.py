"""
Data Loading Module
===================

Loads raw CSV / parquet files containing accelerometer + PPG data and
optional sleep-stage annotations.  Provides train / validation splitting
at the *file* level (each file = one night).

The public API mirrors :func:`load_raw_data` from
``sleep_stage_prediction_torch.run_sleep_stage_prediction_torch`` so that
dataset configs are interchangeable.
"""

import logging
import os
import random

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ============================================================================
#  Single-file loader
# ============================================================================

def load_raw_data(filepath: str, dataset_config) -> pd.DataFrame:
    """Load a single CSV / parquet file and normalise column names.

    Returned columns
    ----------------
    ``date_time`` (pd.Timestamp), ``acc_x``, ``acc_y``, ``acc_z``, ``ppg``
    (float32), and optionally ``sleep_stage_annot`` (str).

    Parameters
    ----------
    filepath : str
        Path to a CSV or parquet file containing one night of data.
    dataset_config : DictConfig / dict
        Must contain ``column_names_mappings`` with keys:
        ``date_time``, ``acc_x``, ``acc_y``, ``acc_z``, ``ppg``,
        and optionally ``sleep_stage_annot``.
        May contain ``sleep_stage_mapping`` with ``events_list`` and
        ``stage_to_event`` sub-keys.
        May contain ``date_time_kwargs`` as a dict of kwargs for pd.to_datetime.
    """
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".parquet":
        df = pd.read_parquet(filepath)
    else:
        df = pd.read_csv(filepath)

    col_map = dataset_config.column_names_mappings

    # -- rename columns to canonical names --
    rename_dict = {
        col_map.date_time: "date_time",
        col_map.acc_x: "acc_x",
        col_map.acc_y: "acc_y",
        col_map.acc_z: "acc_z",
        col_map.ppg: "ppg",
    }
    has_annot = (
        "sleep_stage_annot" in col_map
        and col_map.sleep_stage_annot in df.columns
    )
    if has_annot:
        rename_dict[col_map.sleep_stage_annot] = "sleep_stage_annot"

    df = df.rename(columns=rename_dict)

    # -- type casting --
    if "date_time_kwargs" in dataset_config:
        df["date_time"] = pd.to_datetime(df["date_time"], **dataset_config.date_time_kwargs)
    else:
        df["date_time"] = pd.to_datetime(df["date_time"])
    for c in ("acc_x", "acc_y", "acc_z", "ppg"):
        df[c] = df[c].astype(np.float32)

    # -- map sleep stage annotations --
    if has_annot:
        stage_mapping = dict(
            dataset_config.get("sleep_stage_mapping", {}).get(
                "stage_to_event", {}
            )
        )
        events_list = list(
            dataset_config.get("sleep_stage_mapping", {}).get(
                "events_list", ["wake", "light", "deep", "rem"]
            )
        )
        if stage_mapping:
            df["sleep_stage_annot"] = df["sleep_stage_annot"].map(
                stage_mapping
            )
        # Any label not in events_list becomes "other"
        df["sleep_stage_annot"] = df["sleep_stage_annot"].apply(
            lambda v: v if v in events_list else "other"
        )

    logger.info("Loaded %s  →  %d rows", filepath, len(df))
    return df


# ============================================================================
#  Multi-file loader with train / val split
# ============================================================================

def load_all_data(dataset_config, seed: int = 42):
    """Load every file listed in ``raw_signal_file_list`` and split into
    train / validation sets.

    Parameters
    ----------
    dataset_config : DictConfig / dict
        Must contain:
        - ``raw_signal_file_list`` : path to a text file with one filepath per
          line.
        - ``val_ratio`` : float in [0, 1), fraction of files held-out for
          validation.
    seed : int
        Random seed for reproducible splitting.

    Returns
    -------
    train_data : list[tuple[str, pd.DataFrame]]
        List of ``(filepath, dataframe)`` pairs for training.
    val_data : list[tuple[str, pd.DataFrame]]
        List of ``(filepath, dataframe)`` pairs for validation.
    """
    file_list_path = dataset_config.raw_signal_file_list
    with open(file_list_path, "r") as f:
        file_paths = [line.strip() for line in f if line.strip()]

    logger.info("Found %d file(s) in %s", len(file_paths), file_list_path)

    val_ratio = float(dataset_config.get("val_ratio", 0.2))
    n_val = max(1, int(len(file_paths) * val_ratio)) if val_ratio > 0 else 0

    rng = random.Random(seed)
    shuffled = list(file_paths)
    rng.shuffle(shuffled)

    val_files = set(shuffled[:n_val])
    train_files = [fp for fp in file_paths if fp not in val_files]
    val_files_list = [fp for fp in file_paths if fp in val_files]

    logger.info(
        "Split: %d train files, %d val files (val_ratio=%.2f)",
        len(train_files),
        len(val_files_list),
        val_ratio,
    )

    train_data = [
        (fp, load_raw_data(fp, dataset_config)) for fp in train_files
    ]
    val_data = [
        (fp, load_raw_data(fp, dataset_config)) for fp in val_files_list
    ]

    return train_data, val_data
