"""
Data Cleaning & Resampling Module
==================================

Mirrors the ``clean_and_resample`` function from the PyTorch sleep-stage
prediction script, adapted for the classical LDA pipeline.

Responsibilities:
    1. Drop leading rows whose annotation is ``"other"`` (optional).
    2. Group sleep-stage annotations into fixed-length epoch windows.
    3. Resample raw signals to a target frequency (pchip or anti-aliasing).
"""

import logging

import pandas as pd

from utils.resampling_utils import resample_pchip, resample_with_antialiasing

# # ---------------------------------------------------------------------------
# #  Import resampling utilities directly from the sibling torch package file,
# #  bypassing the utils/__init__.py (which has h5py-dependent imports).
# # ---------------------------------------------------------------------------
# _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# _RESAMPLING_UTILS_PATH = os.path.join(
#     os.path.dirname(_SCRIPT_DIR),
#     "sleep_stage_prediction_torch",
#     "utils",
#     "resampling_utils.py",
# )
# _spec = importlib.util.spec_from_file_location(
#     "resampling_utils", _RESAMPLING_UTILS_PATH
# )
# _resampling_mod = importlib.util.module_from_spec(_spec)
# _spec.loader.exec_module(_resampling_mod)

# resample_pchip = _resampling_mod.resample_pchip
# resample_with_antialiasing = _resampling_mod.resample_with_antialiasing

logger = logging.getLogger(__name__)


def clean_and_resample(df: pd.DataFrame, cleaning_config):
    """Drop leading *other* rows, group annotations, and resample signals.

    Parameters
    ----------
    df : pd.DataFrame
        Raw data with columns ``date_time``, ``acc_x``, ``acc_y``, ``acc_z``,
        ``ppg``, and optionally ``sleep_stage_annot``.
    cleaning_config : DictConfig / dict
        Keys:
        - ``drop_initial_other`` (bool, default False)
        - ``annotation_window`` (int, seconds, default 30)
        - ``resampling_frequency`` (float | None)
        - ``resampling_method`` ("pchip" | "antialiasing", default "pchip")
        - ``raw_signal_frequency`` (float) – required when method is
          "antialiasing"

    Returns
    -------
    (pd.DataFrame, pd.Series | None)
        The resampled signals DataFrame and, if annotations are present,
        a ``grouped_sleep_stages`` Series indexed by epoch start time,
        with each value being the dominant annotation label (or ``set`` of
        labels if the window is ambiguous).  ``None`` when no annotation
        column exists.
    """
    has_annot = "sleep_stage_annot" in df.columns
    annotation_window = int(cleaning_config.get("annotation_window", 30))

    # --- drop leading rows with sleep_stage_annot == 'other' ---
    if cleaning_config.get("drop_initial_other", False) and has_annot:
        first_valid = df.index[df["sleep_stage_annot"] != "other"]
        if len(first_valid) > 0:
            n_dropped = first_valid[0]
            df = df.iloc[first_valid[0]:].reset_index(drop=True)
            logger.info("Dropped %d initial 'other' rows", n_dropped)

    # --- group sleep-stage annotations into fixed-length windows ---
    grouped_sleep_stages = None
    if has_annot:
        annot_freq = f"{annotation_window}s"
        grouped_sleep_stages = df.groupby(
            pd.Grouper(key="date_time", freq=annot_freq, origin="start")
        )["sleep_stage_annot"].apply(lambda x: set(x))
        logger.info(
            "Grouped annotations into %d-s windows  →  %d epochs",
            annotation_window,
            len(grouped_sleep_stages),
        )

    # --- resampling ---
    target_freq = cleaning_config.get("resampling_frequency", None)
    method = cleaning_config.get("resampling_method", "pchip")

    if target_freq is not None:
        signal_cols = ["date_time", "acc_x", "acc_y", "acc_z", "ppg"]
        if method == "pchip":
            timedelta = pd.to_timedelta(1 / target_freq, unit="s")
            df = resample_pchip(df[signal_cols], "date_time", timedelta)
        elif method == "antialiasing":
            raw_freq = cleaning_config.get("raw_signal_frequency")
            df = resample_with_antialiasing(
                df[signal_cols], "date_time", raw_freq, target_freq
            )
        else:
            raise ValueError(f"Unknown resampling method: {method}")
        logger.info(
            "Resampled to %.1f Hz  →  %d rows", target_freq, len(df)
        )

    return df, grouped_sleep_stages
