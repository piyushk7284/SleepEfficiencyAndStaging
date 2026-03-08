"""
Feature Extraction to Parquet
==============================

Hydra-managed script that loads all data files (one per night), extracts
features, and dumps X/y per night as parquet files for downstream training.

Usage
-----
    python run_feature_extraction.py [overrides...]

The output directory defaults to ``results/sleep_stage_classical/features/``
and can be overridden via ``features_dir``.
"""

import logging
import os
import re

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from data_loading import load_raw_data
from data_cleaning import clean_and_resample
from feature_extraction import extract_features_for_night

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def _sanitise_filename(filepath: str) -> str:
    """Derive a safe stem from *filepath* for use as the parquet basename."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    return re.sub(r"[^\w\-.]", "_", stem)


@hydra.main(
    version_base=None,
    config_path="../../config/sleep_stage_prediction_classical",
    config_name="sleep_stage_prediction_classical",
)
def main(cfg: DictConfig) -> None:
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    dataset_config = cfg.dataset_config
    data_config = cfg.data_config
    features_dir = cfg.get("features_dir", "results/sleep_stage_classical/features/")
    os.makedirs(features_dir, exist_ok=True)

    events_list = list(
        dataset_config.get("sleep_stage_mapping", {}).get(
            "events_list", ["wake", "light", "deep", "rem"]
        )
    )

    cleaning_config = OmegaConf.to_container(
        data_config.data_cleaning_and_resampling, resolve=True
    )
    feature_config = OmegaConf.to_container(
        data_config.feature_extraction, resolve=True
    )

    # ---- Load file list (all files, no split) ----
    file_list_path = dataset_config.raw_signal_file_list
    with open(file_list_path, "r") as f:
        file_paths = [line.strip() for line in f if line.strip()]

    logger.info("Found %d file(s) in %s", len(file_paths), file_list_path)

    # ---- Process each file ----
    for file_idx, filepath in enumerate(file_paths):
        parquet_name = _sanitise_filename(filepath) + ".parquet"
        parquet_path = os.path.join(features_dir, parquet_name)

        if os.path.exists(parquet_path):
            logger.info(
                "=== [%d/%d] Skipping %s — parquet already exists at %s ===",
                file_idx + 1, len(file_paths), filepath, parquet_path,
            )
            continue

        logger.info(
            "=== [%d/%d] Processing %s ===",
            file_idx + 1, len(file_paths), filepath,
        )

        # 1. Load raw data
        df = load_raw_data(filepath, dataset_config)
        logger.info("  Loaded %d rows", len(df))

        # 2. Clean & resample
        df_clean, grouped_stages = clean_and_resample(df, cleaning_config)

        if grouped_stages is None:
            logger.warning("  No annotations → skipping %s", filepath)
            continue

        # 3. Determine effective sampling rate
        resampling_freq = float(
            cleaning_config.get(
                "resampling_frequency",
                cleaning_config.get("raw_signal_frequency", 32),
            )
        )

        # 4. Extract features
        X_night, y_night, feature_names = extract_features_for_night(
            df_clean,
            grouped_stages,
            resampling_freq,
            feature_config,
        )

        if X_night.shape[0] == 0:
            logger.warning("  No valid epochs → skipping %s", filepath)
            continue

        # 5. Mask to valid labels
        valid_mask = np.isin(y_night, events_list)
        X_night = X_night[valid_mask]
        y_night = y_night[valid_mask]

        if X_night.shape[0] == 0:
            logger.warning("  No valid labels after masking → skipping %s", filepath)
            continue

        # 6. Save as parquet
        df_out = pd.DataFrame(X_night, columns=feature_names)
        df_out["label"] = y_night

        df_out.to_parquet(parquet_path, index=False)

        logger.info(
            "  → Saved %d epochs × %d features → %s",
            X_night.shape[0], X_night.shape[1], parquet_path,
        )

    logger.info("=== Feature extraction complete ===")


if __name__ == "__main__":
    main()
