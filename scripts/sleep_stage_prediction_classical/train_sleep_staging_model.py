"""
Train Sleep Staging Model from Pre-extracted Features
======================================================

Hydra-managed script that loads pre-computed feature parquet files
(produced by ``run_feature_extraction.py``), splits into train / val,
imputes NaN features, trains an LDA model, and saves the result.

Usage
-----
    python train_sleep_staging_model.py [overrides...]

Expects a ``features_dir`` containing one ``.parquet`` file per night,
each with feature columns and a ``label`` column.
"""

import logging
import os
import re

import hydra
import numpy as np
import pandas as pd
from omegaconf import DictConfig, OmegaConf

from data_loading import load_all_data
from training import evaluate_model, impute_features, save_model, train_lda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def _sanitise_filename(filepath: str) -> str:
    """Derive a safe stem from *filepath* for use as the parquet basename."""
    stem = os.path.splitext(os.path.basename(filepath))[0]
    return re.sub(r"[^\w\-.]", "_", stem)


def _load_features_for_split(
    file_paths: list[str],
    features_dir: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load and concatenate feature parquets for a list of source files.

    Returns
    -------
    (X, y, feature_names)
    """
    all_dfs: list[pd.DataFrame] = []
    feature_names: list[str] = []

    for filepath in file_paths:
        parquet_name = _sanitise_filename(filepath) + ".parquet"
        parquet_path = os.path.join(features_dir, parquet_name)

        if not os.path.exists(parquet_path):
            logger.warning("Feature file not found, skipping: %s", parquet_path)
            continue

        df = pd.read_parquet(parquet_path)
        if df.empty:
            continue

        all_dfs.append(df)

        if not feature_names:
            feature_names = [c for c in df.columns if c != "label"]

        logger.info(
            "  Loaded %d epochs from %s",
            len(df), parquet_name,
        )

    if not all_dfs:
        return np.empty((0, 0)), np.empty(0, dtype=str), feature_names

    combined = pd.concat(all_dfs, ignore_index=True)
    X = combined[feature_names].to_numpy()
    y = combined["label"].to_numpy()
    return X, y, feature_names


@hydra.main(
    version_base=None,
    config_path="../../config/sleep_stage_prediction_classical",
    config_name="sleep_stage_prediction_classical",
)
def main(cfg: DictConfig) -> None:
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    dataset_config = cfg.dataset_config
    data_config = cfg.data_config
    output_dir = cfg.get("output_dir", "results/sleep_stage_classical/")
    seed = int(cfg.get("seed", 42))

    features_dir = cfg.get("features_dir", "results/sleep_stage_classical/features/")

    events_list = list(
        dataset_config.get("sleep_stage_mapping", {}).get(
            "events_list", ["wake", "light", "deep", "rem"]
        )
    )

    lda_config = OmegaConf.to_container(
        data_config.get("lda_config", DictConfig({})), resolve=True
    )

    # ---- 1. Split data (file paths only) ----
    logger.info("=== Splitting data ===")
    train_files, val_files = load_all_data(dataset_config, seed=seed)

    # ---- 2. Load training features ----
    logger.info("=== Loading training features ===")
    X_train, y_train, feature_names = _load_features_for_split(
        train_files, features_dir
    )
    if X_train.shape[0] > 0:
        finite_mask_train = ~np.isinf(X_train).any(axis=1)
        n_dropped_train = int((~finite_mask_train).sum())
        if n_dropped_train:
            logger.warning(
                "Dropping %d training rows containing inf / -inf values.",
                n_dropped_train,
            )
        X_train, y_train = X_train[finite_mask_train], y_train[finite_mask_train]
    logger.info(
        "Training set: %d epochs × %d features",
        X_train.shape[0], X_train.shape[1] if X_train.ndim > 1 else 0,
    )

    if X_train.shape[0] == 0:
        logger.error("No training data found – aborting.")
        return

    # ---- 3. Load validation features ----
    logger.info("=== Loading validation features ===")
    X_val, y_val, _ = _load_features_for_split(val_files, features_dir)
    if X_val.shape[0] > 0:
        finite_mask_val = ~np.isinf(X_val).any(axis=1)
        n_dropped_val = int((~finite_mask_val).sum())
        if n_dropped_val:
            logger.warning(
                "Dropping %d validation rows containing inf / -inf values.",
                n_dropped_val,
            )
        X_val, y_val = X_val[finite_mask_val], y_val[finite_mask_val]
    logger.info(
        "Validation set: %d epochs × %d features",
        X_val.shape[0], X_val.shape[1] if X_val.ndim > 1 else 0,
    )

    # ---- 4. Impute NaN features ----
    impute_strategy = lda_config.get("impute_strategy", "median")
    impute_max_nan_fraction = lda_config.get("impute_max_nan_fraction", 0.2)

    # Drop columns whose NaN fraction in X_train exceeds the threshold
    if X_train.shape[0] > 0 and X_train.ndim > 1:
        nan_fractions = np.isnan(X_train).mean(axis=0)  # shape: (n_features,)
        keep_mask = nan_fractions <= impute_max_nan_fraction
        n_dropped_cols = int((~keep_mask).sum())
        if n_dropped_cols:
            dropped_col_names = [
                name for name, keep in zip(feature_names, keep_mask) if not keep
            ]
            logger.warning(
                "Dropping %d feature column(s) with NaN fraction > %.2f in training set: %s",
                n_dropped_cols,
                impute_max_nan_fraction,
                dropped_col_names,
            )
            X_train = X_train[:, keep_mask]
            if X_val.shape[0] > 0 and X_val.ndim > 1:
                X_val = X_val[:, keep_mask]
            feature_names = [
                name for name, keep in zip(feature_names, keep_mask) if keep
            ]

    if X_val.shape[0] > 0:
        X_train, X_val = impute_features(X_train, X_val, strategy=impute_strategy)
    else:
        from sklearn.impute import SimpleImputer
        imputer = SimpleImputer(strategy=impute_strategy)
        X_train = imputer.fit_transform(X_train)

    # ---- 5. Train LDA ----
    logger.info("=== Training LDA ===")
    model = train_lda(X_train, y_train, lda_config)

    # ---- 6. Evaluate ----
    if X_val.shape[0] > 0:
        logger.info("=== Evaluating on validation set ===")
        metrics = evaluate_model(model, X_val, y_val, events_list)
    else:
        logger.warning("No validation data – skipping evaluation.")
        metrics = {}

    # ---- 7. Save model ----
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "lda_model.joblib")
    save_model(model, model_path)

    # Save feature names for reference
    feat_path = os.path.join(output_dir, "feature_names.txt")
    with open(feat_path, "w") as f:
        f.write("\n".join(feature_names))
    logger.info("Feature names saved → %s", feat_path)

    logger.info("=== Done ===")


if __name__ == "__main__":
    main()
