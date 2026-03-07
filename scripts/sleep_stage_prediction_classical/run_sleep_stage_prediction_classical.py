"""
Sleep Stage Prediction – Classical LDA Pipeline
=================================================

End-to-end Hydra-managed training pipeline:

    1. Load all CSV/parquet files (one per night) and split into train / val.
    2. Clean & resample each file.
    3. Extract multi-window HR, respiratory, and motion features per 30-s epoch.
    4. Train an LDA model on the training features.
    5. Evaluate on the validation set.
    6. Save the trained model.

Usage
-----
    python run_sleep_stage_prediction_classical.py [overrides...]

Hydra manages configuration composition.  The config search path defaults to
``config/sleep_stage_prediction_classical``.  All parameters can be
overridden from the command line, e.g.::

    python run_sleep_stage_prediction_classical.py \\
        dataset_config.column_names_mappings.acc_x=accel_x \\
        data_config.feature_extraction.window_sizes='[30,60,120]'
"""

import logging
import os

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from data_loading import load_all_data, load_raw_data
from data_cleaning import clean_and_resample
from feature_extraction import extract_features_for_night
from training import evaluate_model, impute_features, save_model, train_lda

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


# ============================================================================
#  Per-split feature extraction
# ============================================================================

def _extract_split_features(
    file_paths: list[str],
    dataset_config,
    cleaning_config,
    feature_config: dict,
    events_list: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract features for an entire data split (train or val).

    Each file is loaded, processed, and immediately released so that only
    one night's raw DataFrame lives in memory at a time.

    Returns
    -------
    (X, y, feature_names)
    """
    all_X = []
    all_y = []
    feature_names: list[str] = []

    for file_idx, filepath in enumerate(file_paths):
        # 1. Load raw data for this file only
        df = load_raw_data(filepath, dataset_config)

        logger.info(
            "  [%d/%d] %s  (%d rows)",
            file_idx + 1, len(file_paths), filepath, len(df),
        )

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
        X_night, y_night, feat_names = extract_features_for_night(
            df_clean,
            grouped_stages,
            resampling_freq,
            feature_config,
        )

        if X_night.shape[0] == 0:
            logger.warning("  No valid epochs → skipping %s", filepath)
            continue

        # Filter to only labels in events_list
        valid_mask = np.isin(y_night, events_list)
        X_night = X_night[valid_mask]
        y_night = y_night[valid_mask]

        if X_night.shape[0] == 0:
            continue

        all_X.append(X_night)
        all_y.append(y_night)
        if not feature_names:
            feature_names = feat_names

        logger.info(
            "  → %d epochs extracted, %d features",
            X_night.shape[0], X_night.shape[1],
        )

    if not all_X:
        return np.empty((0, 0)), np.empty(0, dtype=str), feature_names

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    return X, y, feature_names


# ============================================================================
#  Main entry point
# ============================================================================

@hydra.main(
    version_base=None,
    config_path="../../config/sleep_stage_prediction_classical",
    config_name="sleep_stage_prediction_classical",
)
def main(cfg: DictConfig) -> None:
    logger.info("Resolved config:\n%s", OmegaConf.to_yaml(cfg))

    dataset_config = cfg.dataset_config
    data_config = cfg.data_config
    output_dir = cfg.get("output_dir", "results/")
    seed = int(cfg.get("seed", 42))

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
    lda_config = OmegaConf.to_container(
        data_config.get("lda_config", DictConfig({})), resolve=True
    )

    # ---- 1. Split data (no DataFrames loaded yet) ----
    logger.info("=== Splitting data ===")
    train_files, val_files = load_all_data(dataset_config, seed=seed)

    # ---- 2. Extract training features ----
    logger.info("=== Extracting training features ===")
    X_train, y_train, feature_names = _extract_split_features(
        train_files, dataset_config, cleaning_config, feature_config, events_list
    )
    logger.info(
        "Training set: %d epochs × %d features", X_train.shape[0], X_train.shape[1]
    )

    if X_train.shape[0] == 0:
        logger.error("No training data after feature extraction – aborting.")
        return

    # ---- 3. Extract validation features ----
    logger.info("=== Extracting validation features ===")
    X_val, y_val, _ = _extract_split_features(
        val_files, dataset_config, cleaning_config, feature_config, events_list
    )
    logger.info(
        "Validation set: %d epochs × %d features",
        X_val.shape[0], X_val.shape[1] if X_val.ndim > 1 else 0,
    )

    # ---- 4. Impute NaN features ----
    impute_strategy = lda_config.get("impute_strategy", "median")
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
