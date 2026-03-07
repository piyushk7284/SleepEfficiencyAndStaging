"""
LDA Training & Evaluation Module
==================================

Trains a ``sklearn.discriminant_analysis.LinearDiscriminantAnalysis`` model
on the extracted features and evaluates on the validation set.
"""

import logging
import os

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
)
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)


# ============================================================================
#  Pre-processing helpers
# ============================================================================

def impute_features(
    X_train: np.ndarray,
    X_val: np.ndarray,
    strategy: str = "median",
) -> tuple[np.ndarray, np.ndarray]:
    """Replace NaN values with column-wise statistics computed on training data.

    Parameters
    ----------
    X_train, X_val : np.ndarray
        Feature matrices (may contain NaN).
    strategy : str
        Imputation strategy (``"mean"``, ``"median"``, ``"most_frequent"``).

    Returns
    -------
    (X_train_filled, X_val_filled)
    """
    imputer = SimpleImputer(strategy=strategy)
    X_train_filled = imputer.fit_transform(X_train)
    X_val_filled = imputer.transform(X_val)
    return X_train_filled, X_val_filled


# ============================================================================
#  Training
# ============================================================================

def train_lda(
    X_train: np.ndarray,
    y_train: np.ndarray,
    lda_config: dict | None = None,
) -> LinearDiscriminantAnalysis:
    """Fit an LDA classifier.

    Parameters
    ----------
    X_train : np.ndarray, shape (N, F)
    y_train : np.ndarray, shape (N,)
    lda_config : dict, optional
        Keys passed to ``LinearDiscriminantAnalysis``:
        - ``solver`` : str (default ``"svd"``)
        - ``shrinkage`` : str | float | None (default ``None``)
        - ``n_components`` : int | None (default ``None``)
        - ``impute_strategy`` : str (default ``"median"``)

    Returns
    -------
    LinearDiscriminantAnalysis
        Fitted model.
    """
    if lda_config is None:
        lda_config = {}

    solver = lda_config.get("solver", "svd")
    shrinkage = lda_config.get("shrinkage", None)
    n_components = lda_config.get("n_components", None)

    # sklearn expects shrinkage=None for solver='svd'
    if solver == "svd" and shrinkage is not None:
        logger.warning(
            "shrinkage is not supported with solver='svd'; ignoring."
        )
        shrinkage = None

    model = LinearDiscriminantAnalysis(
        solver=solver,
        shrinkage=shrinkage,
        n_components=n_components,
    )

    logger.info(
        "Training LDA (solver=%s, shrinkage=%s, n_components=%s) on %d samples, %d features",
        solver, shrinkage, n_components, X_train.shape[0], X_train.shape[1],
    )

    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    logger.info("Training accuracy: %.4f", train_acc)

    return model


# ============================================================================
#  Evaluation
# ============================================================================

def evaluate_model(
    model: LinearDiscriminantAnalysis,
    X_val: np.ndarray,
    y_val: np.ndarray,
    events_list: list[str] | None = None,
) -> dict:
    """Evaluate the LDA model on validation data.

    Parameters
    ----------
    model : LinearDiscriminantAnalysis
    X_val : np.ndarray, shape (N, F)
    y_val : np.ndarray, shape (N,)
    events_list : list[str], optional
        Ordered label names for the classification report.

    Returns
    -------
    dict
        Contains ``accuracy``, ``kappa``, ``confusion_matrix``, and
        ``classification_report`` (as a string).
    """
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    kappa = cohen_kappa_score(y_val, y_pred)
    cm = confusion_matrix(y_val, y_pred, labels=events_list)
    report = classification_report(
        y_val, y_pred, labels=events_list, zero_division=0
    )

    logger.info("Validation accuracy : %.4f", acc)
    logger.info("Cohen's kappa       : %.4f", kappa)
    logger.info("Confusion matrix:\n%s", cm)
    logger.info("Classification report:\n%s", report)

    return {
        "accuracy": acc,
        "kappa": kappa,
        "confusion_matrix": cm,
        "classification_report": report,
    }


# ============================================================================
#  Persistence
# ============================================================================

def save_model(model, output_path: str) -> None:
    """Serialise the trained model to disk using joblib."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    joblib.dump(model, output_path)
    logger.info("Model saved → %s", output_path)
