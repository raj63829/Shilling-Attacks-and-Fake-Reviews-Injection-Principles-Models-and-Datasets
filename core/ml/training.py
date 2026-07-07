"""
Training pipeline: trains Random Forest, SVM, and XGBoost for a given target,
computes evaluation metrics + confusion matrix, and persists the trained
models to disk via joblib so the prediction views can reuse them instantly.
"""

import json
import time
from pathlib import Path

import joblib
import numpy as np
from django.conf import settings

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
from xgboost import XGBClassifier

from .preprocessing import load_raw_dataset, build_features_for_target

MODELS_DIR = Path(settings.MODELS_ROOT)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

def get_model_builders(target: str):
    """Returns model builders with class balancing tuned for the target's class distribution."""
    use_balanced = target in ('attack_type', 'is_shilling_attack')
    rf_weight = 'balanced_subsample' if use_balanced else None
    svm_weight = 'balanced' if use_balanced else None
    # TF-IDF-backed target has many sparse dimensions; shallower trees train
    # much faster without meaningfully hurting accuracy on this feature set.
    rf_depth = 12 if target == 'is_fake_review' else 12
    rf_estimators = 80 if target == 'is_fake_review' else 100
    xgb_estimators = 80 if target == 'is_fake_review' else 150

    return {
        'RandomForest': lambda: RandomForestClassifier(
            n_estimators=rf_estimators, max_depth=rf_depth, random_state=42, n_jobs=-1,
            class_weight=rf_weight,
        ),
        'SVM': lambda: SVC(kernel='rbf', random_state=42, class_weight=svm_weight),
        'XGBoost': lambda: XGBClassifier(
            n_estimators=xgb_estimators, max_depth=6, learning_rate=0.15,
            random_state=42, eval_metric='logloss', n_jobs=-1
        ),
    }


# Kept for any external references; resolved per-target inside training functions.
MODEL_BUILDERS = get_model_builders('is_fake_review')


def _metrics_multiclass_safe(y_true, y_pred):
    """precision/recall/f1 with weighted averaging works for binary and multiclass alike."""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


SVM_MAX_TRAIN_ROWS = 6000  # SVM scales poorly with n; cap its training set for responsiveness


def train_all_models_for_target(target: str, sample_size: int = None, progress_callback=None):
    """
    Trains RandomForest, SVM, and XGBoost for the given target.

    Returns a dict:
    {
        'target': target,
        'label_names': [...] or None,
        'results': {
            'RandomForest': {accuracy, precision, recall, f1_score, confusion_matrix, training_time_seconds},
            'SVM': {...},
            'XGBoost': {...},
        },
        'best_model': 'RandomForest',
    }
    Also saves each trained model + scaler to MODELS_DIR as <target>_<model_name>.joblib

    Note: SVM is capped at SVM_MAX_TRAIN_ROWS training rows (still evaluated on
    the full test split) because SVC's training cost grows superlinearly with
    row count and would otherwise make this endpoint impractically slow.
    """
    df = load_raw_dataset()
    if sample_size:
        df = df.sample(n=min(sample_size, len(df)), random_state=42)

    X, y, label_encoder = build_features_for_target(df, target, refit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    label_names = list(label_encoder.classes_) if label_encoder is not None else ['Genuine/Normal', 'Fake/Attack']

    model_builders = get_model_builders(target)
    results = {}
    best_name, best_f1 = None, -1

    for idx, (name, builder) in enumerate(model_builders.items()):
        if progress_callback:
            progress_callback(name, idx, len(model_builders))

        # SVM gets a row-capped, stratified training subsample for speed,
        # and standardized features since RBF-kernel SVM is highly scale-sensitive.
        if name == 'SVM':
            if len(X_train) > SVM_MAX_TRAIN_ROWS:
                X_train_use, _, y_train_use, _ = train_test_split(
                    X_train, y_train,
                    train_size=SVM_MAX_TRAIN_ROWS, random_state=42, stratify=y_train
                )
            else:
                X_train_use, y_train_use = X_train, y_train

            scaler = StandardScaler()
            X_train_use = scaler.fit_transform(X_train_use)
            X_test_use = scaler.transform(X_test)
            joblib.dump(scaler, MODELS_DIR / f'{target}_SVM_scaler.joblib')
        else:
            X_train_use, y_train_use = X_train, y_train
            X_test_use = X_test

        start = time.time()
        model = builder()
        model.fit(X_train_use, y_train_use)
        elapsed = time.time() - start

        y_pred = model.predict(X_test_use)
        metrics = _metrics_multiclass_safe(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred).tolist()

        results[name] = {
            **metrics,
            'confusion_matrix': cm,
            'training_time_seconds': elapsed,
        }

        if metrics['f1_score'] > best_f1:
            best_f1 = metrics['f1_score']
            best_name = name

        # persist the trained model
        model_path = MODELS_DIR / f'{target}_{name}.joblib'
        joblib.dump(model, model_path)

    # persist metadata (label names, feature dim) for prediction-time use
    meta_path = MODELS_DIR / f'{target}_meta.json'
    with open(meta_path, 'w') as f:
        json.dump({
            'label_names': label_names,
            'feature_dim': X.shape[1],
            'best_model': best_name,
        }, f)

    return {
        'target': target,
        'label_names': label_names,
        'results': results,
        'best_model': best_name,
    }


def load_trained_model(target: str, model_name: str):
    path = MODELS_DIR / f'{target}_{model_name}.joblib'
    if not path.exists():
        return None
    return joblib.load(path)


def load_svm_scaler(target: str):
    path = MODELS_DIR / f'{target}_SVM_scaler.joblib'
    if not path.exists():
        return None
    return joblib.load(path)


def load_meta(target: str):
    path = MODELS_DIR / f'{target}_meta.json'
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def models_exist_for_target(target: str) -> bool:
    return all((MODELS_DIR / f'{target}_{name}.joblib').exists() for name in MODEL_BUILDERS)
