"""
Single-record prediction pipeline used by the "Live Prediction" interface.
Builds the exact same feature representation used at training time for a
single user-submitted review + profile, then runs it through the chosen
trained model.
"""

import numpy as np
import joblib
from pathlib import Path
from django.conf import settings

from .preprocessing import clean_text, get_or_fit_tfidf, get_or_fit_label_encoder
from .training import load_trained_model, load_meta, load_svm_scaler

MODELS_DIR = Path(settings.MODELS_ROOT)


def _structured_vector(payload: dict) -> list:
    return [
        float(payload['rating']),
        float(payload['review_length']),
        float(payload['sentiment_score']),
        float(payload['helpful_votes']),
        float(payload['account_age_days']),
        float(payload['total_reviews_by_user']),
        float(payload['avg_user_rating']),
        float(payload['review_similarity_score']),
        1.0 if str(payload.get('verified_purchase', 'No')).lower() == 'yes' else 0.0,
    ]


def predict_single(payload: dict, model_name: str = 'RandomForest') -> dict:
    """
    payload keys expected:
        review_text, rating, review_length, sentiment_score, verified_purchase,
        helpful_votes, account_age_days, total_reviews_by_user, avg_user_rating,
        review_similarity_score

    Returns dict with predictions for all three targets using the requested model_name
    (falls back gracefully if a given target/model combo hasn't been trained yet).
    """
    output = {
        'is_fake_review': None,
        'is_shilling_attack': None,
        'attack_type': None,
        'model_used': model_name,
        'errors': [],
    }

    cleaned = clean_text(payload.get('review_text', ''))
    structured = np.array(_structured_vector(payload)).reshape(1, -1)

    # --- Target 1: is_fake_review (TF-IDF text + structured) ---
    try:
        tfidf = get_or_fit_tfidf(None, refit=False)
        text_vec = tfidf.transform([cleaned]).toarray()
        X_fake = np.hstack([text_vec, structured])
        model_fake = load_trained_model('is_fake_review', model_name)
        if model_fake is not None:
            if model_name == 'SVM':
                scaler = load_svm_scaler('is_fake_review')
                if scaler is not None:
                    X_fake = scaler.transform(X_fake)
            pred = model_fake.predict(X_fake)[0]
            output['is_fake_review'] = int(pred)
        else:
            output['errors'].append('is_fake_review model not trained yet')
    except Exception as e:
        output['errors'].append(f'is_fake_review: {e}')

    # --- Target 2: is_shilling_attack (structured behavioural only) ---
    try:
        cols_order = ['rating', 'avg_user_rating', 'helpful_votes', 'review_similarity_score', 'account_age_days']
        X_shill = np.array([[float(payload[c]) for c in cols_order]])
        model_shill = load_trained_model('is_shilling_attack', model_name)
        if model_shill is not None:
            if model_name == 'SVM':
                scaler = load_svm_scaler('is_shilling_attack')
                if scaler is not None:
                    X_shill = scaler.transform(X_shill)
            pred = model_shill.predict(X_shill)[0]
            output['is_shilling_attack'] = int(pred)
        else:
            output['errors'].append('is_shilling_attack model not trained yet')
    except Exception as e:
        output['errors'].append(f'is_shilling_attack: {e}')

    # --- Target 3: attack_type (structured features, multi-class) ---
    try:
        X_attack = structured  # matches build_features_for_target's structured-only choice for this target
        model_attack = load_trained_model('attack_type', model_name)
        meta = load_meta('attack_type')
        if model_attack is not None and meta is not None:
            if model_name == 'SVM':
                scaler = load_svm_scaler('attack_type')
                if scaler is not None:
                    X_attack = scaler.transform(X_attack)
            pred_idx = model_attack.predict(X_attack)[0]
            label_names = meta['label_names']
            output['attack_type'] = label_names[int(pred_idx)]
        else:
            output['errors'].append('attack_type model not trained yet')
    except Exception as e:
        output['errors'].append(f'attack_type: {e}')

    return output
