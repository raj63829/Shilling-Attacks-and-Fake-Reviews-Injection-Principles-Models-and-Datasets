"""
Preprocessing utilities for the Shilling Attack & Fake Review Detection System.

This module is responsible for:
- Loading the raw dataset
- Cleaning text
- Encoding categorical fields
- Building the feature matrix used by all three prediction targets
"""

import re
import string
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

from django.conf import settings

import nltk
from nltk.corpus import stopwords

# Safe setup of stopwords
try:
    stop_words = set(stopwords.words('english'))
except LookupError:
    try:
        nltk.download('stopwords', quiet=True)
        stop_words = set(stopwords.words('english'))
    except Exception:
        # Fallback list of common stopwords if download fails
        stop_words = {'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 'your', 'yours', 
                      'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', 'her', 'hers', 
                      'herself', 'it', 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 
                      'what', 'which', 'who', 'whom', 'this', 'that', 'these', 'those', 'am', 'is', 'are', 
                      'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 
                      'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 
                      'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 
                      'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 
                      'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 
                      'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 
                      'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 
                      'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', 'should', 'now'}

DATASET_PATH = Path(settings.MEDIA_ROOT) / 'datasets' / 'Shilling_Attack_Fake_Review_Dataset_50000.csv'
MODELS_DIR = Path(settings.MODELS_ROOT)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Numeric / structured features used for the shilling-attack & attack-type
# classifiers (these are profile/behavioural signals, not text).
STRUCTURED_FEATURES = [
    'rating',
    'review_length',
    'sentiment_score',
    'helpful_votes',
    'account_age_days',
    'total_reviews_by_user',
    'avg_user_rating',
    'review_similarity_score',
    'verified_purchase_enc',
]

TEXT_COLUMN = 'review_text'


def clean_text(text: str) -> str:
    """Lowercase, strip punctuation/digits, filter stopwords, collapse whitespace."""
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'http\S+', ' ', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\d+', ' ', text)
    words = text.split()
    # Explicit stopword removal using NLTK
    words = [w for w in words if w not in stop_words]
    text = ' '.join(words)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_raw_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    df = df.dropna(subset=['review_text', 'rating'])
    df['review_text_clean'] = df[TEXT_COLUMN].apply(clean_text)
    df['verified_purchase_enc'] = (df['verified_purchase'].str.strip().str.lower() == 'yes').astype(int)
    return df


def build_structured_matrix(df: pd.DataFrame) -> np.ndarray:
    """Return the numeric feature matrix (no text) for a dataframe."""
    return df[STRUCTURED_FEATURES].astype(float).values


def get_or_fit_tfidf(df: pd.DataFrame, max_features: int = 400, refit: bool = False) -> TfidfVectorizer:
    """Fit (or load) a TF-IDF vectorizer over the cleaned review text."""
    vec_path = MODELS_DIR / 'tfidf_vectorizer.joblib'
    if vec_path.exists() and not refit:
        return joblib.load(vec_path)

    if df is None:
        raise FileNotFoundError(
            'TF-IDF vectorizer has not been trained yet. Train the "Fake Review Detection" '
            'or "Attack Type Classification" model first.'
        )

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        stop_words='english',
        ngram_range=(1, 2),
        min_df=3,
    )
    vectorizer.fit(df['review_text_clean'])
    joblib.dump(vectorizer, vec_path)
    return vectorizer


def get_or_fit_label_encoder(series: pd.Series, name: str, refit: bool = False) -> LabelEncoder:
    enc_path = MODELS_DIR / f'label_encoder_{name}.joblib'
    if enc_path.exists() and not refit:
        return joblib.load(enc_path)

    le = LabelEncoder()
    le.fit(series)
    joblib.dump(le, enc_path)
    return le


def build_features_for_target(df: pd.DataFrame, target: str, refit: bool = False):
    """
    Build (X, y, label_encoder_or_None) for the given target.

    target in {'is_fake_review', 'is_shilling_attack', 'attack_type'}

    - is_fake_review:      text (TF-IDF) + a few structured signals -> binary
    - is_shilling_attack:  structured behavioural features only      -> binary
    - attack_type:         structured features + text                -> multi-class
    """
    structured = build_structured_matrix(df)

    if target == 'is_fake_review':
        tfidf = get_or_fit_tfidf(df, refit=refit)
        text_features = tfidf.transform(df['review_text_clean']).toarray()
        X = np.hstack([text_features, structured])
        y = df['is_fake_review'].astype(int).values
        return X, y, None

    if target == 'is_shilling_attack':
        # behavioural-profile signals only, mirrors the doc's Target 2 feature set
        cols = ['rating', 'avg_user_rating', 'helpful_votes', 'review_similarity_score', 'account_age_days']
        X = df[cols].astype(float).values
        y = df['is_shilling_attack'].astype(int).values
        return X, y, None

    if target == 'attack_type':
        le = get_or_fit_label_encoder(df['attack_type'], 'attack_type', refit=refit)
        y = le.transform(df['attack_type'])
        X = structured
        return X, y, le

    raise ValueError(f"Unknown target: {target}")


def class_distribution(df: pd.DataFrame) -> dict:
    return {
        'attack_type': df['attack_type'].value_counts().to_dict(),
        'is_fake_review': df['is_fake_review'].value_counts().to_dict(),
        'is_shilling_attack': df['is_shilling_attack'].value_counts().to_dict(),
        'category': df['category'].value_counts().to_dict(),
        'device_type': df['device_type'].value_counts().to_dict(),
    }
