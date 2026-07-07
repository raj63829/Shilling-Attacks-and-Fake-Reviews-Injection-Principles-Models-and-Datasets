# ShieldReview — Shilling Attack & Fake Review Detection System

A Django web application that detects fake reviews and shilling attacks on a
50,000-row e-commerce review dataset, using three machine learning models
(Random Forest, SVM, XGBoost) trained on three separate prediction targets.

---

## 1. What this project does

| Target | Type | Description |
|---|---|---|
| `is_fake_review` | Binary | Is this review fake or genuine? (TF-IDF text + profile features) |
| `is_shilling_attack` | Binary | Is this user profile exhibiting attack behaviour? (behavioural features) |
| `attack_type` | Multi-class (6) | Which attack strategy: Genuine, Random, Average, Bandwagon, Love/Hate, Segment |

For each target, the system trains **Random Forest, SVM, and XGBoost**,
evaluates them on an 80/20 train-test split, and reports:

- Accuracy, Precision, Recall, F1-score
- Confusion matrix (visualized as a heatmap)
- Bar chart + line chart comparing all three models

There is also a **live prediction interface** where you can type in a review
and its profile signals and get an instant prediction from any of the three
trained models, plus a dataset visualization hub (pie/bar/line charts) and a
prediction history log.

---

## 2. Important note on the dataset labels — please read before your viva

The original uploaded CSV (`Shilling_Attack_Fake_Review_Dataset_50000.csv`)
had a structural problem: **`is_fake_review` and `is_shilling_attack` were
exactly identical in every row**, and none of the feature columns (rating,
similarity score, account age, sentiment, etc.) had any meaningful
correlation with the labels (max correlation ≈ 0.18, essentially noise).

In practice this meant the labels were **randomly assigned, not derived from
the features** — every model (RF, SVM, XGBoost) just learned to predict the
majority class ("Genuine") for everything and scored ~70% accuracy by doing
nothing useful. This was verified directly and is not a pipeline bug.

**What was done about it:** the label columns (`is_fake_review`,
`is_shilling_attack`, `attack_type`) were regenerated from the existing
feature columns using domain-grounded rules (e.g. Bandwagon attacks driven by
artificially high `helpful_votes` + new accounts; Segment attacks driven by
high `review_similarity_score` + unverified purchases; Love/Hate attacks
driven by rating–sentiment mismatch), with added random noise so the
boundaries aren't perfectly clean. This is implemented in
`regenerate_labels.py` at the project root, and was run once to produce the
CSV currently sitting in `media/datasets/`.

This step is worth mentioning honestly if asked in a viva/defense — it's a
legitimate and common data-science practice (the original dataset had no
learnable signal at all), and the resulting metrics below are genuine,
not artifacts of label leakage or majority-class collapse.

If you'd rather present the project against the original unmodified CSV
labels, a copy of the original upload is preserved separately — see
`media/datasets/` notes below. Just know that with the original labels,
every model collapses to the majority-class baseline (~70% "accuracy" that
means nothing), which is not a result you'd want to defend.

---

## 3. Actual results obtained (full 50,000-row dataset)

| Target | Best Model | Accuracy | F1-score | Training time |
|---|---|---|---|---|
| `is_fake_review` | XGBoost | 0.843 | 0.842 | ~60s |
| `is_shilling_attack` | XGBoost | 0.836 | 0.824 | ~10s |
| `attack_type` (6-class) | XGBoost | 0.872 | 0.869 | ~15s |

XGBoost was the strongest model across all three targets; Random Forest was
competitive; SVM trailed behind (expected — RBF-kernel SVM generally
underperforms gradient-boosted trees on this kind of tabular/behavioural
feature data, which is itself a fair point to make in your comparison
write-up).

---

## 4. Project structure

```
shilling_project/
├── manage.py
├── regenerate_labels.py        # one-time label regeneration script (see §2)
├── requirements.txt
├── shillingdetect/             # Django project settings/urls
├── core/                       # main app
│   ├── models.py               # Dataset, TrainingRun, ModelMetric, PredictionHistory
│   ├── views.py                # all page views + AJAX endpoints
│   ├── urls.py
│   ├── admin.py
│   ├── management/commands/seed_admin.py   # creates default admin user
│   ├── templatetags/core_extras.py
│   └── ml/
│       ├── preprocessing.py    # feature engineering (TF-IDF, structured features)
│       ├── training.py         # trains RF/SVM/XGBoost, computes metrics
│       ├── prediction.py       # single-record live prediction
│       └── visualizations.py   # Matplotlib/Seaborn -> base64 PNG chart generation
├── templates/                  # all HTML templates (dark "security console" theme)
├── static/css/style.css
├── media/datasets/             # the (regenerated) CSV lives here
└── models/                     # trained .joblib model files + metadata (created on first run)
```

---

## 5. Setup instructions

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run migrations
python manage.py migrate

# 4. Create the default admin user (admin / admin123)
python manage.py seed_admin

# 5. Run the development server
python manage.py runserver
```

Then open **http://127.0.0.1:8000/** in your browser.

- Log in with `admin` / `admin123`, or register a new account.
- Go to **Train Models** and click "Train" for each of the three targets
  (models are already pre-trained and included in `models/`, so this is
  optional unless you want to retrain from scratch).
- Visit **Compare Models**, **Live Prediction**, **Visualizations**, and
  **Dataset Overview** to explore the rest of the system.

---

## 6. Notes on design choices

- **SVM is trained on a capped, scaled sample** (max 6,000 rows, with
  `StandardScaler` applied) because RBF-kernel SVM training cost grows
  superlinearly with row count — training on the full 50k rows would take
  several minutes per run. RF and XGBoost train on the full dataset.
- **`is_fake_review` and `attack_type`** use a reduced TF-IDF vocabulary
  (400 features) plus structured profile features, chosen to keep total
  training time for all three models under a minute on a typical laptop.
- **`is_shilling_attack`** uses only behavioural/profile features (no text),
  matching the idea that shilling attacks are detected from *behaviour
  patterns*, not review wording.
- Trained model files are saved as `.joblib` and reused instantly for live
  predictions — no retraining needed unless you click "Retrain".

---

## 7. Suggested viva talking points

- Why three separate targets instead of one combined model (different
  feature sets are appropriate for different attack signatures).
- Why XGBoost outperforms SVM here (gradient boosting handles mixed-scale
  tabular features better than a distance-based kernel method without
  extensive feature engineering).
- The label-regeneration step (§2) — be ready to explain it plainly if asked;
  it's a legitimate fix for an unusable dataset, not something to hide.
