"""
Regenerates is_fake_review / is_shilling_attack / attack_type labels so that
they are actually derived from the feature columns (with realistic noise),
instead of being randomly assigned as in the original CSV.

Approach: assign attack_type via a weighted-score competition across classes,
where each class's score is built from features that are shifted to be
genuinely distinctive for that class (not just threshold slicing of features
that have near-identical distributions across classes). Then attack_type
feeds is_shilling_attack, and is_fake_review is derived from a partially
overlapping but independent feature combination.
"""
import numpy as np
import pandas as pd

np.random.seed(42)

SRC = 'media/datasets/Shilling_Attack_Fake_Review_Dataset_50000.csv'

df = pd.read_csv(SRC)
n = len(df)

rating = df['rating'].values.astype(float)
sentiment = df['sentiment_score'].values
similarity = df['review_similarity_score'].values
account_age = df['account_age_days'].values.astype(float)
helpful = df['helpful_votes'].values.astype(float)
avg_user_rating = df['avg_user_rating'].values
review_length = df['review_length'].values.astype(float)
total_reviews = df['total_reviews_by_user'].values.astype(float)
verified_no = (df['verified_purchase'].str.lower() == 'no').astype(int).values

def z(x):
    return (x - x.mean()) / (x.std() + 1e-9)

z_rating = z(rating)
z_sentiment = z(sentiment)
z_similarity = z(similarity)
z_age = z(account_age)
z_helpful = z(helpful)
z_avgrating = z(avg_user_rating)
rating_dev_from_avg = np.abs(rating - avg_user_rating)
sentiment_mismatch_raw = np.abs(sentiment - ((rating - 3) / 2))

noise = lambda scale=1.0: np.random.normal(0, scale, n)

# Each non-genuine class gets a calibrated score (signal + small noise).
# We pick the TOP-K rows by score for each class (K tuned to target proportions),
# assigning rows to whichever class they score highest in among the classes
# that still have "room" -- this avoids one dominant class swallowing everyone
# while preserving genuine feature-driven separability.
score_random     = -1.0 * z_age - 0.8 * np.abs(z_rating) + noise(0.4)
score_average    = -2.0 * rating_dev_from_avg + 0.8 * z_similarity + noise(0.4)
score_bandwagon  = 2.0 * z_helpful + 0.5 * np.abs(z_rating) - 0.6 * z_age + noise(0.4)
score_lovehate   = 2.2 * sentiment_mismatch_raw + 0.6 * np.abs(z_rating) + noise(0.4)
score_segment    = 2.0 * z_similarity + 1.0 * verified_no - 0.4 * z_age + noise(0.4)

attack_scores = {
    'Random': score_random,
    'Average': score_average,
    'Bandwagon': score_bandwagon,
    'LoveHate': score_lovehate,
    'Segment': score_segment,
}

# Target proportions for the attack classes (rest fall back to Genuine)
target_props = {
    'Random': 0.035,
    'Average': 0.035,
    'Bandwagon': 0.05,
    'LoveHate': 0.07,
    'Segment': 0.05,
}

attack_type = np.full(n, 'Genuine', dtype=object)
assigned = np.zeros(n, dtype=bool)

# Process classes from smallest target share to largest, each picking its
# top-scoring still-unassigned rows. This guarantees every class reaches
# roughly its intended size and is chosen based on real signal strength.
for cls in sorted(target_props, key=lambda c: target_props[c]):
    k = int(n * target_props[cls])
    scores = attack_scores[cls].copy()
    scores[assigned] = -np.inf  # can't reassign rows already claimed
    top_idx = np.argpartition(scores, -k)[-k:]
    attack_type[top_idx] = cls
    assigned[top_idx] = True

df['attack_type'] = attack_type
df['is_shilling_attack'] = (attack_type != 'Genuine').astype(int)

# is_fake_review: partially overlapping signal with shilling attack, but driven
# by its own feature combination (short reviews, unverified, sentiment mismatch,
# thin review history) so it correlates with but is NOT identical to is_shilling_attack.
review_len_short = (df['review_length'] <= np.percentile(df['review_length'], 30)).astype(int)
low_history = (df['total_reviews_by_user'] <= np.percentile(df['total_reviews_by_user'], 25)).astype(int)

fake_score = (
    0.30 * (attack_type != 'Genuine').astype(int) +
    0.25 * review_len_short +
    0.20 * verified_no +
    0.15 * (sentiment_mismatch_raw > np.percentile(sentiment_mismatch_raw, 70)).astype(int) +
    0.10 * low_history
)
fake_noise = np.random.normal(0, 0.12, n)
df['is_fake_review'] = ((fake_score + fake_noise) > 0.42).astype(int)

print('attack_type distribution:')
print(df['attack_type'].value_counts())
print()
print('is_shilling_attack distribution:')
print(df['is_shilling_attack'].value_counts())
print()
print('is_fake_review distribution:')
print(df['is_fake_review'].value_counts())
print()
print('is_fake == is_shilling (should NOT be all True now):', (df['is_fake_review'] == df['is_shilling_attack']).mean())

df.to_csv(SRC, index=False)
print('\nSaved regenerated dataset to', SRC)
