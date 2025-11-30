# notebook.py (cleaned and modular)

import os
import re
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.utils import resample

# ===============================
# Step 1: Load & Preprocess Dataset
# ===============================
BASE_DIR = os.path.dirname(__file__)
CSV_PATH = os.path.join(BASE_DIR, "expeditions.csv")

df = pd.read_csv(CSV_PATH)
df = df[['members', 'season', 'oxygen_used', 'highpoint_metres', 'peak_name']]

# Drop peaks with very few records
peak_counts = df['peak_name'].value_counts()
df = df[df['peak_name'].isin(peak_counts[peak_counts >= 100].index)]

# Handle missing values
df['highpoint_metres'] = df['highpoint_metres'].fillna(df['highpoint_metres'].median())
df = df.dropna(subset=['season', 'peak_name'])

# Clean text in peak_name
df['peak_name'] = df['peak_name'].astype(str).apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x.lower())
)

# Encode oxygen_used
df['oxygen_used'] = df['oxygen_used'].astype(bool).astype(int)
df = df[df['season'] != 'Unknown'].copy()

# Encode season
le_season = LabelEncoder()
df['season'] = le_season.fit_transform(df['season'])

# Feature engineering (group members and altitude)
df['members_group'] = pd.cut(
    df['members'], bins=[0, 5, 10, 20, 100],
    labels=['very small', 'small', 'medium', 'large']
)
df['altitude_group'] = pd.cut(
    df['highpoint_metres'], bins=[0, 5000, 7000, 9000],
    labels=['low', 'medium', 'high']
)

le_group = LabelEncoder()
df['members_group'] = le_group.fit_transform(df['members_group'].astype(str))
df['altitude_group'] = le_group.fit_transform(df['altitude_group'].astype(str))
df.drop(['members', 'highpoint_metres'], axis=1, inplace=True)

# Drop classes with fewer than 6 samples
valid_classes = df['peak_name'].value_counts()[lambda x: x >= 6].index
df = df[df['peak_name'].isin(valid_classes)].reset_index(drop=True)

# Train-test split
le_peak = LabelEncoder()
y = le_peak.fit_transform(df['peak_name'])
X = df.drop('peak_name', axis=1)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# SMOTE balancing
X_train_proc = pd.get_dummies(X_train)
before_counts = dict(Counter(y_train))
target_max = 300
smote_strategy = {k: target_max for k, v in before_counts.items() if v < target_max and v >= 2}
safe_k = max(1, min(min([before_counts[k] for k in smote_strategy.keys()]) - 1, 5))

smote = SMOTE(sampling_strategy=smote_strategy, k_neighbors=safe_k, random_state=42)
X_smote, y_smote = smote.fit_resample(X_train_proc, y_train)

df_resampled = pd.DataFrame(X_smote)
df_resampled['peak_label'] = y_smote

balanced_frames = []
for label, group in df_resampled.groupby('peak_label'):
    if len(group) > target_max:
        group = resample(group, replace=False, n_samples=target_max, random_state=42)
    balanced_frames.append(group)

df_balanced = pd.concat(balanced_frames)
X_final = df_balanced.drop(columns=['peak_label'])
y_final = df_balanced['peak_label']

# ===============================
# Step 2: Content-Based Filtering Setup
# ===============================
cb_features = ['season', 'oxygen_used', 'members_group', 'altitude_group']

scaler = MinMaxScaler()
feature_matrix = scaler.fit_transform(df[cb_features])
feature_df = pd.DataFrame(feature_matrix, columns=cb_features)
feature_df['peak_name'] = df['peak_name'].values
item_profiles = feature_df.groupby('peak_name')[cb_features].mean()

# Mapping dictionaries
season_map = {label.lower(): i for i, label in enumerate(le_season.classes_)}
oxygen_map = {'no': 0, 'yes': 1}
members_map = {'very small': 0, 'small': 1, 'medium': 2, 'large': 3}
altitude_map = {'low': 0, 'medium': 1, 'high': 2}

# ===============================
# Step 3: Functions
# ===============================
def user_input_to_vector(user_input):
    """Convert user input dict into feature vector."""
    vector = [
        season_map.get(user_input['season'].lower(), -1),
        oxygen_map.get(user_input['oxygen_used'].lower(), -1),
        members_map.get(user_input['members'].lower(), -1),
        altitude_map.get(user_input['altitude'].lower(), -1),
    ]
    if -1 in vector:
        raise ValueError("Invalid user input provided.")
    return np.array(vector).reshape(1, -1)


def recommend_cbf_from_vector(input_vector, top_n=5):
    """Return top-N peaks using content-based similarity."""
    input_df = pd.DataFrame(input_vector, columns=cb_features)
    input_scaled = scaler.transform(input_df)
    similarities = cosine_similarity(input_scaled, item_profiles)[0]

    similarity_scores = pd.Series(similarities, index=item_profiles.index)

    # Penalize overly common peaks
    peak_counts = df['peak_name'].value_counts()
    penalty = peak_counts / peak_counts.max()
    penalty_factor = 0.2
    similarity_scores -= penalty_factor * penalty.reindex(similarity_scores.index).fillna(0)

    # Small randomness for diversity
    similarity_scores += np.random.uniform(0, 0.02, size=len(similarity_scores))

    return similarity_scores.sort_values(ascending=False).head(top_n)

# ===============================
# Step 4: Run only for debugging
# ===============================
if __name__ == "__main__":
    sample_input = {
        'season': 'spring',
        'oxygen_used': 'yes',
        'members': 'small',
        'altitude': 'medium'
    }
    vec = user_input_to_vector(sample_input)
    print("User vector:", vec)
    print("\nTop 5 Recommendations:")
    print(recommend_cbf_from_vector(vec, top_n=5))
