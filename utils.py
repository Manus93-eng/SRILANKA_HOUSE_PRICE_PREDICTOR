"""
Shared utilities for the Sri Lanka House Price Predictor Streamlit app.

This is the single source of truth for feature engineering logic. Both the
Predictor and Dashboard pages import from here so the exact transformations
used to train the model (town grouping, title keyword flags, floor extraction)
never drift out of sync between pages.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "houses_merged.csv"
MODEL_PATH = BASE_DIR / "model" / "xgb_model.json"

# Towns kept as their own one-hot category during training (>= 30 listings).
# Anything not in this list gets grouped into "Other" -- must match training exactly.
COMMON_TOWNS = [
    'Piliyandala', 'Negombo', 'Athurugiriya', 'Battaramulla', 'Malabe', 'Kottawa',
    'Nugegoda', 'Talawatugoda', 'Boralesgamuwa', 'Homagama', 'Dehiwala',
    'Pannipitiya', 'Maharagama', 'Kotte', 'Kadawatha', 'Gampaha City',
    'Wellampitiya', 'Rajagiriya', 'Moratuwa', 'Ja-Ela', 'Mount Lavinia',
    'Wattala', 'Kesbewa', 'Ratmalana', 'Nawala', 'Colombo 6', 'Colombo 7',
    'Kandy City', 'Kiribathgoda', 'Colombo 5', 'Kandana', 'Panadura',
    'Kaduwela', 'Kurunegala City', 'Ragama', 'Kelaniya', 'Kolonnawa',
    'Colombo 4', 'Nittambuwa', 'Colombo 3', 'Bandaragama', 'Horana',
    'Delgoda', 'Kohuwala',
]

# Final feature column order used at training time -- the model expects
# columns in exactly this order.
FEATURE_COLUMNS = [
    'bedrooms', 'bathrooms', 'is_member', 'is_verified',
    'land_size_perches', 'house_size_sqft',
    'title_luxury', 'title_brand_new', 'title_modern', 'title_gated',
    'floors_extracted',
] + [f"town_{t}" for t in sorted(COMMON_TOWNS) if t != COMMON_TOWNS[0]]
# NOTE: actual drop-first column is determined dynamically below via
# build_town_dummy_columns() to guarantee an exact match with training --
# see load_feature_columns() for the authoritative list loaded from disk.


def word_to_floor_count(text: str) -> float:
    """Extract number of floors mentioned in a title, e.g. 'two storey' -> 2."""
    word_to_num = {
        'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
        'single': 1, 'double': 2,
    }
    if not text:
        return np.nan
    t = text.lower()
    m = re.search(r'(\d+)\s*-?\s*stor', t)
    if m:
        return float(m.group(1))
    for word, num in word_to_num.items():
        if re.search(rf'\b{word}\b\s*-?\s*stor', t):
            return float(num)
    return np.nan


@st.cache_resource
def load_model():
    """Load the trained XGBoost model (full, un-pruned: all 500 trees)."""
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model


@st.cache_resource
def load_feature_columns():
    """
    Recreate the exact training-time feature column order by re-running the
    same feature engineering used in model_v3 on the merged dataset. This
    guarantees the live app's column order can never silently drift from
    what the model was actually trained on.
    """
    df = build_training_frame()
    feature_cols_base = [
        'bedrooms', 'bathrooms', 'is_member', 'is_verified',
        'land_size_perches', 'house_size_sqft',
        'title_luxury', 'title_brand_new', 'title_modern', 'title_gated',
        'floors_extracted',
    ]
    town_dummies = pd.get_dummies(df['town_grouped'], prefix='town', drop_first=True)
    columns = feature_cols_base + list(town_dummies.columns)
    return columns


@st.cache_data
def load_raw_data():
    """Load the merged houses dataset (used by both pages)."""
    return pd.read_csv(DATA_PATH)


def build_training_frame():
    """
    Reproduce the exact v3 feature engineering pipeline on the raw merged
    data. Used both to recover the canonical feature column order and to
    power the Dashboard's charts.
    """
    df = load_raw_data().copy()
    df = df.dropna(subset=['land_size_perches', 'house_size_sqft']).copy()
    df['is_member'] = df['is_member'].fillna(False).astype(bool)

    title_lower = df['title'].str.lower()
    df['title_luxury'] = title_lower.str.contains('luxury', na=False)
    df['title_brand_new'] = title_lower.str.contains(
        'brand new|newly built', na=False, regex=True
    )
    df['title_modern'] = title_lower.str.contains('modern', na=False)
    df['title_gated'] = title_lower.str.contains('gated', na=False)
    df['floors_extracted'] = title_lower.apply(word_to_floor_count)

    df['town_grouped'] = df['town'].apply(
        lambda t: t if t in COMMON_TOWNS else 'Other'
    )
    return df


def build_feature_row(
    bedrooms: int,
    bathrooms: int,
    land_size_perches: float,
    house_size_sqft: float,
    town: str,
    is_member: bool,
    is_verified: bool,
    title_luxury: bool,
    title_brand_new: bool,
    title_modern: bool,
    title_gated: bool,
    floors: float,
) -> pd.DataFrame:
    """
    Build a single-row DataFrame matching the model's expected feature
    columns exactly, from user-facing inputs collected on the Predictor page.
    """
    feature_columns = load_feature_columns()

    town_grouped = town if town in COMMON_TOWNS else 'Other'

    row = {col: 0 for col in feature_columns}
    row['bedrooms'] = bedrooms
    row['bathrooms'] = bathrooms
    row['is_member'] = int(is_member)
    row['is_verified'] = int(is_verified)
    row['land_size_perches'] = land_size_perches
    row['house_size_sqft'] = house_size_sqft
    row['title_luxury'] = int(title_luxury)
    row['title_brand_new'] = int(title_brand_new)
    row['title_modern'] = int(title_modern)
    row['title_gated'] = int(title_gated)
    row['floors_extracted'] = floors if floors else np.nan

    town_col = f"town_{town_grouped}"
    if town_col in row:
        row[town_col] = 1
    # if town_grouped is the dropped reference category, all town_ columns
    # stay 0, which correctly represents that category under drop_first=True

    return pd.DataFrame([row], columns=feature_columns)


def predict_price(feature_row: pd.DataFrame) -> float:
    """Run the model and convert the log-price prediction back to Rupees."""
    model = load_model()
    log_price = model.predict(feature_row)[0]
    return float(np.exp(log_price))


def format_rupees(value: float) -> str:
    """Format a Rupee amount for display, e.g. 43_000_000 -> 'Rs 43,000,000'."""
    return f"Rs {value:,.0f}"


def format_rupees_short(value: float) -> str:
    """Format a Rupee amount in short form, e.g. 43_000_000 -> 'Rs 43.0M'."""
    if value >= 1_000_000_000:
        return f"Rs {value / 1_000_000_000:.2f}B"
    if value >= 1_000_000:
        return f"Rs {value / 1_000_000:.1f}M"
    return f"Rs {value:,.0f}"
