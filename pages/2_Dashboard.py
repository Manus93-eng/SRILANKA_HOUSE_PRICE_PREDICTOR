import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils

st.set_page_config(page_title="Dashboard", page_icon="📈", layout="wide")

st.title("📈 Project Dashboard")
st.markdown(
    "An interactive look at the data behind the predictor, and how the model "
    "improved across three versions."
)

df = utils.build_training_frame()

# ----------------------------------------------------------------------------
# Section 1: Dataset overview
# ----------------------------------------------------------------------------
st.header("1. Dataset overview")

overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)
with overview_col1:
    st.metric("Listings used", f"{len(df):,}")
with overview_col2:
    st.metric("Median price", utils.format_rupees_short(df['price'].median()))
with overview_col3:
    st.metric("Towns represented", f"{df['town'].nunique()}")
with overview_col4:
    st.metric("Districts represented", f"{df['district'].nunique()}")

price_col, district_col = st.columns(2)

with price_col:
    fig_price = px.histogram(
        df, x="price", nbins=60,
        title="Price distribution (right-skewed, as expected for real estate)",
        labels={"price": "Price (Rs)"},
    )
    fig_price.update_layout(yaxis_title="Number of listings")
    st.plotly_chart(fig_price, use_container_width=True)

with district_col:
    district_counts = df['district'].value_counts().reset_index()
    district_counts.columns = ['district', 'count']
    fig_district = px.bar(
        district_counts.head(10), x='district', y='count',
        title="Listings by district (top 10)",
        labels={'count': 'Number of listings', 'district': 'District'},
    )
    st.plotly_chart(fig_district, use_container_width=True)

st.caption(
    "Colombo and Gampaha dominate the dataset, consistent with ikman's listing "
    "volume in Sri Lanka's most active property markets."
)

# ----------------------------------------------------------------------------
# Section 2: Price by location
# ----------------------------------------------------------------------------
st.header("2. Where size matters most: price by town")

top_towns = df['town'].value_counts().head(15).index.tolist()
town_price = df[df['town'].isin(top_towns)].groupby('town')['price'].median().sort_values(ascending=False).reset_index()
town_price.columns = ['town', 'median_price']

fig_town_price = px.bar(
    town_price, x='median_price', y='town', orientation='h',
    title="Median price by town (top 15 most-listed towns)",
    labels={'median_price': 'Median price (Rs)', 'town': 'Town'},
)
fig_town_price.update_layout(yaxis={'categoryorder': 'total ascending'})
st.plotly_chart(fig_town_price, use_container_width=True)

st.caption(
    "Notice the spread even within Colombo district: Colombo 7 commands a "
    "dramatically higher median price than other Colombo-area towns. This is "
    "exactly the signal that grouping all of Colombo into one district label "
    "would hide -- and why Model v3 switched to town-level location."
)

# ----------------------------------------------------------------------------
# Section 3: Model evolution
# ----------------------------------------------------------------------------
st.header("3. Model evolution: v1 → v2 → v3")

st.markdown("""
Three model versions were built, each adding a new source of signal to test
how much it actually improved predictions:

- **v1** — bedrooms, bathrooms, district, membership/verification flags only
- **v2** — added real land size and house size from a second scrape pass
- **v3** — added title keywords (luxury, brand new, modern...), switched
  district for finer-grained town-level location, and tuned hyperparameters
""")

comparison_data = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest', 'XGBoost'],
    'v1 (no size)': [0.456, 0.494, 0.486],
    'v2 (+ size)': [0.517, 0.770, 0.759],
    'v3 (+ title/town, tuned)': [0.689, 0.829, 0.834],
})

fig_versions = go.Figure()
colors = ['#E07A5F', '#3D6E8C', '#2E8B57']
for i, col in enumerate(['v1 (no size)', 'v2 (+ size)', 'v3 (+ title/town, tuned)']):
    fig_versions.add_trace(go.Bar(
        name=col,
        x=comparison_data['Model'],
        y=comparison_data[col],
        marker_color=colors[i],
    ))
fig_versions.update_layout(
    barmode='group',
    title="R² by model version",
    yaxis_title="R²",
    legend_title="Version",
)
fig_versions.add_hline(y=0.80, line_dash="dot", line_color="black", annotation_text="0.80 target")
st.plotly_chart(fig_versions, use_container_width=True)

st.dataframe(comparison_data.set_index('Model'), use_container_width=True)

st.success(
    "**XGBoost (v3, tuned) reaches R² = 0.834** — the model deployed in the "
    "Predictor page on this app.",
    icon="🎯",
)

# ----------------------------------------------------------------------------
# Section 4: Feature importance
# ----------------------------------------------------------------------------
st.header("4. What actually drives the prediction?")

@st.cache_data
def compute_feature_importance():
    df_local = utils.build_training_frame()
    feature_cols_base = [
        'bedrooms', 'bathrooms', 'is_member', 'is_verified',
        'land_size_perches', 'house_size_sqft',
        'title_luxury', 'title_brand_new', 'title_modern', 'title_gated',
        'floors_extracted',
    ]
    town_dummies = pd.get_dummies(df_local['town_grouped'], prefix='town', drop_first=True)
    X = pd.concat([df_local[feature_cols_base], town_dummies], axis=1)
    model = utils.load_model()
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_,
    }).sort_values('importance', ascending=False)
    return importance

importance_df = compute_feature_importance()

fig_importance = px.bar(
    importance_df.head(15).iloc[::-1],
    x='importance', y='feature', orientation='h',
    title="Top 15 most important features (XGBoost v3)",
    labels={'importance': 'Importance', 'feature': 'Feature'},
    color_discrete_sequence=['#2E8B57'],
)
st.plotly_chart(fig_importance, use_container_width=True)

st.caption(
    "town_Colombo 7 is the single most important feature in the model -- "
    "more important than house_size_sqft itself. This confirms that location "
    "at the town level carries more price signal than property size alone."
)

# ----------------------------------------------------------------------------
# Section 5: Predicted vs actual
# ----------------------------------------------------------------------------
st.header("5. How good are the predictions, really?")

@st.cache_data
def compute_predictions():
    df_local = utils.build_training_frame()
    feature_cols_base = [
        'bedrooms', 'bathrooms', 'is_member', 'is_verified',
        'land_size_perches', 'house_size_sqft',
        'title_luxury', 'title_brand_new', 'title_modern', 'title_gated',
        'floors_extracted',
    ]
    town_dummies = pd.get_dummies(df_local['town_grouped'], prefix='town', drop_first=True)
    X = pd.concat([df_local[feature_cols_base], town_dummies], axis=1)
    y = np.log(df_local['price'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = utils.load_model()
    preds_log = model.predict(X_test)
    preds_price = np.exp(preds_log)
    actual_price = np.exp(y_test)
    return actual_price.values, preds_price

actual, predicted = compute_predictions()

scatter_df = pd.DataFrame({
    'Actual price (Rs millions)': actual / 1e6,
    'Predicted price (Rs millions)': predicted / 1e6,
})

fig_scatter = px.scatter(
    scatter_df, x='Actual price (Rs millions)', y='Predicted price (Rs millions)',
    opacity=0.4,
    title="Predicted vs actual price (test set)",
)
max_val = max(scatter_df['Actual price (Rs millions)'].max(), scatter_df['Predicted price (Rs millions)'].max())
fig_scatter.add_trace(go.Scatter(
    x=[0, max_val], y=[0, max_val], mode='lines',
    line=dict(color='red', dash='dash'), name='Perfect prediction',
))
st.plotly_chart(fig_scatter, use_container_width=True)

st.caption(
    "Predictions track closely for typical houses, but the model under-predicts "
    "at the extreme high end (the most expensive listing in the dataset, at "
    "Rs 2.2 billion, is predicted at roughly Rs 500 million). This is expected: "
    "there are very few comparable ultra-luxury listings for the model to learn from."
)

with st.expander("Why doesn't this reach 90%+ accuracy?"):
    st.markdown("""
    Real house prices depend on a lot of things that aren't captured in a
    listing page: recent renovation quality, exact street and traffic noise,
    view quality, neighborhood reputation down to the specific lane, school
    proximity, and how motivated the seller is. None of that is structured
    data we can scrape.

    For context, most published real-estate price models (including
    industry tools like Zillow's Zestimate) land in the 0.75–0.88 R² range
    even with much richer data than this project has access to. An R² of
    0.83 from listing-page data alone is a strong result, not a shortfall.
    """)
