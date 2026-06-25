import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import utils

st.set_page_config(page_title="Predictor", page_icon="📊", layout="wide")

st.title("📊 House Price Predictor")
st.markdown(
    "Enter the details of a house below to get a predicted sale price. "
    "The model was trained on real listings from ikman.lk."
)

COMMON_TOWNS_SORTED = sorted(utils.COMMON_TOWNS)

col_left, col_right = st.columns([1, 1], gap="large")

with col_left:
    st.subheader("Property details")

    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=2, step=1)

    land_size_perches = st.number_input(
        "Land size (perches)",
        min_value=1.0,
        max_value=500.0,
        value=10.0,
        step=0.5,
        help="1 perch ≈ 272.25 sq ft. A typical urban house lot is 7–15 perches.",
    )
    house_size_sqft = st.number_input(
        "House size (sq ft)",
        min_value=200.0,
        max_value=20000.0,
        value=2000.0,
        step=50.0,
        help="Total floor area across all storeys.",
    )

    floors = st.selectbox("Number of floors", options=[1, 2, 3, 4], index=1)

    st.subheader("Location")
    town = st.selectbox(
        "Town / area",
        options=COMMON_TOWNS_SORTED + ["Other (not listed)"],
        index=COMMON_TOWNS_SORTED.index("Colombo 7") if "Colombo 7" in COMMON_TOWNS_SORTED else 0,
        help=(
            "These are the 44 towns with enough listings in the training data "
            "to get their own location signal. Smaller towns are grouped as "
            "'Other', which the model treats as a generic average location."
        ),
    )
    if town == "Other (not listed)":
        town = "Other"

with col_right:
    st.subheader("Listing details")

    is_member = st.checkbox("Seller is a registered ikman member", value=True)
    is_verified = st.checkbox("Listing is verified", value=True)

    st.markdown("**Title keywords** (check any that would describe this listing)")
    title_luxury = st.checkbox("Luxury")
    title_brand_new = st.checkbox("Brand new / newly built")
    title_modern = st.checkbox("Modern")
    title_gated = st.checkbox("Gated community")

    st.divider()

    predict_clicked = st.button("Predict price", type="primary", use_container_width=True)

st.divider()

if predict_clicked:
    feature_row = utils.build_feature_row(
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        land_size_perches=land_size_perches,
        house_size_sqft=house_size_sqft,
        town=town,
        is_member=is_member,
        is_verified=is_verified,
        title_luxury=title_luxury,
        title_brand_new=title_brand_new,
        title_modern=title_modern,
        title_gated=title_gated,
        floors=floors,
    )

    predicted_price = utils.predict_price(feature_row)

    st.subheader("Prediction")
    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:
        st.metric("Predicted price", utils.format_rupees_short(predicted_price))

    with result_col2:
        price_per_sqft = predicted_price / house_size_sqft
        st.metric("Price per sq ft", utils.format_rupees(price_per_sqft))

    with result_col3:
        # +/- range framed using the model's typical error margin from evaluation
        # (~within 20% for 68% of predictions, per model_v3 notebook)
        low = predicted_price * 0.8
        high = predicted_price * 1.2
        st.metric(
            "Likely range",
            f"{utils.format_rupees_short(low)} – {utils.format_rupees_short(high)}",
        )

    st.caption(
        "This range reflects the model's typical accuracy: about 68% of the model's "
        "predictions on real listings fall within 20% of the actual sale price. "
        "Treat this as an estimate, not an appraisal."
    )

    st.markdown(f"### {utils.format_rupees(predicted_price)}")
else:
    st.info("Fill in the details on the left and click **Predict price** to see a result.")

with st.expander("How accurate is this model?"):
    st.markdown("""
    The model is an XGBoost regressor trained on 9,786 cleaned house listings,
    evaluated on a held-out 20% test set it never saw during training:

    - **R² = 0.83** — the model explains about 83% of the variation in house prices
    - **~47%** of predictions land within 10% of the actual price
    - **~68%** of predictions land within 20% of the actual price

    The model tends to be most reliable for typical houses in the towns it has
    seen many examples of. It's noticeably less reliable for very unusual or
    extremely expensive properties, since there are very few comparable listings
    to learn from at that end of the market.
    """)
