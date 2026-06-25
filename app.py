import streamlit as st

st.set_page_config(
    page_title="Sri Lanka House Price Predictor",
    page_icon="🏠",
    layout="wide",
)

st.title("🏠 Sri Lanka House Price Predictor")

st.markdown("""
This app predicts house prices in Sri Lanka using a machine learning model
trained on **9,963 real listings** scraped from ikman.lk.

### What's in this app

**📊 Predictor** — enter a house's details (bedrooms, bathrooms, size, location)
and get a price prediction from a trained XGBoost model.

**📈 Dashboard** — explore the data and see how the model evolved across three
versions, from a weak baseline (R² 0.49) to a strong final model (R² 0.83+).

Use the sidebar to navigate between pages.

---

### The short version of how this was built

1. **Scraped** listing data in two passes — search results, then individual
   listing pages for detail fields like land size and house size
2. **Cleaned** the data by hand where it mattered — manually reviewing listings
   that looked like leaked apartments, rentals, or commercial properties rather
   than relying on a blunt keyword filter
3. **Explored** the data to understand what actually drives price (size, far
   more than bedroom/bathroom count)
4. **Modeled** in three versions, each adding a new source of signal:
   bedroom/bathroom counts → property size → location granularity + title
   keywords + tuning
""")

st.info(
    "Model performance: **R² = 0.83** on held-out test data — meaning the model "
    "explains about 83% of why prices differ between listings.",
    icon="🎯",
)
