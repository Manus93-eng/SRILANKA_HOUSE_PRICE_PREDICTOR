# Sri Lanka House Price Predictor

A Streamlit app with two pages:

- **Predictor** — enter house details, get a price prediction from a trained
  XGBoost model (R² = 0.83 on held-out test data)
- **Dashboard** — interactive charts covering the dataset, the model's
  evolution across three versions, feature importance, and prediction quality

## Folder structure

```
streamlit_app/
├── app.py                  # home page / entry point
├── pages/
│   ├── 1_Predictor.py       # prediction form
│   └── 2_Dashboard.py       # interactive charts
├── model/
│   └── xgb_model.json       # trained XGBoost model (all 500 trees)
├── data/
│   └── houses_merged.csv    # cleaned + merged dataset, powers dashboard charts
├── utils.py                 # shared feature engineering + model loading logic
└── requirements.txt
```

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens the app in your browser at `http://localhost:8501`.

## Deploy for free (Streamlit Community Cloud)

1. Push this whole folder to a GitHub repo (public or private)
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub
3. Click **New app**, select the repo, and set the main file path to `app.py`
4. Click **Deploy**

You'll get a public URL like `https://your-app-name.streamlit.app` that anyone
can open — no server to maintain yourself.

**Note on file size:** `data/houses_merged.csv` (~3.3MB) and
`model/xgb_model.json` (~3.4MB) are both small enough for a normal GitHub repo
and Streamlit Cloud's free tier without any special handling (e.g. Git LFS).

## How the prediction pipeline works

`utils.py` is the single source of truth for feature engineering — both pages
import from it, so the exact transformations used when the model was trained
(grouping rare towns into "Other", extracting title keywords, parsing floor
counts from listing titles) can never drift out of sync between the Predictor
form and the Dashboard's charts.

The model itself was trained in `model_v3_houses.ipynb` (tuned XGBoost,
55 features, log-price target) and exported via `model.save_model(...)`. No
data leaves your machine/server — the entire prediction runs locally inside
the Streamlit process.

## Known limitations

- The model is most reliable for typical houses in the 44 towns it has many
  examples of. Towns outside that list are grouped as "Other" and treated as
  a generic average location.
- Extremely expensive or unusual properties (e.g. the Rs 2.2B listing in the
  training data) are under-predicted, since there are very few comparable
  examples to learn from at that end of the market.
- This is a statistical estimate based on listing data, not a professional
  appraisal.
