"""Secchi depth predictor: Streamlit web app for the tuned polynomial model.

Run locally:  streamlit run app.py
"""
import json, datetime as dt
import joblib, numpy as np, pandas as pd, streamlit as st
from model_utils import FEATURES, TARGET, make_model, build_features, predict_batch, Clipper  # noqa: F401 (Clipper is needed to unpickle)

st.set_page_config(page_title="Secchi depth predictor", page_icon="💧", layout="centered")


@st.cache_resource
def load_model():
    import sklearn
    info = json.load(open("model_info.json"))
    model = None
    if sklearn.__version__ == info.get("sklearn_version"):
        try:
            model = joblib.load("secchi_poly_model.joblib")
        except Exception:
            model = None
    if model is None:                       # different scikit-learn version on the server: retrain from the data (a few seconds)
        data = pd.read_csv("training_data.csv")
        model = make_model().fit(data[FEATURES], data[TARGET])
    return model, info


@st.cache_data
def load_stations():
    s = pd.read_csv("stations.csv")
    s["label"] = s["lake_name"].str.title() + "  (STN " + s["STN"].astype(str) + ", site " + s["Site ID"].astype(str) + ")"
    return s.sort_values("label").reset_index(drop=True)


model, info = load_model()
stations = load_stations()
p10, p90 = info["residual_p10"], info["residual_p90"]

st.title("💧 Secchi depth predictor")
st.caption(f"Polynomial regression (degree 2 interactions + Ridge) trained on {info['n_rows']:,} Lake Partner Program readings "
           f"from {info['n_lakes']:,} Ontario lakes. Accuracy on lakes not seen in training: R² {info['cv_r2']}, "
           f"average error ±{info['cv_mae_m']} m.")

tab1, tab2, tab3 = st.tabs(["Single prediction", "Batch (CSV upload)", "About the model"])

with tab1:
    mode = st.radio("Lake", ["A monitored lake (pick from list)", "A new lake (enter coordinates)"], horizontal=True)
    if mode.startswith("A monitored"):
        label = st.selectbox("Lake and site", stations["label"], index=None, placeholder="Type a lake name…")
        site = stations[stations.label == label].iloc[0] if label else None
        lat, lon = (site.lat, site.lon) if site is not None else (None, None)
        lake = {k: (site[k] if site is not None else None) for k in ["lake_tp", "lake_ca", "lake_cl", "lake_so4"]}
        if site is not None:
            st.caption(f"Lake history: median TP {site.lake_tp} µg/L · Ca {site.lake_ca} · Cl {site.lake_cl} · SO4 {site.lake_so4} mg/L · "
                       f"median Secchi {site.median_secchi} m over {site.n_readings} readings")
    else:
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitude (decimal °N)", 41.7, 56.9, 45.0, 0.01, format="%.4f")
        lon = c2.number_input("Longitude (decimal °, west is negative)", -95.2, -74.3, -78.5, 0.01, format="%.4f")
        lake = {"lake_tp": None, "lake_ca": None, "lake_cl": None, "lake_so4": None}

    date = st.date_input("Sample date", dt.date.today(), min_value=dt.date(2000, 1, 1))
    tp = st.number_input("Total phosphorus (µg/L)", 0.5, 500.0, 10.0, 0.5)
    with st.expander("Optional: calcium, chloride, sulphate and sampling details"):
        st.caption("Leave at 0 if not measured. For a monitored lake the lake's usual values are then used.")
        c1, c2, c3 = st.columns(3)
        ca = c1.number_input("Calcium (mg/L)", 0.0, 600.0, 0.0, 0.5)
        cl = c2.number_input("Chloride (mg/L)", 0.0, 1200.0, 0.0, 0.5)
        so4 = c3.number_input("Sulphate (mg/L)", 0.0, 900.0, 0.0, 0.5)
        rep = st.number_input("Difference between the two TP replicates (µg/L)", 0.0, 50.0, 0.6, 0.1)
        agency = st.checkbox("Sampled by a government agency (not a volunteer)")

    ready = lat is not None
    if st.button("Predict Secchi depth", type="primary", disabled=not ready):
        X = build_features(date, tp, lat, lon, ca or None, cl or None, so4 or None, tp_rep_diff=rep, agency=int(agency), **lake)
        pred = float(model.predict(X)[0])
        lo_, hi_ = max(pred + p10, 0.1), pred + p90
        st.metric("Predicted Secchi depth", f"{pred:.2f} m")
        st.write(f"Likely range (80% of past errors): **{lo_:.1f} – {hi_:.1f} m**")
        if tp > 100 or (ca and ca > 120) or (cl and cl > 450):
            st.warning("Some inputs are outside the usual range of the training data; the model clips them, so treat this prediction with care.")
    if not ready:
        st.info("Pick a lake (or switch to a new lake) to enable the prediction.")

with tab2:
    st.write("Upload a CSV with one row per sample. Required columns: `date`, `tp`, and either `STN` + `site_id` (monitored lake) "
             "or `lat` + `lon` (new lake). Optional: `ca`, `cl`, `so4`, `tp_rep_diff`, `agency`.")
    example = pd.DataFrame({"STN": [stations.STN.iloc[0], None], "site_id": [stations["Site ID"].iloc[0], None],
                            "lat": [None, 45.2], "lon": [None, -78.6], "date": ["2025-07-15", "2025-08-01"], "tp": [9.5, 14.0],
                            "ca": [None, 12.0], "cl": [None, None], "so4": [None, None]})
    st.download_button("Download an example CSV", example.to_csv(index=False), "example_input.csv", "text/csv")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df, errors = predict_batch(pd.read_csv(up), model, stations)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download predictions", df.to_csv(index=False), "secchi_predictions.csv", "text/csv")
        for e in errors[:20]: st.warning(e)

with tab3:
    st.markdown(f"""
**Model:** inputs are clipped to the {int(info['params']['q']*100)}st–{100-int(info['params']['q']*100)}th percentile, standardised,
expanded to all pairwise interaction terms (degree {info['params']['degree']}), then fitted with Ridge regression (alpha = {info['params']['alpha']:g}).
The settings come from funnel tuning (successive halving) with cross-validation grouped by lake.

**Inputs used:** total phosphorus (this sample and the lake's long-term median), calcium, chloride and sulphate (the sample or the lake's usual value),
location, year and season.

**Accuracy** (5-fold cross-validation grouped by lake, {info['n_lakes']:,} lakes): R² = {info['cv_r2']}, MAE = {info['cv_mae_m']} m, RMSE = {info['cv_rmse_m']} m.

**Limits:** the model explains about half the variation in Secchi depth. It tends to under-predict very clear lakes (above about 7 m),
because water colour (dissolved organic carbon) is not in the data. Predictions for lakes far from the monitored area are less reliable.

**Data:** Ontario Lake Partner Program, 2000–2025.
""")
