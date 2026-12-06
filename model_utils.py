"""Shared code for training and serving the Secchi depth polynomial model."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import Ridge

FEATURES = ["log_tp", "lake_tp", "tp_anomaly", "tp_rep_diff", "agency", "ca_filled", "cl_filled", "so4_filled",
            "lake_ca", "lake_cl", "lake_so4", "lat", "lon", "year", "doy_sin", "doy_cos"]
TARGET = "Secchi depth (m)"

# settings chosen by funnel tuning in "Main Program - corrected.ipynb" (section 8)
BEST_PARAMS = {"q": 0.01, "degree": 2, "interaction_only": True, "alpha": 400.0}


class Clipper(BaseEstimator, TransformerMixin):
    """Clip every feature to the [q, 1-q] quantiles learned on the training data."""
    def __init__(self, q=0.02):
        self.q = q

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.low_ = np.nanquantile(X, self.q, axis=0)
        self.high_ = np.nanquantile(X, 1 - self.q, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.low_, self.high_)


def make_model(q=BEST_PARAMS["q"], degree=BEST_PARAMS["degree"], interaction_only=BEST_PARAMS["interaction_only"], alpha=BEST_PARAMS["alpha"]):
    return make_pipeline(Clipper(q), SimpleImputer(strategy="median"), StandardScaler(),
                         PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False),
                         StandardScaler(), Ridge(alpha=alpha))


def build_features(date, tp, lat, lon, ca=None, cl=None, so4=None, lake_tp=None, lake_ca=None, lake_cl=None, lake_so4=None,
                   tp_rep_diff=None, agency=0):
    """Turn raw inputs (lab units) into the model's feature row.

    tp in ug/L; ca, cl, so4 in mg/L. lake_* are the lake's long-term medians in lab units
    (for a lake with no history, leave them empty and the sample values are used instead).
    """
    nan = np.nan
    f = lambda v: nan if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)
    date = pd.Timestamp(date)
    tp, ca, cl, so4 = f(tp), f(ca), f(cl), f(so4)
    lake_tp = f(lake_tp) if f(lake_tp) == f(lake_tp) else tp
    lake_ca = f(lake_ca) if f(lake_ca) == f(lake_ca) else ca
    lake_cl = f(lake_cl) if f(lake_cl) == f(lake_cl) else cl
    lake_so4 = f(lake_so4) if f(lake_so4) == f(lake_so4) else so4
    log = lambda v: np.log1p(v) if v == v else nan
    row = {
        "log_tp": log(tp), "lake_tp": log(lake_tp), "tp_anomaly": log(tp) - log(lake_tp),
        "tp_rep_diff": f(tp_rep_diff), "agency": float(agency),
        "lake_ca": log(lake_ca), "lake_cl": log(lake_cl), "lake_so4": log(lake_so4),
        "lat": f(lat), "lon": f(lon), "year": float(date.year),
        "doy_sin": np.sin(2 * np.pi * date.dayofyear / 365.25), "doy_cos": np.cos(2 * np.pi * date.dayofyear / 365.25),
    }
    row["ca_filled"] = log(ca) if ca == ca else row["lake_ca"]
    row["cl_filled"] = log(cl) if cl == cl else row["lake_cl"]
    row["so4_filled"] = log(so4) if so4 == so4 else row["lake_so4"]
    return pd.DataFrame([row])[FEATURES]


def predict_batch(df, model, stations):
    """Predict every row of an uploaded table. Returns (table with predictions, list of error messages)."""
    df = df.copy(); df.columns = [c.strip() for c in df.columns]
    lookup = stations.set_index(["STN", "Site ID"])
    preds, errors = [], []
    for i, r in df.iterrows():
        g = lambda k: r[k] if k in df.columns and pd.notna(r[k]) else None
        lake = {"lake_tp": None, "lake_ca": None, "lake_cl": None, "lake_so4": None}
        lat, lon = g("lat"), g("lon")
        if g("STN") is not None:
            key = (int(g("STN")), int(g("site_id") or 1))
            if key in lookup.index:
                s = lookup.loc[key]; lat, lon = s.lat, s.lon; lake = {k: s[k] for k in lake}
            else:
                errors.append(f"row {i + 1}: STN {key[0]} site {key[1]} not found")
        if lat is None or lon is None or g("tp") is None or g("date") is None:
            errors.append(f"row {i + 1}: needs date, tp and a lake (STN + site_id, or lat + lon)"); preds.append(np.nan); continue
        X = build_features(g("date"), g("tp"), lat, lon, g("ca"), g("cl"), g("so4"), tp_rep_diff=g("tp_rep_diff"), agency=g("agency") or 0, **lake)
        preds.append(round(float(model.predict(X)[0]), 2))
    df["predicted_secchi_m"] = preds
    return df, errors
