"""Train the final polynomial model on all data and save everything the app needs.

Input : secchi_model_data.xlsx (saved by "Main Program - corrected.ipynb", section 6) or training_data.csv
Output: secchi_poly_model.joblib, stations.csv, training_data.csv, model_info.json
Run   : python train_model.py
"""
import json, os, joblib, sklearn
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from model_utils import FEATURES, TARGET, BEST_PARAMS, make_model

if os.path.exists("secchi_model_data.xlsx"):
    df = pd.read_excel("secchi_model_data.xlsx")
    df[["STN", "Site ID", "Lake Name"] + FEATURES + [TARGET]].round(5).to_csv("training_data.csv", index=False)
    # one row per monitoring site, with the lake's long-term chemistry in lab units, for the app's lake picker
    stations = (df.groupby(["STN", "Site ID"]).agg(lake_name=("Lake Name", "first"), lat=("lat", "first"), lon=("lon", "first"),
                lake_tp=("lake_tp", "first"), lake_ca=("lake_ca", "first"), lake_cl=("lake_cl", "first"), lake_so4=("lake_so4", "first"),
                n_readings=(TARGET, "size"), median_secchi=(TARGET, "median")).reset_index())
    for c in ["lake_tp", "lake_ca", "lake_cl", "lake_so4"]:
        stations[c] = np.expm1(stations[c]).round(2)          # back to ug/L and mg/L
    stations.to_csv("stations.csv", index=False)
else:
    df = pd.read_csv("training_data.csv")

X, y, groups = df[FEATURES], df[TARGET], df["STN"]

# honest accuracy: out-of-fold predictions, grouped by lake
oof = cross_val_predict(make_model(), X, y, groups=groups, cv=GroupKFold(5))
resid = y - oof
info = {
    "params": BEST_PARAMS, "features": FEATURES, "n_rows": int(len(df)), "n_lakes": int(groups.nunique()),
    "cv_r2": round(float(r2_score(y, oof)), 3), "cv_mae_m": round(float(mean_absolute_error(y, oof)), 3),
    "cv_rmse_m": round(float(mean_squared_error(y, oof) ** 0.5), 3),
    "residual_p10": round(float(np.quantile(resid, 0.10)), 3), "residual_p90": round(float(np.quantile(resid, 0.90)), 3),
    "sklearn_version": sklearn.__version__,
}
model = make_model().fit(X, y)                                  # final model: all data
joblib.dump(model, "secchi_poly_model.joblib")
json.dump(info, open("model_info.json", "w"), indent=2)
print(json.dumps(info, indent=2))
