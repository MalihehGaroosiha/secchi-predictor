# Secchi depth predictor: deploying the polynomial model

A small web app that predicts Secchi depth (m) for an Ontario lake from total phosphorus, a date and (optionally) calcium, chloride and sulphate.
It uses the funnel-tuned polynomial model from `Main Program - corrected.ipynb`:
1% clipping, then all pairwise interaction terms (degree 2), then Ridge regression (alpha = 400). It is trained on all 30,938 readings from 1,297 lakes.
**Accuracy on lakes it has never seen:** R² 0.46, average error 0.96 m (5-fold cross-validation grouped by lake).

## Files

| File | What it is |
|---|---|
| `app.py` | The Streamlit web app (single prediction, CSV batch upload, model info) |
| `model_utils.py` | Shared code: the clipping step, the model recipe, and the feature builder that turns raw lab values into model inputs |
| `secchi_poly_model.joblib` | The trained model |
| `model_info.json` | Settings and accuracy numbers shown in the app |
| `stations.csv` | 2,914 monitored sites with their location and long-term chemistry (for the lake picker) |
| `training_data.csv` | The training table. The app retrains from it automatically if the saved model can't be loaded |
| `train_model.py` | Re-creates the four files above |
| `requirements.txt` | Python packages for the server |

## 1. Run it on your own computer
```bash
pip install -r requirements.txt
streamlit run app.py
```
Your browser opens at http://localhost:8501.

In **Colab**, run it like this instead:
```python
!pip -q install streamlit
!streamlit run app.py & npx localtunnel --port 8501
```
This prints a temporary public link. Open it, and enter the "tunnel password" that `!curl ipv4.icanhazip.com` prints.

## 2. Put it online for free (Streamlit Community Cloud)
1. Create a free GitHub account and a **new repository**, for example `secchi-predictor`.
2. Upload every file in this folder to the repository (on GitHub: *Add file → Upload files*).
3. Go to **share.streamlit.io**, sign in with GitHub, and click **Create app → Deploy a public app from GitHub**.
4. Choose your repository, branch `main`, and main file `app.py`.
5. Under **Advanced settings**, choose **Python 3.12**. Then click **Deploy**.
6. After 2–3 minutes you get a link like `https://secchi-predictor.streamlit.app` to share with your professor.

**Alternative: Hugging Face Spaces.** Create a Space and pick the *Streamlit* SDK. Upload the same files. Spaces run `app.py` automatically.

## 3. Use the model from Python (without the app)
```python
import joblib
from model_utils import build_features      # needs model_utils.py in the same folder
model = joblib.load("secchi_poly_model.joblib")
X = build_features(date="2025-07-15", tp=10.0, lat=45.03, lon=-78.53,        # sample TP in µg/L, coordinates in decimal degrees
                   lake_tp=11.2, lake_ca=4.1, lake_cl=1.5, lake_so4=3.0)     # the lake's long-term medians (optional)
print(model.predict(X))   # predicted Secchi depth in metres
```

## 4. Retrain after changing the notebook
Copy `secchi_model_data.xlsx` (saved by the notebook, section 6) into this folder and run `python train_model.py`.
If you change the tuned settings, edit `BEST_PARAMS` in `model_utils.py` first.

## Limits (put these in your report)
* The model explains about half the variation in Secchi depth. It under-predicts very clear lakes (above about 7 m), because water colour (DOC) is not in the data.
* It is trained on Ontario Lake Partner Program lakes from 2000–2025. Lakes far outside that area or range are less reliable. Extreme inputs are clipped to the training range.
* The "likely range" in the app is the 10th–90th percentile of past cross-validation errors.
