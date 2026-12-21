"""Model inference for registered students, using the artifacts saved by train.py."""
import json, os
import numpy as np
import pandas as pd
import planner_core as pc

DIR = os.path.join("artifacts", "models")
_cache = None


def _load():
    global _cache
    if _cache is None:
        import tensorflow as tf
        from xgboost import XGBClassifier
        meta = json.load(open(os.path.join(DIR, "meta.json")))
        xgb = XGBClassifier()
        xgb.load_model(os.path.join(DIR, "xgb.json"))
        lstm = tf.keras.models.load_model(os.path.join(DIR, "lstm.keras"), compile=False)
        _cache = meta, xgb, lstm
    return _cache


def subject_table(sid, profile):
    """Returns (table, source). Falls back to the trend estimate, and says so, if models cannot load."""
    base = pc.student_subject_table(sid, profile)
    try:
        meta, xgb, lstm = _load()
    except (ImportError, OSError, ValueError) as e:
        return base, f"Trend estimate, not a model prediction ({type(e).__name__})"
    subs = profile["subjects"]
    rows = pd.DataFrame([dict(profile, Difficulty_Level=s["Difficulty"], Subject=s["Subject"]) for s in subs])
    X = pd.get_dummies(rows[meta["num"] + meta["cat"]], columns=meta["cat"])
    X = X.reindex(columns=meta["columns"], fill_value=0).astype(float)
    base["XGB_Performance"] = [meta["labels"][i] for i in xgb.predict(X)]
    diff = {"Easy": 0, "Medium": 1, "Hard": 2}
    seq = np.array([[[float(s[f"Round{r}"])] + [float(profile[f]) for f in meta["seq"][1:]] + [diff[s["Difficulty"]]]
                     for r in (1, 2, 3)] for s in subs])
    z = (seq - np.array(meta["mean"])) / np.array(meta["scale"])
    yp = lstm.predict(z, verbose=0).ravel() * meta["y_sd"] + meta["y_mu"]
    base["Forecast_Marks"] = np.clip(yp, 0, 100).round(1)
    return base, "XGBoost + LSTM"
