"""Membangun scorecard kredit dari regresi logistik berbasis WOE."""
import json, math
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from woe_iv import fit_woe_encoder, transform_woe, iv_summary

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["omzet_bulanan", "laba_bulanan", "lama_usaha_tahun", "riwayat_telat", "plafon", "sektor",
            "jumlah_tanggungan", "agunan"]
BASE_SCORE, PDO, BASE_ODDS = 600.0, 20.0, 50.0


def build_scorecard(seed=42, min_iv=0.05):
    df = pd.read_csv(ROOT / "data/micro_loan_sample.csv")
    encoder = fit_woe_encoder(df, FEATURES, target="default")
    selected = [f for f in FEATURES if encoder[f]["iv"] >= min_iv] or FEATURES
    X = transform_woe(df, encoder, selected); y = df["default"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)
    model = LogisticRegression(max_iter=1000, C=0.8).fit(Xtr, ytr)
    prob = model.predict_proba(Xte)[:, 1]
    factor = PDO / math.log(2)
    offset = BASE_SCORE - factor * math.log(BASE_ODDS)
    scores = offset - factor * np.log(prob / (1 - prob))
    metrics = {"roc_auc": round(float(roc_auc_score(yte, prob)), 3), "n_train": len(Xtr), "n_test": len(Xte),
               "features_selected": selected, "iv": iv_summary(encoder)}
    bundle = {"model": model, "encoder": encoder, "features": selected, "factor": factor, "offset": offset}
    joblib.dump(bundle, ROOT / "models/scorecard.joblib")
    (ROOT / "models/meta.json").write_text(json.dumps({"metrics": metrics, "pdo": PDO, "base_score": BASE_SCORE}, indent=2))
    return {"bundle": bundle, "metrics": metrics, "score_min": round(float(scores.min()), 1), "score_max": round(float(scores.max()), 1)}


def score_dataframe(df, bundle=None):
    if bundle is None:
        bundle = joblib.load(ROOT / "models/scorecard.joblib")
    X = transform_woe(df, bundle["encoder"], bundle["features"])
    logit = bundle["model"].decision_function(X)
    pd_default = 1 / (1 + np.exp(-logit))
    score = bundle["offset"] - bundle["factor"] * logit
    return pd.Series(np.clip(score, 300, 900), index=df.index), pd.Series(pd_default, index=df.index)


if __name__ == "__main__":
    res = build_scorecard()
    print("AUC:", res["metrics"]["roc_auc"], "| fitur terpilih:", res["metrics"]["features_selected"])
    print("rentang skor holdout:", res["score_min"], "-", res["score_max"])
