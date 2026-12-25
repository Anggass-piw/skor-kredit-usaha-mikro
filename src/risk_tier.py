"""Penentuan tier risiko kredit dan rekomendasi keputusan dari skor."""
from pathlib import Path
import joblib
import pandas as pd
from scorecard_logreg import score_dataframe, build_scorecard

ROOT = Path(__file__).resolve().parents[1]
TIERS = [(650, 900, "A - Rendah", "Setujui"), (600, 650, "B - Sedang", "Setujui dengan limit standar"),
         (550, 600, "C - Tinggi", "Tinjau manual"), (300, 550, "D - Sangat Tinggi", "Tolak / minta agunan tambahan")]


def assign_tier(score):
    for lo, hi, label, action in TIERS:
        if lo <= score < hi:
            return label, action
    return TIERS[-1][2], TIERS[-1][3]


def tier_summary(df=None):
    if df is None:
        df = pd.read_csv(ROOT / "data/micro_loan_sample.csv")
    bundle = joblib.load(ROOT / "models/scorecard.joblib")
    score, pd_default = score_dataframe(df, bundle)
    out = df.copy(); out["score"] = score.round(1); out["pd"] = pd_default.round(4)
    tiers = out["score"].apply(assign_tier)
    out["tier"] = [t[0] for t in tiers]; out["keputusan"] = [t[1] for t in tiers]
    table = out.groupby(["tier", "keputusan"]).agg(jumlah=("loan_id", "count"), default_rate_aktual=("default", "mean"),
                                                    rata_pd=("pd", "mean"), rata_skor=("score", "mean")).round(3).reset_index()
    return out, table


if __name__ == "__main__":
    if not (ROOT / "models/scorecard.joblib").exists():
        build_scorecard()
    out, table = tier_summary()
    print(table.to_string(index=False))
    out[["loan_id", "score", "pd", "tier", "keputusan"]].head(8).to_csv(ROOT / "models/contoh_skor.csv", index=False)
