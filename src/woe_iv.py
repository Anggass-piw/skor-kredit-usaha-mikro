"""Weight of Evidence (WOE) dan Information Value (IV) untuk fitur kredit usaha mikro."""
import numpy as np
import pandas as pd


def _bin_series(series, bins=5):
    if not pd.api.types.is_numeric_dtype(series) or series.nunique() <= bins:
        return series.astype(str)
    try:
        return pd.qcut(series, q=bins, duplicates="drop").astype(str)
    except ValueError:
        return series.astype(str)


def woe_table(df, feature, target="default", bins=5, smoothing=0.5):
    binned = _bin_series(df[feature], bins)
    tmp = pd.DataFrame({"bin": binned.values, "target": df[target].values})
    agg = tmp.groupby("bin")["target"].agg(["count", "sum"]).reset_index()
    agg.rename(columns={"count": "total", "sum": "event"}, inplace=True)
    agg["non_event"] = agg["total"] - agg["event"]
    total_event = agg["event"].sum() + smoothing * len(agg)
    total_non = agg["non_event"].sum() + smoothing * len(agg)
    agg["event_dist"] = (agg["event"] + smoothing) / total_event
    agg["non_event_dist"] = (agg["non_event"] + smoothing) / total_non
    agg["woe"] = np.log(agg["non_event_dist"] / agg["event_dist"]).round(4)
    agg["iv"] = ((agg["non_event_dist"] - agg["event_dist"]) * agg["woe"]).round(4)
    return agg


def fit_woe_encoder(df, features, target="default", bins=5):
    encoder = {}
    for f in features:
        table = woe_table(df, f, target, bins)
        if not pd.api.types.is_numeric_dtype(df[f]) or df[f].nunique() <= bins:
            mapping = dict(zip(table["bin"], table["woe"]))
            edges = None
        else:
            mapping = dict(zip(table["bin"], table["woe"])); edges = None
        encoder[f] = {"table": table, "mapping": mapping, "iv": float(table["iv"].sum())}
    return encoder


def transform_woe(df, encoder, features):
    out = pd.DataFrame(index=df.index)
    for f in features:
        binned = _bin_series(df[f], 5)
        default_woe = encoder[f]["table"]["woe"].mean()
        out[f + "_woe"] = binned.map(encoder[f]["mapping"]).fillna(default_woe).astype(float)
    return out


def iv_summary(encoder):
    return sorted([{"feature": f, "iv": round(enc["iv"], 4),
                    "kekuatan": "Sangat kuat" if enc["iv"] > 0.5 else "Kuat" if enc["iv"] > 0.3 else "Sedang" if enc["iv"] > 0.1 else "Lemah"}
                   for f, enc in encoder.items()], key=lambda d: -d["iv"])


if __name__ == "__main__":
    from pathlib import Path
    df = pd.read_csv(Path(__file__).resolve().parents[1] / "data/micro_loan_sample.csv")
    feats = ["omzet_bulanan", "laba_bulanan", "lama_usaha_tahun", "riwayat_telat", "plafon", "sektor"]
    enc = fit_woe_encoder(df, feats)
    for row in iv_summary(enc):
        print(row)
