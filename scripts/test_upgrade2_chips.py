import os, sys, html, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import poc_overnight_1315 as poc

STOCK_CACHE_PATH = "data/stock_5y_cache.parquet"
MARGIN_CACHE_PATH = "data/chip_margin_5y.parquet"

BASE_FEATS = list(poc.FEATS)
CHIP_FEATS = [
    "t1_f_ratio", "t1_t_ratio", "t1_f3_ratio", "t1_t3_ratio",
    "t1_margin_chg", "t1_short_chg",
]
ALL_FEATS = BASE_FEATS + CHIP_FEATS


def build_t1_chip_table():
    if not os.path.exists(STOCK_CACHE_PATH):
        return pd.DataFrame()
    sc = pd.read_parquet(STOCK_CACHE_PATH, columns=["code", "date", "Trading_Volume", "foreign_lots", "trust_lots"])
    sc["code"] = sc["code"].astype(str).str.strip()
    sc["date"] = pd.to_datetime(sc["date"]).dt.strftime("%Y-%m-%d")
    sc = sc[sc["date"] >= "2026-08-01"].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last")
    for c in ("Trading_Volume", "foreign_lots", "trust_lots"):
        sc[c] = pd.to_numeric(sc[c], errors="coerce").fillna(0.0)

    if os.path.exists(MARGIN_CACHE_PATH):
        mg = pd.read_parquet(MARGIN_CACHE_PATH, columns=["code", "date", "margin_bal", "short_bal"])
        mg["code"] = mg["code"].astype(str).str.strip()
        mg["date"] = pd.to_datetime(mg["date"]).dt.strftime("%Y-%m-%d")
        mg = mg[mg["date"] >= "2026-08-01"].drop_duplicates(["code", "date"], keep="last")
        for c in ("margin_bal", "short_bal"):
            mg[c] = pd.to_numeric(mg[c], errors="coerce")
        sc = sc.merge(mg, on=["code", "date"], how="left")
    else:
        sc["margin_bal"], sc["short_bal"] = np.nan, np.nan

    g = sc.groupby("code", sort=False)
    vol = sc["Trading_Volume"].replace(0, np.nan)
    vol3 = g["Trading_Volume"].transform(lambda s: s.rolling(3, min_periods=1).sum()).replace(0, np.nan)
    sc["t1_f_ratio"] = (sc["foreign_lots"] / vol).clip(-1.0, 1.0)
    sc["t1_t_ratio"] = (sc["trust_lots"] / vol).clip(-1.0, 1.0)
    sc["t1_f3_ratio"] = (g["foreign_lots"].transform(lambda s: s.rolling(3, min_periods=1).sum()) / vol3).clip(-1.0, 1.0)
    sc["t1_t3_ratio"] = (g["trust_lots"].transform(lambda s: s.rolling(3, min_periods=1).sum()) / vol3).clip(-1.0, 1.0)
    sc["t1_margin_chg"] = (g["margin_bal"].diff(1) / vol).clip(-1.0, 1.0)
    sc["t1_short_chg"] = (g["short_bal"].diff(1) / vol).clip(-1.0, 1.0)
    sc["has_chip"] = 1
    return sc[["code", "date", "has_chip"] + CHIP_FEATS].rename(columns={"date": "prev_date"})


def build_0050_regime(panel: pd.DataFrame):
    """用 0050 當日 13:15 價格 vs 過去 10 日收盤均線 (嚴格 13:15 可知) 判定盤勢強弱"""
    e50 = panel[panel["code"] == "0050"].sort_values("date").copy()
    e50["ma10_prev"] = e50["close_1330"].shift(1).rolling(10, min_periods=5).mean()
    e50["is_bull"] = (e50["close_1315"] > e50["ma10_prev"])
    return e50.set_index("date")["is_bull"].to_dict()


def run_wf_rolling(clean: pd.DataFrame, feat_cols: list, tmf_map: dict, bull_map: dict, win_days: int = 25):
    dates = sorted(clean["date"].unique())
    preds, imp_list = [], []
    model = None
    min_train = 30
    for idx in range(min_train, len(dates)):
        d_cur = dates[idx]
        if model is None or (idx - min_train) % 3 == 0:
            tr_dates = set(dates[max(0, idx - 1 - win_days):idx - 1])
            tr = clean[clean["date"].isin(tr_dates)]
            model = lgb.LGBMRegressor(
                n_estimators=120, learning_rate=0.04, num_leaves=15,
                min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
                random_state=42, verbosity=-1, n_jobs=2,
            )
            model.fit(tr[feat_cols], tr["alpha_0050"].clip(-5.0, 5.0))
            imp_list.append(model.booster_.feature_importance(importance_type="gain"))
        te = clean[clean["date"] == d_cur].copy()
        te["pred"] = model.predict(te[feat_cols])
        preds.append(te)

    res = pd.concat(preds, ignore_index=True)
    res["tmf_on"] = res["date"].map(tmf_map)
    res["is_bull"] = res["date"].map(bull_map).fillna(True)
    imp = pd.Series(np.mean(imp_list, axis=0), index=feat_cols).sort_values(ascending=False)
    return res, imp


def calc_metrics(s: pd.Series):
    s = s.dropna()
    if len(s) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    gp, gl = float(s[s > 0].sum()), float(-s[s < 0].sum())
    pf = gp / gl if gl > 0 else (9.99 if gp > 0 else 0.0)
    eq = np.cumsum(s.to_numpy(float))
    pk = np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:]
    mdd = float((pk - eq).max())
    return round(float(s.mean()), 3), round(float(s.sum()), 2), round(pf, 2), round(float((s > 0).mean() * 100.0), 1), round(mdd, 2)


def eval_pool(res: pd.DataFrame, mask, top_k: int = 3):
    sub = res[mask]
    picks = sub.sort_values(["date", "pred"], ascending=[True, False]).groupby("date", sort=True).head(top_k)
    d = picks.groupby("date").agg(
        raw_on=("raw_on", "mean"), alpha_0050=("alpha_0050", "mean"),
        tmf_on=("tmf_on", "mean"), is_bull=("is_bull", "first"),
    ).dropna(subset=["tmf_on"])
    s_long = d["raw_on"] - 0.15
    s_hedge = (d["raw_on"] - d["tmf_on"]) - 0.19
    s_dyn = np.where(d["is_bull"], s_long, s_hedge)
    return {
        "n": len(d),
        "bull_days": int(d["is_bull"].sum()),
        "ga": calc_metrics(d["alpha_0050"]),
        "long": calc_metrics(s_long),
        "hedge": calc_metrics(s_hedge),
        "dyn": calc_metrics(pd.Series(s_dyn, index=d.index)),
    }


def main():
    panel = poc.build_daily_panel()
    elig = poc.engineer_features_and_labels(panel)
    clean = elig[elig["ret_1315"].between(-8.0, 8.0) & (elig["ret_1330"] < 8.8)].copy()

    all_dates = sorted(panel["date"].unique())
    prev_d_map = {all_dates[i]: all_dates[i - 1] for i in range(1, len(all_dates))}
    clean["prev_date"] = clean["date"].map(prev_d_map)

    chip_df = build_t1_chip_table()
    if not chip_df.empty:
        clean = clean.merge(chip_df, on=["code", "prev_date"], how="left")
        clean["has_chip"] = clean["has_chip"].fillna(0).astype(int)
    else:
        for c in CHIP_FEATS:
            clean[c] = np.nan
        clean["has_chip"] = 0

    tmf_map = poc.load_tmf_overnight()
    bull_map = build_0050_regime(panel)

    res_base, _ = run_wf_rolling(clean, BASE_FEATS, tmf_map, bull_map, win_days=25)
    res_chip, imp_chip = run_wf_rolling(clean, ALL_FEATS, tmf_map, bull_map, win_days=25)

    lines = [
        "🧪 <b>13:15 個股期隔日沖｜升級② (T-1 籌碼 A/B) ＋ 動態微台避險</b>",
        f"規則：全市場滾動25日訓練 ➔ Top-3 出單｜動態避險=0050(13:15)>MA10純多、否則空微台鎖Beta",
        "━━━━━━━━━━━━━━",
    ]

    pools = [
        ("準個股期池 (出單≥5億)", lambda df: df["turn_1315_yi"] >= 5.0),
        ("核心籌碼池 (有完整T-1籌碼且≥2億)", lambda df: (df["has_chip"] == 1) & (df["turn_1315_yi"] >= 2.0)),
    ]

    for pname, mfn in pools:
        lines.append(f"<b>📌 {html.escape(pname)}</b>")
        for tag, rdf in (("A. 純價量基準", res_base), ("B. 價量＋T-1法人融資券", res_chip)):
            st = eval_pool(rdf, mfn(rdf), top_k=3)
            l, h, dy, ga = st["long"], st["hedge"], st["dyn"], st["ga"]
            lines.append(
                f"• <b>{tag}</b> ({st['n']}日｜多頭{st['bull_days']}日｜毛Alpha日均 <b>{ga[0]:+.3f}%</b>)\n"
                f"  全期純多(-0.15%): 累計 <b>{l[1]:+.2f}%</b>｜PF {l[2]}｜勝率 {l[3]}%｜MDD {l[4]}%\n"
                f"  全期鎖Beta(-0.19%): 累計 <b>{h[1]:+.2f}%</b>｜PF {h[2]}｜勝率 {h[3]}%｜MDD {h[4]}%\n"
                f"  動態避險(盤好純多/盤弱鎖): 累計 <b>{dy[1]:+.2f}%</b>｜PF {dy[2]}｜勝率 {dy[3]}%｜MDD <b>{dy[4]}%</b>"
            )
        lines.append("")

    tot = max(float(imp_chip.sum()), 1.0)
    chip_share = sum(float(imp_chip.get(c, 0.0)) for c in CHIP_FEATS) / tot * 100.0
    top8 = [f"{k}({v/tot*100:.1f}%)" for k, v in imp_chip.head(8).items()]
    lines.append(f"🧠 <b>T-1 籌碼合計權重：{chip_share:.1f}%</b>\nTop-8: " + "｜".join(top8))

    report = "\n".join(lines)
    print(report)
    poc.send_tg(report)


if __name__ == "__main__":
    main()
