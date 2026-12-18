import os
import json
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

CACHE_PATH = "data/stock_5y_cache.parquet"
OUT_JSON_PATH = "public/stock_v4_showdown.json"
OUT_REBAL_CSV = "data/stock_v4_rebal.csv"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20               # T+20 波段（約 1 個月）
TOP_K = 5                  # 每期持有檔數
ATR_LIMIT = 6.0            # 風控版波動上限 ATR10 <= 6.0%
STOCK_COST_LONG = 0.50     # 個股來回交易成本 0.50%
RETRAIN_STEP_DAYS = 60     # 每 60 個交易日滾動重訓一次

# 9 個前後半期方向完全一致的挖掘因子（因子名: 方向 +1 / -1）
SELECTED_FACTORS = {
    "pos_60d_range": 1,
    "ret_std_40d": 1,
    "ret_std_20d": 1,
    "bias_ma60": 1,
    "mom_60d": 1,
    "f_5d_ratio": 1,
    "vol_compress_10_60": 1,
    "f_20d_ratio": 1,
    "trust_minus_foreign_20d": -1,
}


def sfloat(v, default=0.0):
    try:
        val = float(v)
        return default if np.isnan(val) else val
    except Exception:
        return default


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML"}, timeout=20)
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def load_and_build():
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"找不到 {CACHE_PATH}")

    df = pd.read_parquet(CACHE_PATH)
    id_col = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_col].astype(str)
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for col in ["open", "max", "min", "close"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
    df = (
        df[df["close"] > 0]
        .sort_values(["code", "date"])
        .drop_duplicates(["code", "date"], keep="last")
        .reset_index(drop=True)
    )

    if "vol_lots" in df.columns:
        df["vol_lots"] = df["vol_lots"].apply(sfloat)
    elif "Trading_Volume" in df.columns:
        df["vol_lots"] = df["Trading_Volume"].apply(sfloat) / 1000.0
    else:
        df["vol_lots"] = 0.0

    g = df.groupby("code", group_keys=False)
    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) * 100.0

    # 9 大一致性因子計算
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    df["pos_60d_range"] = (df["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)

    df["ret_std_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20).std())
    df["ret_std_40d"] = g["ret_1d"].transform(lambda s: s.rolling(40).std())

    ma60 = g["close"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    df["bias_ma60"] = (df["close"] - ma60) / ma60
    df["mom_60d"] = g["close"].transform(lambda s: s / s.shift(60) - 1.0)

    df["vol_compress_10_60"] = (
        g["range_pct"].transform(lambda s: s.rolling(10).mean())
        / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    )

    vol_mean20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    active_factors = [
        "pos_60d_range", "ret_std_40d", "ret_std_20d",
        "bias_ma60", "mom_60d", "vol_compress_10_60"
    ]

    if "foreign_lots" in df.columns:
        df["foreign_lots"] = df["foreign_lots"].apply(sfloat)
        df["f_5d_ratio"] = g["foreign_lots"].transform(lambda s: s.rolling(5).sum()) / vol_mean20
        df["f_20d_ratio"] = g["foreign_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        active_factors.extend(["f_5d_ratio", "f_20d_ratio"])

    if "foreign_lots" in df.columns and "trust_lots" in df.columns:
        df["trust_lots"] = df["trust_lots"].apply(sfloat)
        t_20d_ratio = g["trust_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        df["trust_minus_foreign_20d"] = t_20d_ratio - df["f_20d_ratio"]
        active_factors.append("trust_minus_foreign_20d")

    # 計算純多因子線性等權排名分數（0 ~ 1）
    rank_cols = []
    for f in active_factors:
        r_col = f"_rk_{f}"
        rk = df.groupby("date")[f].rank(pct=True)
        df[r_col] = rk if SELECTED_FACTORS[f] > 0 else (1.0 - rk)
        rank_cols.append(r_col)
    df["linear_score"] = df[rank_cols].mean(axis=1)

    # 目標變數：未來 20 日報酬 > 當日中位數
    df["fwd_ret_20d"] = (g["close"].shift(-HORIZON) / df["close"] - 1.0) * 100.0
    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = (df["fwd_ret_20d"] > med).astype(float)
    df.loc[df["fwd_ret_20d"].isna(), "target_win_20d"] = np.nan

    return df, active_factors


def calc_equity_stats(period_rets_pct, horizon_days=20):
    if len(period_rets_pct) == 0:
        return {
            "periods": 0, "tot_ret_pct": 0.0, "cagr_pct": 0.0,
            "mdd_pct": 0.0, "wr_pct": 0.0, "sharpe": 0.0
        }
    r = np.asarray(period_rets_pct, dtype=float)
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r / 100.0)])
    peak = np.maximum.accumulate(eq)
    dd = (eq / peak - 1.0) * 100.0
    mdd = float(dd.min())
    tot_ret = float((eq[-1] - 1.0) * 100.0)
    years = (len(r) * horizon_days) / 252.0
    cagr = float((eq[-1] ** (1.0 / years) - 1.0) * 100.0) if (eq[-1] > 0 and years > 0) else 0.0
    wr = float((r > 0).mean() * 100.0)
    std_p = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / std_p) * np.sqrt(252.0 / horizon_days)) if std_p > 0 else 0.0

    return {
        "periods": int(len(r)),
        "tot_ret_pct": round(tot_ret, 1),
        "cagr_pct": round(cagr, 1),
        "mdd_pct": round(mdd, 1),
        "wr_pct": round(wr, 1),
        "sharpe": round(sharpe, 2),
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"⚔️ 啟動【T+20 終極對決：純多因子線性打分 vs LightGBM v4.0】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df, active_factors = load_and_build()
    tgt_col = "target_win_20d"
    ret_col = "fwd_ret_20d"

    sub = df.dropna(subset=active_factors + ["linear_score", tgt_col, ret_col]).copy()
    dates = sorted(sub["date"].unique())
    init_n = max(250, int(len(dates) * 0.5))

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 12,
        "max_depth": 3,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 3.0,
        "reg_lambda": 5.0,
        "n_estimators": 160,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    oos_list = []
    fi_accum = np.zeros(len(active_factors))
    n_folds = 0

    for i in range(init_n, len(dates), RETRAIN_STEP_DAYS):
        tr_end = i - HORIZON
        if tr_end < 120:
            continue
        tr = sub[sub["date"].isin(set(dates[:tr_end]))]
        te = sub[sub["date"].isin(set(dates[i : min(i + RETRAIN_STEP_DAYS, len(dates))]))].copy()
        if tr.empty or te.empty:
            continue

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(tr[active_factors], tr[tgt_col].astype(int))
        te["prob_lgb"] = model.predict_proba(te[active_factors])[:, 1]
        oos_list.append(te[["date", "code", "atr10_pct", ret_col, tgt_col, "linear_score", "prob_lgb"]])
        fi_accum += model.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_list, ignore_index=True)
    y_true = oos[tgt_col].astype(int)

    auc_lin = float(roc_auc_score(y_true, oos["linear_score"]))
    auc_lgb = float(roc_auc_score(y_true, oos["prob_lgb"]))

    def get_spread(score_col):
        q = oos.groupby("date")[score_col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]) if len(s) >= 8 else "Q2"
        )
        q1 = float(oos.loc[q == "Q1", ret_col].mean())
        q4 = float(oos.loc[q == "Q4", ret_col].mean())
        return round(q1, 2), round(q4, 2), round(q4 - q1, 2)

    q1_lin, q4_lin, sp_lin = get_spread("linear_score")
    q1_lgb, q4_lgb, sp_lgb = get_spread("prob_lgb")

    # 無重疊月頻（每 20 交易日）換股對決
    oos_dates = sorted(oos["date"].unique())
    rebal_dates = oos_dates[::HORIZON]

    rows = []
    for d in rebal_dates:
        day_df = oos[oos["date"] == d]
        lin_raw = day_df.sort_values("linear_score", ascending=False).head(TOP_K)
        lin_atr = day_df[day_df["atr10_pct"] <= ATR_LIMIT].sort_values("linear_score", ascending=False).head(TOP_K)
        lgb_raw = day_df.sort_values("prob_lgb", ascending=False).head(TOP_K)
        lgb_atr = day_df[day_df["atr10_pct"] <= ATR_LIMIT].sort_values("prob_lgb", ascending=False).head(TOP_K)

        rows.append({
            "date": d,
            "lin_raw_net": round(float(lin_raw[ret_col].mean() - STOCK_COST_LONG), 2) if not lin_raw.empty else 0.0,
            "lin_atr_net": round(float(lin_atr[ret_col].mean() - STOCK_COST_LONG), 2) if not lin_atr.empty else 0.0,
            "lgb_raw_net": round(float(lgb_raw[ret_col].mean() - STOCK_COST_LONG), 2) if not lgb_raw.empty else 0.0,
            "lgb_atr_net": round(float(lgb_atr[ret_col].mean() - STOCK_COST_LONG), 2) if not lgb_atr.empty else 0.0,
            "bench_gross": round(float(day_df[ret_col].mean()), 2) if not day_df.empty else 0.0,
        })

    rebal_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_REBAL_CSV), exist_ok=True)
    rebal_df.to_csv(OUT_REBAL_CSV, index=False, encoding="utf-8-sig")

    st_lin_raw = calc_equity_stats(rebal_df["lin_raw_net"], HORIZON)
    st_lin_atr = calc_equity_stats(rebal_df["lin_atr_net"], HORIZON)
    st_lgb_raw = calc_equity_stats(rebal_df["lgb_raw_net"], HORIZON)
    st_lgb_atr = calc_equity_stats(rebal_df["lgb_atr_net"], HORIZON)
    st_bench = calc_equity_stats(rebal_df["bench_gross"], HORIZON)

    fi_mean = fi_accum / max(1, n_folds)
    top_feats = (
        pd.DataFrame({"feature": active_factors, "gain": fi_mean})
        .sort_values("gain", ascending=False)
        .head(5)
    )

    # 最新交易日雙陣營 Top 5（ATR≤6%）
    latest_date = df["date"].max()
    latest_rows = df[df["date"] == latest_date].dropna(subset=active_factors + ["linear_score"]).copy()
    lin_top5_now, lgb_top5_now = [], []
    if not latest_rows.empty:
        final_model = lgb.LGBMClassifier(**lgb_params)
        final_model.fit(sub[active_factors], sub[tgt_col].astype(int))
        latest_rows["prob_lgb"] = final_model.predict_proba(latest_rows[active_factors])[:, 1]

        atr_pool = latest_rows[latest_rows["atr10_pct"] <= ATR_LIMIT]
        lin_top5_now = [
            f"{r['code']}({r['linear_score']*100:.0f}分)"
            for _, r in atr_pool.sort_values("linear_score", ascending=False).head(TOP_K).iterrows()
        ]
        lgb_top5_now = [
            f"{r['code']}({r['prob_lgb']*100:.0f}%)"
            for _, r in atr_pool.sort_values("prob_lgb", ascending=False).head(TOP_K).iterrows()
        ]

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "factors": active_factors,
        "oos_range": f"{oos['date'].min()} ~ {oos['date'].max()}",
        "oos_samples": int(len(oos)),
        "linear": {"auc": round(auc_lin, 3), "q1": q1_lin, "q4": q4_lin, "q4_minus_q1": sp_lin, "raw": st_lin_raw, "atr": st_lin_atr},
        "lgb_v4": {"auc": round(auc_lgb, 3), "q1": q1_lgb, "q4": q4_lgb, "q4_minus_q1": sp_lgb, "raw": st_lgb_raw, "atr": st_lgb_atr},
        "benchmark_gross": st_bench,
        "lgb_top_features": [{"feature": r["feature"], "gain": round(float(r["gain"]), 1)} for _, r in top_feats.iterrows()],
        "latest": {"date": latest_date, "lin_atr_top5": lin_top5_now, "lgb_atr_top5": lgb_top5_now},
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        f"⚔️ <b>【T+20 終極對決：線性多因子 vs LightGBM v4.0】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 盲測區間：{payload['oos_range']}（{len(oos):,} 筆｜精選 {len(active_factors)} 大一致因子）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🎯 橫截面排序力對比（Q1 最差 ➔ Q4 最好）：</b>",
        f"• 線性打分：AUC <b>{auc_lin:.3f}</b>｜Q4-Q1 <b>{sp_lin:+.2f}%</b>（{q1_lin:+.2f}% / {q4_lin:+.2f}%）",
        f"• LGB v4.0：AUC <b>{auc_lgb:.3f}</b>｜Q4-Q1 <b>{sp_lgb:+.2f}%</b>（{q1_lgb:+.2f}% / {q4_lgb:+.2f}%）",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>📅 每 20 日無重疊換股（{st_bench['periods']} 期｜Top {TOP_K}｜已扣 {STOCK_COST_LONG:.2f}%）：</b>",
        f"• 線性 原始：總 <b>{st_lin_raw['tot_ret_pct']:+.1f}%</b>｜年化 {st_lin_raw['cagr_pct']:+.1f}%｜MDD {st_lin_raw['mdd_pct']:.1f}%｜夏普 {st_lin_raw['sharpe']}",
        f"• 線性 ATR≤6%：總 <b>{st_lin_atr['tot_ret_pct']:+.1f}%</b>｜年化 {st_lin_atr['cagr_pct']:+.1f}%｜MDD {st_lin_atr['mdd_pct']:.1f}%｜夏普 <b>{st_lin_atr['sharpe']}</b>",
        f"• LGB 原始：總 <b>{st_lgb_raw['tot_ret_pct']:+.1f}%</b>｜年化 {st_lgb_raw['cagr_pct']:+.1f}%｜MDD {st_lgb_raw['mdd_pct']:.1f}%｜夏普 {st_lgb_raw['sharpe']}",
        f"• LGB ATR≤6%：總 <b>{st_lgb_atr['tot_ret_pct']:+.1f}%</b>｜年化 {st_lgb_atr['cagr_pct']:+.1f}%｜MDD {st_lgb_atr['mdd_pct']:.1f}%｜夏普 <b>{st_lgb_atr['sharpe']}</b>",
        f"• 全市場基準(毛)：總 {st_bench['tot_ret_pct']:+.1f}%｜年化 {st_bench['cagr_pct']:+.1f}%｜MDD {st_bench['mdd_pct']:.1f}%｜夏普 {st_bench['sharpe']}",
        "━━━━━━━━━━━━━━━━━━",
        f"🧠 LGB Top 5 特徵：{', '.join(x['feature'] for x in payload['lgb_top_features'])}",
        f"📍 <b>最新 ({latest_date}) ATR≤6% Top 5：</b>",
        f"• 線性：{', '.join(lin_top5_now)}",
        f"• LGB：{', '.join(lgb_top5_now)}",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
