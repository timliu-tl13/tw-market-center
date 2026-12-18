import os
import json
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb

warnings.filterwarnings("ignore")

CACHE_PATH = "data/stock_5y_cache.parquet"
OUT_CSV_PATH = "data/timing_luck_20offsets.csv"
OUT_JSON_PATH = "public/timing_luck_report.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20
IS_END_DATE = "2024-05-20"
OOS_START_DATE = "2024-07-01"
TOP_N_FACTORS = 9
TOP_K = 5
STOCK_COST_LONG = 0.50
RETRAIN_STEP_DAYS = 60

LGB_PARAMS = {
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


def build_candidate_factors(df):
    g = df.groupby("code", group_keys=False)

    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
    df["dollar_vol"] = df["close"] * df["vol_lots"]
    df["up_vol"] = np.where(df["ret_1d"] > 0, df["vol_lots"], 0.0)
    df["dn_vol"] = np.where(df["ret_1d"] < 0, df["vol_lots"], 0.0)
    df["overnight_ret"] = (df["open"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / (df["max"] - df["min"]).replace(0, np.nan)
    df["upper_sh"] = (df["max"] - df[["open", "close"]].max(axis=1)) / (df["max"] - df["min"]).replace(0, np.nan)
    df["lower_sh"] = (df[["open", "close"]].min(axis=1) - df["min"]) / (df["max"] - df["min"]).replace(0, np.nan)
    df["sh_asym"] = df["lower_sh"] - df["upper_sh"]

    factors = []

    for w in (5, 10, 20, 60):
        name = f"mom_{w}d"
        df[name] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
        factors.append(name)
    df["mom_accel_5_20"] = df["mom_5d"] - (df["mom_20d"] / 4.0)
    df["mom_accel_10_60"] = df["mom_10d"] - (df["mom_60d"] / 6.0)
    factors.extend(["mom_accel_5_20", "mom_accel_10_60"])

    for w in (10, 20):
        df[f"overnight_sum_{w}d"] = g["overnight_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_sum_{w}d"] = g["intraday_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_minus_on_{w}d"] = df[f"intraday_sum_{w}d"] - df[f"overnight_sum_{w}d"]
        factors.extend([f"overnight_sum_{w}d", f"intraday_sum_{w}d", f"intraday_minus_on_{w}d"])

    for w in (20, 40):
        df[f"ret_skew_{w}d"] = g["ret_1d"].transform(lambda s, win=w: s.rolling(win).skew())
        df[f"ret_std_{w}d"] = g["ret_1d"].transform(lambda s, win=w: s.rolling(win).std())
        factors.extend([f"ret_skew_{w}d", f"ret_std_{w}d"])
    df["vol_compress_5_20"] = (
        g["range_pct"].transform(lambda s: s.rolling(5).mean())
        / g["range_pct"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    )
    df["vol_compress_10_60"] = (
        g["range_pct"].transform(lambda s: s.rolling(10).mean())
        / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    )
    factors.extend(["vol_compress_5_20", "vol_compress_10_60"])

    for w in (10, 20):
        df[f"pv_corr_{w}d"] = g.apply(lambda x: x["close"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        df[f"rv_corr_{w}d"] = g.apply(lambda x: x["ret_1d"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    for w in (10, 20):
        u_sum = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_sum = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_sum / d_sum
        factors.append(f"up_dn_vol_ratio_{w}d")

    df["amihud_20d"] = g.apply(
        lambda x: (x["ret_1d"].abs() / x["dollar_vol"].replace(0, np.nan)).rolling(20).mean()
    ).reset_index(level=0, drop=True)
    vol_mean20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    vol_std20 = g["vol_lots"].transform(lambda s: s.rolling(20).std())
    df["vol_cv_20d"] = vol_std20 / vol_mean20
    factors.extend(["amihud_20d", "vol_cv_20d"])

    df["sh_asym_10d"] = g["sh_asym"].transform(lambda s: s.rolling(10).mean())
    df["body_ratio_10d"] = g["body_ratio"].transform(lambda s: s.rolling(10).mean())
    factors.extend(["sh_asym_10d", "body_ratio_10d"])

    ma20 = g["close"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    df["bias_ma20"] = (df["close"] - ma20) / ma20
    df["bias_ma60"] = (df["close"] - ma60) / ma60
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    df["pos_60d_range"] = (df["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)
    factors.extend(["bias_ma20", "bias_ma60", "pos_60d_range"])

    has_f = "foreign_lots" in df.columns
    has_t = "trust_lots" in df.columns
    if has_f:
        df["foreign_lots"] = df["foreign_lots"].apply(sfloat)
        df["f_5d_ratio"] = g["foreign_lots"].transform(lambda s: s.rolling(5).sum()) / vol_mean20
        df["f_20d_ratio"] = g["foreign_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        df["f_accel"] = df["f_5d_ratio"] - (df["f_20d_ratio"] / 4.0)
        factors.extend(["f_5d_ratio", "f_20d_ratio", "f_accel"])
    if has_t:
        df["trust_lots"] = df["trust_lots"].apply(sfloat)
        df["t_5d_ratio"] = g["trust_lots"].transform(lambda s: s.rolling(5).sum()) / vol_mean20
        df["t_20d_ratio"] = g["trust_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        df["t_accel"] = df["t_5d_ratio"] - (df["t_20d_ratio"] / 4.0)
        factors.extend(["t_5d_ratio", "t_20d_ratio", "t_accel"])
    if has_f and has_t:
        df["trust_minus_foreign_20d"] = df["t_20d_ratio"] - df["f_20d_ratio"]
        df["both_inst_20d"] = df["t_20d_ratio"] + df["f_20d_ratio"]
        factors.extend(["trust_minus_foreign_20d", "both_inst_20d"])

    df["fwd_ret_20d"] = (g["close"].shift(-HORIZON) / df["close"] - 1.0) * 100.0
    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = (df["fwd_ret_20d"] > med).astype(float)
    df.loc[df["fwd_ret_20d"].isna(), "target_win_20d"] = np.nan
    return df, factors


def select_factors_is_only(df, factors):
    is_df = df[(df["date"] <= IS_END_DATE) & df["fwd_ret_20d"].notna()].copy()
    rows = []
    for f in factors:
        tmp = is_df[["date", f, "fwd_ret_20d"]].dropna()
        if tmp.empty:
            continue
        daily_ic = (
            tmp.groupby("date")
            .filter(lambda x: len(x) >= 15)
            .groupby("date")
            .apply(lambda x: x[f].corr(x["fwd_ret_20d"], method="spearman"))
            .dropna()
        )
        if len(daily_ic) < 80:
            continue
        mean_ic = float(daily_ic.mean())
        std_ic = float(daily_ic.std(ddof=1))
        icir = (mean_ic / std_ic) if std_ic > 0 else 0.0
        rows.append({"factor": f, "abs_icir": abs(icir)})
    return pd.DataFrame(rows).sort_values("abs_icir", ascending=False).head(TOP_N_FACTORS)["factor"].tolist()


def calc_stats(period_rets_pct, horizon_days=20):
    r = np.asarray(period_rets_pct, dtype=float)
    if len(r) == 0:
        return {"periods": 0, "tot_ret": 0.0, "cagr": 0.0, "mdd": 0.0, "sharpe": 0.0}
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r / 100.0)])
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq / peak - 1.0) * 100.0).min())
    tot_ret = float((eq[-1] - 1.0) * 100.0)
    years = (len(r) * horizon_days) / 252.0
    cagr = float((eq[-1] ** (1.0 / years) - 1.0) * 100.0) if (eq[-1] > 0 and years > 0) else 0.0
    std_p = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float((r.mean() / std_p) * np.sqrt(252.0 / horizon_days)) if std_p > 0 else 0.0
    return {
        "periods": int(len(r)),
        "tot_ret": round(tot_ret, 1),
        "cagr": round(cagr, 1),
        "mdd": round(mdd, 1),
        "sharpe": round(sharpe, 2),
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🎲 啟動【T+20 零偷看 LightGBM・20 起點 Timing Luck 壓力測試】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df = pd.read_parquet(CACHE_PATH)
    id_col = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_col].astype(str)
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for col in ["open", "max", "min", "close"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
    df = df[df["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    if "vol_lots" in df.columns:
        df["vol_lots"] = df["vol_lots"].apply(sfloat)
    elif "Trading_Volume" in df.columns:
        df["vol_lots"] = df["Trading_Volume"].apply(sfloat) / 1000.0
    else:
        df["vol_lots"] = 0.0

    df, all_factors = build_candidate_factors(df)
    active_factors = select_factors_is_only(df, all_factors)

    sub = df.dropna(subset=active_factors + ["target_win_20d", "fwd_ret_20d"]).copy()
    all_dates = sorted(sub["date"].unique())
    oos_dates_all = [d for d in all_dates if d >= OOS_START_DATE]

    # 先跑出完整的逐日 OOS 預測
    oos_list = []
    start_idx = all_dates.index(oos_dates_all[0])
    for i in range(start_idx, len(all_dates), RETRAIN_STEP_DAYS):
        tr_end = i - HORIZON
        tr = sub[sub["date"].isin(set(all_dates[:tr_end]))]
        te = sub[sub["date"].isin(set(all_dates[i : min(i + RETRAIN_STEP_DAYS, len(all_dates))]))].copy()
        if tr.empty or te.empty:
            continue
        model = lgb.LGBMClassifier(**LGB_PARAMS)
        model.fit(tr[active_factors], tr["target_win_20d"].astype(int))
        te["prob_lgb"] = model.predict_proba(te[active_factors])[:, 1]
        oos_list.append(te[["date", "code", "fwd_ret_20d", "prob_lgb"]])

    oos = pd.concat(oos_list, ignore_index=True)
    oos_dates = sorted(oos["date"].unique())

    # 預先計算每一天的 Top 5 淨報酬與全市場毛報酬
    daily_top5_net = {}
    daily_bench_gross = {}
    for d, g_df in oos.groupby("date"):
        t5 = g_df.sort_values("prob_lgb", ascending=False).head(TOP_K)
        daily_top5_net[d] = float(t5["fwd_ret_20d"].mean() - STOCK_COST_LONG)
        daily_bench_gross[d] = float(g_df["fwd_ret_20d"].mean())

    # 跑遍 Offset 0 ~ 19
    offset_rows = []
    for offset in range(HORIZON):
        rebal_dates = oos_dates[offset::HORIZON]
        r_lgb = [daily_top5_net[d] for d in rebal_dates]
        r_bm = [daily_bench_gross[d] for d in rebal_dates]
        st_l = calc_stats(r_lgb, HORIZON)
        st_b = calc_stats(r_bm, HORIZON)
        offset_rows.append({
            "offset": offset,
            "first_date": rebal_dates[0],
            "periods": st_l["periods"],
            "lgb_tot_ret": st_l["tot_ret"],
            "lgb_cagr": st_l["cagr"],
            "lgb_mdd": st_l["mdd"],
            "lgb_sharpe": st_l["sharpe"],
            "bm_cagr": st_b["cagr"],
            "bm_mdd": st_b["mdd"],
            "bm_sharpe": st_b["sharpe"],
            "beat_cagr": st_l["cagr"] > st_b["cagr"],
            "beat_sharpe": st_l["sharpe"] > st_b["sharpe"],
        })

    res_df = pd.DataFrame(offset_rows)
    os.makedirs(os.path.dirname(OUT_CSV_PATH), exist_ok=True)
    res_df.to_csv(OUT_CSV_PATH, index=False, encoding="utf-8-sig")

    summary = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "oos_range": f"{oos_dates[0]} ~ {oos_dates[-1]}",
        "is_factors": active_factors,
        "beat_cagr_cnt": int(res_df["beat_cagr"].sum()),
        "beat_sharpe_cnt": int(res_df["beat_sharpe"].sum()),
        "lgb_cagr_median": round(float(res_df["lgb_cagr"].median()), 1),
        "lgb_cagr_mean": round(float(res_df["lgb_cagr"].mean()), 1),
        "lgb_cagr_min": round(float(res_df["lgb_cagr"].min()), 1),
        "lgb_cagr_max": round(float(res_df["lgb_cagr"].max()), 1),
        "lgb_mdd_median": round(float(res_df["lgb_mdd"].median()), 1),
        "lgb_mdd_worst": round(float(res_df["lgb_mdd"].min()), 1),
        "lgb_sharpe_median": round(float(res_df["lgb_sharpe"].median()), 2),
        "lgb_sharpe_min": round(float(res_df["lgb_sharpe"].min()), 2),
        "lgb_sharpe_max": round(float(res_df["lgb_sharpe"].max()), 2),
        "bm_cagr_median": round(float(res_df["bm_cagr"].median()), 1),
        "bm_mdd_median": round(float(res_df["bm_mdd"].median()), 1),
        "bm_sharpe_median": round(float(res_df["bm_sharpe"].median()), 2),
        "offset_0_cagr": round(float(res_df.loc[res_df["offset"] == 0, "lgb_cagr"].iloc[0]), 1),
        "offset_0_sharpe": round(float(res_df.loc[res_df["offset"] == 0, "lgb_sharpe"].iloc[0]), 2),
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        f"🎲 <b>【T+20 Timing Luck 壓力測試（20 種換股起點）】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📅 零偷看 OOS：{summary['oos_range']}（扣 {STOCK_COST_LONG:.2f}% 成本）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🏆 20 條曲線對決全市場毛基準：</b>",
        f"• 年化贏過基準：<b>{summary['beat_cagr_cnt']} / 20</b> 個起點",
        f"• 夏普贏過基準：<b>{summary['beat_sharpe_cnt']} / 20</b> 個起點",
        "━━━━━━━━━━━━━━━━━━",
        "<b>📊 LightGBM Top 5 分布（20 起點）：</b>",
        f"• 年化報酬：中位 <b>{summary['lgb_cagr_median']:+.1f}%</b>｜平均 {summary['lgb_cagr_mean']:+.1f}%（最差 {summary['lgb_cagr_min']:+.1f}% / 最佳 {summary['lgb_cagr_max']:+.1f}%）",
        f"• 最大回撤：中位 <b>{summary['lgb_mdd_median']:.1f}%</b>（最慘 {summary['lgb_mdd_worst']:.1f}%）",
        f"• 夏普比率：中位 <b>{summary['lgb_sharpe_median']:.2f}</b>（最差 {summary['lgb_sharpe_min']:.2f} / 最佳 {summary['lgb_sharpe_max']:.2f}）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>📏 全市場基準（毛報酬）中位數：</b>",
        f"• 年化 {summary['bm_cagr_median']:+.1f}%｜MDD {summary['bm_mdd_median']:.1f}%｜夏普 {summary['bm_sharpe_median']:.2f}",
        f"• 原 Offset 0 對照：年化 {summary['offset_0_cagr']:+.1f}% / 夏普 {summary['offset_0_sharpe']:.2f}",
        "━━━━━━━━━━━━━━━━━━",
        f"📄 明細存檔：<code>{OUT_CSV_PATH}</code>",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
