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
OUT_CSV_PATH = "data/zero_leak_rebal.csv"
OUT_JSON_PATH = "public/zero_leak_report.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20               # T+20 波段
IS_END_DATE = "2024-05-20" # 因子挖掘截止日（含）
OOS_START_DATE = "2024-07-01"  # 盲測開始日（中間保留 >20 交易日 embargo）
TOP_N_FACTORS = 9          # 自動挑選前半段 |ICIR| 前 9 名
TOP_K = 5                  # 每期持有檔數
ATR_LIMIT = 6.0            # 風控版波動上限 ATR10 <= 6.0%
STOCK_COST_LONG = 0.50     # 個股來回交易成本 0.50%
RETRAIN_STEP_DAYS = 60     # LightGBM 每 60 交易日滾動重訓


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
    """與 mine_stock_factors.py 完全相同的 39 個候選因子"""
    g = df.groupby("code", group_keys=False)

    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) * 100.0
    df["dollar_vol"] = df["close"] * df["vol_lots"]
    df["signed_vol"] = np.where(df["close"] >= df["open"], df["vol_lots"], -df["vol_lots"])
    df["up_vol"] = np.where(df["ret_1d"] > 0, df["vol_lots"], 0.0)
    df["dn_vol"] = np.where(df["ret_1d"] < 0, df["vol_lots"], 0.0)
    df["overnight_ret"] = (df["open"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / (df["max"] - df["min"]).replace(0, np.nan)
    df["upper_sh"] = (df["max"] - df[["open", "close"]].max(axis=1)) / (df["max"] - df["min"]).replace(0, np.nan)
    df["lower_sh"] = (df[["open", "close"]].min(axis=1) - df["min"]) / (df["max"] - df["min"]).replace(0, np.nan)
    df["sh_asym"] = df["lower_sh"] - df["upper_sh"]

    factors = []

    # 1. 多週期動能與加速度
    for w in (5, 10, 20, 60):
        name = f"mom_{w}d"
        df[name] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
        factors.append(name)
    df["mom_accel_5_20"] = df["mom_5d"] - (df["mom_20d"] / 4.0)
    df["mom_accel_10_60"] = df["mom_10d"] - (df["mom_60d"] / 6.0)
    factors.extend(["mom_accel_5_20", "mom_accel_10_60"])

    # 2. 隔夜 vs 日內累積報酬
    for w in (10, 20):
        df[f"overnight_sum_{w}d"] = g["overnight_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_sum_{w}d"] = g["intraday_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_minus_on_{w}d"] = df[f"intraday_sum_{w}d"] - df[f"overnight_sum_{w}d"]
        factors.extend([f"overnight_sum_{w}d", f"intraday_sum_{w}d", f"intraday_minus_on_{w}d"])

    # 3. 報酬偏態與波動率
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

    # 4. 價量相關性
    for w in (10, 20):
        df[f"pv_corr_{w}d"] = g.apply(lambda x: x["close"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        df[f"rv_corr_{w}d"] = g.apply(lambda x: x["ret_1d"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    # 5. 上漲量 vs 下跌量比值
    for w in (10, 20):
        u_sum = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_sum = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_sum / d_sum
        factors.append(f"up_dn_vol_ratio_{w}d")

    # 6. Amihud 與成交量穩定度
    df["amihud_20d"] = g.apply(
        lambda x: (x["ret_1d"].abs() / x["dollar_vol"].replace(0, np.nan)).rolling(20).mean()
    ).reset_index(level=0, drop=True)
    vol_mean20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    vol_std20 = g["vol_lots"].transform(lambda s: s.rolling(20).std())
    df["vol_cv_20d"] = vol_std20 / vol_mean20
    factors.extend(["amihud_20d", "vol_cv_20d"])

    # 7. K棒結構
    df["sh_asym_10d"] = g["sh_asym"].transform(lambda s: s.rolling(10).mean())
    df["body_ratio_10d"] = g["body_ratio"].transform(lambda s: s.rolling(10).mean())
    factors.extend(["sh_asym_10d", "body_ratio_10d"])

    # 8. 均線乖離與區間位置
    ma20 = g["close"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    df["bias_ma20"] = (df["close"] - ma20) / ma20
    df["bias_ma60"] = (df["close"] - ma60) / ma60
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    df["pos_60d_range"] = (df["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)
    factors.extend(["bias_ma20", "bias_ma60", "pos_60d_range"])

    # 9. 法人籌碼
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
    """嚴格只在 IS_END_DATE（含）之前挑選因子，完全不碰 OOS 資料"""
    is_df = df[(df["date"] <= IS_END_DATE) & df["fwd_ret_20d"].notna()].copy()
    is_dates = sorted(is_df["date"].unique())
    mid_date = is_dates[len(is_dates) // 2]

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
        ic_h1 = float(daily_ic[daily_ic.index < mid_date].mean())
        ic_h2 = float(daily_ic[daily_ic.index >= mid_date].mean())
        rows.append({
            "factor": f,
            "is_ic": round(mean_ic, 4),
            "is_icir": round(icir, 3),
            "abs_icir": round(abs(icir), 3),
            "sign": 1 if mean_ic >= 0 else -1,
            "is_consistent": bool((ic_h1 * ic_h2) > 0),
        })

    ic_df = pd.DataFrame(rows).sort_values("abs_icir", ascending=False).reset_index(drop=True)
    # 客觀挑選 IS 內 |ICIR| 前 TOP_N_FACTORS 名（不做人工干預）
    picked = ic_df.head(TOP_N_FACTORS).copy()
    return picked, is_dates[0], is_dates[-1]


def calc_equity_stats(period_rets_pct, horizon_days=20):
    if len(period_rets_pct) == 0:
        return {"periods": 0, "tot_ret_pct": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "wr_pct": 0.0, "sharpe": 0.0}
    r = np.asarray(period_rets_pct, dtype=float)
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r / 100.0)])
    peak = np.maximum.accumulate(eq)
    mdd = float(((eq / peak - 1.0) * 100.0).min())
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
    print(f"🔒 啟動【零偷看嚴格驗證：IS ≤ {IS_END_DATE} 挖因子 ➔ OOS ≥ {OOS_START_DATE} 盲測】...")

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
    picked_df, is_start, is_end = select_factors_is_only(df, all_factors)
    selected = dict(zip(picked_df["factor"], picked_df["sign"]))
    active_factors = list(selected.keys())

    # 計算純多因子線性分數（嚴格用 IS 鎖定的正負號）
    rank_cols = []
    for f, sgn in selected.items():
        r_col = f"_rk_{f}"
        rk = df.groupby("date")[f].rank(pct=True)
        df[r_col] = rk if sgn > 0 else (1.0 - rk)
        rank_cols.append(r_col)
    df["linear_score"] = df[rank_cols].mean(axis=1)

    # 準備 OOS 盲測與 LightGBM 滾動訓練資料
    sub = df.dropna(subset=active_factors + ["linear_score", "target_win_20d", "fwd_ret_20d"]).copy()
    all_dates = sorted(sub["date"].unique())
    oos_dates_all = [d for d in all_dates if d >= OOS_START_DATE]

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
    start_idx = all_dates.index(oos_dates_all[0])
    for i in range(start_idx, len(all_dates), RETRAIN_STEP_DAYS):
        tr_end = i - HORIZON
        tr = sub[sub["date"].isin(set(all_dates[:tr_end]))]
        te = sub[sub["date"].isin(set(all_dates[i : min(i + RETRAIN_STEP_DAYS, len(all_dates))]))].copy()
        if tr.empty or te.empty:
            continue
        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(tr[active_factors], tr["target_win_20d"].astype(int))
        te["prob_lgb"] = model.predict_proba(te[active_factors])[:, 1]
        oos_list.append(te[["date", "code", "atr10_pct", "fwd_ret_20d", "target_win_20d", "linear_score", "prob_lgb"]])

    oos = pd.concat(oos_list, ignore_index=True)
    y_true = oos["target_win_20d"].astype(int)

    auc_lin = float(roc_auc_score(y_true, oos["linear_score"]))
    auc_lgb = float(roc_auc_score(y_true, oos["prob_lgb"]))

    def get_spread(col):
        q = oos.groupby("date")[col].transform(
            lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]) if len(s) >= 8 else "Q2"
        )
        q1 = float(oos.loc[q == "Q1", "fwd_ret_20d"].mean())
        q4 = float(oos.loc[q == "Q4", "fwd_ret_20d"].mean())
        return round(q1, 2), round(q4, 2), round(q4 - q1, 2)

    q1_lin, q4_lin, sp_lin = get_spread("linear_score")
    q1_lgb, q4_lgb, sp_lgb = get_spread("prob_lgb")

    # 無重疊月頻換股盲測
    oos_dates = sorted(oos["date"].unique())
    rebal_dates = oos_dates[::HORIZON]
    rows = []
    for d in rebal_dates:
        day_df = oos[oos["date"] == d]
        lin_raw = day_df.sort_values("linear_score", ascending=False).head(TOP_K)
        lin_atr = day_df[day_df["atr10_pct"] <= ATR_LIMIT].sort_values("linear_score", ascending=False).head(TOP_K)
        lgb_raw = day_df.sort_values("prob_lgb", ascending=False).head(TOP_K)
        rows.append({
            "date": d,
            "lin_raw_net": round(float(lin_raw["fwd_ret_20d"].mean() - STOCK_COST_LONG), 2) if not lin_raw.empty else 0.0,
            "lin_atr_net": round(float(lin_atr["fwd_ret_20d"].mean() - STOCK_COST_LONG), 2) if not lin_atr.empty else 0.0,
            "lgb_raw_net": round(float(lgb_raw["fwd_ret_20d"].mean() - STOCK_COST_LONG), 2) if not lgb_raw.empty else 0.0,
            "bench_gross": round(float(day_df["fwd_ret_20d"].mean()), 2) if not day_df.empty else 0.0,
        })

    rebal_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_CSV_PATH), exist_ok=True)
    rebal_df.to_csv(OUT_CSV_PATH, index=False, encoding="utf-8-sig")

    st_lin_raw = calc_equity_stats(rebal_df["lin_raw_net"], HORIZON)
    st_lin_atr = calc_equity_stats(rebal_df["lin_atr_net"], HORIZON)
    st_lgb_raw = calc_equity_stats(rebal_df["lgb_raw_net"], HORIZON)
    st_bench = calc_equity_stats(rebal_df["bench_gross"], HORIZON)

    picked_summary = picked_df[["factor", "is_ic", "is_icir", "sign"]].to_dict("records")
    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "is_range": f"{is_start} ~ {is_end}",
        "oos_range": f"{oos['date'].min()} ~ {oos['date'].max()}",
        "oos_samples": int(len(oos)),
        "selected_factors_is": picked_summary,
        "linear": {"auc": round(auc_lin, 3), "q1": q1_lin, "q4": q4_lin, "q4_minus_q1": sp_lin, "raw": st_lin_raw, "atr": st_lin_atr},
        "lgb": {"auc": round(auc_lgb, 3), "q1": q1_lgb, "q4": q4_lgb, "q4_minus_q1": sp_lgb, "raw": st_lgb_raw},
        "benchmark_gross": st_bench,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        f"🔒 <b>【T+20 零偷看嚴格盲測報告】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"• 挖因子區間（IS）：{is_start} ~ {is_end}",
        f"• 隔離期（Embargo）：{IS_END_DATE} ➔ {OOS_START_DATE}",
        f"• 純盲測區間（OOS）：{payload['oos_range']}（{len(oos):,} 筆）",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>🧬 僅靠前半段自動挑出的 Top {TOP_N_FACTORS} 因子：</b>",
        *[
            f"  {i+1}. <code>{r['factor']}</code> ({'+' if r['sign']>0 else '-'}｜IS IC {r['is_ic']:+.3f} / ICIR {r['is_icir']:+.2f})"
            for i, r in enumerate(picked_summary)
        ],
        "━━━━━━━━━━━━━━━━━━",
        "<b>🎯 純盲測排序力（Q1 ➔ Q4）：</b>",
        f"• 線性打分：AUC <b>{auc_lin:.3f}</b>｜Q4-Q1 <b>{sp_lin:+.2f}%</b>（{q1_lin:+.2f}% / {q4_lin:+.2f}%）",
        f"• LightGBM：AUC <b>{auc_lgb:.3f}</b>｜Q4-Q1 <b>{sp_lgb:+.2f}%</b>（{q1_lgb:+.2f}% / {q4_lgb:+.2f}%）",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>📅 每 20 日無重疊換股（{st_bench['periods']} 期｜Top {TOP_K}｜已扣 {STOCK_COST_LONG:.2f}%）：</b>",
        f"• 線性 原始：總 <b>{st_lin_raw['tot_ret_pct']:+.1f}%</b>｜年化 {st_lin_raw['cagr_pct']:+.1f}%｜MDD {st_lin_raw['mdd_pct']:.1f}%｜夏普 <b>{st_lin_raw['sharpe']}</b>",
        f"• 線性 ATR≤6%：總 <b>{st_lin_atr['tot_ret_pct']:+.1f}%</b>｜年化 {st_lin_atr['cagr_pct']:+.1f}%｜MDD {st_lin_atr['mdd_pct']:.1f}%｜夏普 {st_lin_atr['sharpe']}",
        f"• LGB 原始：總 {st_lgb_raw['tot_ret_pct']:+.1f}%｜年化 {st_lgb_raw['cagr_pct']:+.1f}%｜MDD {st_lgb_raw['mdd_pct']:.1f}%｜夏普 {st_lgb_raw['sharpe']}",
        f"• 全市場基準(毛)：總 {st_bench['tot_ret_pct']:+.1f}%｜年化 {st_bench['cagr_pct']:+.1f}%｜MDD {st_bench['mdd_pct']:.1f}%｜夏普 {st_bench['sharpe']}",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
