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
OUT_JSON_PATH = "public/stock_ml_latest.json"
OUT_REBAL_CSV = "data/stock_ml_v3_rebal.csv"
MODEL_SAVE_PATH = "data/stock_t20_lgb_model.txt"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20               # T+20 波段（約 1 個月）
TOP_K = 5                  # 每期持有檔數
ATR_LIMIT = 6.0            # 風控版波動上限 ATR10 <= 6.0%
HARD_SL_PCT = -8.0         # 持有期間內硬停損測試 (-8.0%)
STOCK_COST_LONG = 0.50     # 個股來回交易成本 0.50%（手續費+證交稅）
RETRAIN_STEP_DAYS = 60     # 每 60 個交易日滾動重訓一次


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


def load_and_prepare():
    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"找不到 {CACHE_PATH}")

    df = pd.read_parquet(CACHE_PATH)
    if df.empty:
        raise ValueError(f"{CACHE_PATH} 是空的")

    print(f"🔎 讀取 {CACHE_PATH}：{df.shape}｜欄位：{list(df.columns)}")
    id_col = "code" if "code" in df.columns else ("stock_id" if "stock_id" in df.columns else None)
    if not id_col or "date" not in df.columns:
        raise ValueError(f"缺少必要欄位，實際欄位：{list(df.columns)}")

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
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"] * 100.0
    df["ret_3d"] = (df["close"] / g["close"].shift(3) - 1.0) * 100.0
    df["ret_5d"] = (df["close"] / g["close"].shift(5) - 1.0) * 100.0
    df["ret_20d"] = (df["close"] / g["close"].shift(20) - 1.0) * 100.0

    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan) * 100.0
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean())
    ma20 = g["close"].transform(lambda s: s.rolling(20).mean())
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean())
    df["bias_ma20"] = (df["close"] - ma20) / ma20.replace(0, np.nan) * 100.0
    df["bias_ma60"] = (df["close"] - ma60) / ma60.replace(0, np.nan) * 100.0

    vol_ma5 = g["vol_lots"].transform(lambda s: s.rolling(5).mean())
    vol_ma20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean())
    prev_vol = g["vol_lots"].shift(1).replace(0, np.nan)
    df["vr1"] = df["vol_lots"] / prev_vol
    df["vr5"] = df["vol_lots"] / vol_ma5.replace(0, np.nan)
    df["vol_contraction_3d"] = g["vol_lots"].transform(lambda s: s.rolling(3).mean()) / vol_ma20.replace(0, np.nan)

    day_rng = (df["max"] - df["min"]).replace(0, np.nan)
    df["upper_shadow_ratio"] = (df["max"] - df[["open", "close"]].max(axis=1)) / day_rng
    df["close_pos"] = (df["close"] - df["min"]) / day_rng

    # 法人籌碼連續性特徵（若 cache 內有就自動計算 1/3/10/20 日佔比）
    extra_feats = []
    for base_col in ["foreign_lots", "trust_lots"]:
        if base_col in df.columns:
            df[base_col] = df[base_col].apply(sfloat)
            ratio_1d = f"{base_col}_ratio"
            df[ratio_1d] = df[base_col] / vol_ma20.replace(0, np.nan)
            extra_feats.append(ratio_1d)
            for w in (3, 10, 20):
                sum_col = g[base_col].transform(lambda s, win=w: s.rolling(win).sum())
                ratio_w = f"{base_col}_{w}d_ratio"
                df[ratio_w] = sum_col / vol_ma20.replace(0, np.nan)
                extra_feats.append(ratio_w)

    # 橫截面相對強度排名
    df["cs_ret_5d_rank"] = df.groupby("date")["ret_5d"].rank(pct=True)
    df["cs_bias20_rank"] = df.groupby("date")["bias_ma20"].rank(pct=True)
    df["cs_atr10_rank"] = df.groupby("date")["atr10_pct"].rank(pct=True)
    df["cs_vr5_rank"] = df.groupby("date")["vr5"].rank(pct=True)

    # 市場寬度 / 大盤環境特徵（免外部 API）
    df["mkt_ret_20d"] = df.groupby("date")["ret_20d"].transform("mean")
    df["above_ma20"] = (df["bias_ma20"] > 0).astype(float)
    df["above_ma60"] = (df["bias_ma60"] > 0).astype(float)
    df["mkt_pct_above_ma20"] = df.groupby("date")["above_ma20"].transform("mean") * 100.0
    df["mkt_pct_above_ma60"] = df.groupby("date")["above_ma60"].transform("mean") * 100.0

    # 目標變數：未來 20 日報酬 > 當日中位數
    df["fwd_ret_20d"] = (g["close"].shift(-HORIZON) / df["close"] - 1.0) * 100.0
    # 未來 20 日盤中最低價（用於回測硬停損 -8%）
    df["fwd_min_20d"] = g["min"].transform(lambda s: s.iloc[::-1].shift(1).rolling(HORIZON, min_periods=1).min().iloc[::-1])
    df["fwd_min_ret_20d"] = (df["fwd_min_20d"] / df["close"] - 1.0) * 100.0

    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = (df["fwd_ret_20d"] > med).astype(float)
    df.loc[df["fwd_ret_20d"].isna(), "target_win_20d"] = np.nan

    base_feats = [
        "ret_1d", "ret_3d", "ret_5d", "ret_20d",
        "bias_ma20", "bias_ma60", "atr10_pct",
        "vr1", "vr5", "vol_contraction_3d",
        "upper_shadow_ratio", "close_pos",
        "cs_ret_5d_rank", "cs_bias20_rank", "cs_atr10_rank", "cs_vr5_rank",
        "mkt_ret_20d", "mkt_pct_above_ma20", "mkt_pct_above_ma60",
    ]
    feature_cols = base_feats + extra_feats
    return df, feature_cols


def get_regime_exposure(mkt_above_ma60):
    """依全市場站上季線比例決定曝險權重"""
    if pd.isna(mkt_above_ma60):
        return 0.5
    if mkt_above_ma60 >= 50.0:
        return 1.0
    if mkt_above_ma60 >= 35.0:
        return 0.5
    return 0.0


def calc_equity_stats(period_rets_pct, horizon_days=20):
    """計算無重疊換股資金曲線指標"""
    if len(period_rets_pct) == 0:
        return {
            "periods": 0, "tot_ret_pct": 0.0, "cagr_pct": 0.0,
            "mdd_pct": 0.0, "wr_pct": 0.0, "avg_period_pct": 0.0, "sharpe": 0.0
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
    avg_p = float(r.mean())
    std_p = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    ann_factor = np.sqrt(252.0 / horizon_days)
    sharpe = float((avg_p / std_p) * ann_factor) if std_p > 0 else 0.0

    return {
        "periods": int(len(r)),
        "tot_ret_pct": round(tot_ret, 1),
        "cagr_pct": round(cagr, 1),
        "mdd_pct": round(mdd, 1),
        "wr_pct": round(wr, 1),
        "avg_period_pct": round(avg_p, 2),
        "sharpe": round(sharpe, 2),
    }


def run_stock_ml_v3():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🚀 啟動【個股 T+20 LightGBM v3.0・低溫降倉＋停損防線＋模型存檔】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    df, feature_cols = load_and_prepare()
    tgt_col = "target_win_20d"
    ret_col = "fwd_ret_20d"

    sub = df.dropna(subset=feature_cols + [tgt_col, ret_col]).copy()
    dates = sorted(sub["date"].unique())
    init_n = max(250, int(len(dates) * 0.5))

    lgb_params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 2.0,
        "reg_lambda": 5.0,
        "n_estimators": 180,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    # Walk-Forward 按日期滾動盲測（保留 20 日 embargo gap）
    oos_list = []
    fi_accum = np.zeros(len(feature_cols))
    n_folds = 0

    for i in range(init_n, len(dates), RETRAIN_STEP_DAYS):
        tr_end = i - HORIZON
        if tr_end < 120:
            continue
        tr_dates = set(dates[:tr_end])
        te_dates = set(dates[i : min(i + RETRAIN_STEP_DAYS, len(dates))])

        tr = sub[sub["date"].isin(tr_dates)]
        te = sub[sub["date"].isin(te_dates)].copy()
        if tr.empty or te.empty:
            continue

        model = lgb.LGBMClassifier(**lgb_params)
        model.fit(tr[feature_cols], tr[tgt_col].astype(int))
        te["prob"] = model.predict_proba(te[feature_cols])[:, 1]
        oos_list.append(
            te[["date", "code", "atr10_pct", "mkt_pct_above_ma60", ret_col, "fwd_min_ret_20d", tgt_col, "prob"]]
        )
        fi_accum += model.booster_.feature_importance(importance_type="gain")
        n_folds += 1

    oos = pd.concat(oos_list, ignore_index=True)
    auc = float(roc_auc_score(oos[tgt_col].astype(int), oos["prob"]))

    # Q1 ~ Q4 分層檢驗
    oos["q"] = oos.groupby("date")["prob"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"]) if len(s) >= 8 else "Q2"
    )
    q_stats = {q: round(float(oos.loc[oos["q"] == q, ret_col].mean()), 2) for q in ["Q1", "Q2", "Q3", "Q4"]}
    spread = round(q_stats["Q4"] - q_stats["Q1"], 2)

    # 無重疊月頻（每 20 交易日）換股實戰回測（4 條資金曲線對照）
    oos_dates = sorted(oos["date"].unique())
    rebal_dates = oos_dates[::HORIZON]

    rebal_rows = []
    sl_hits_total = 0
    sl_trades_total = 0
    exp_counts = {1.0: 0, 0.5: 0, 0.0: 0}

    for d in rebal_dates:
        day_df = oos[oos["date"] == d]
        mkt_w = float(day_df["mkt_pct_above_ma60"].iloc[0]) if not day_df.empty else 50.0
        exp_w = get_regime_exposure(mkt_w)
        exp_counts[exp_w] = exp_counts.get(exp_w, 0) + 1

        t_raw = day_df.sort_values("prob", ascending=False).head(TOP_K)
        t_atr = day_df[day_df["atr10_pct"] <= ATR_LIMIT].sort_values("prob", ascending=False).head(TOP_K)

        ret_raw_net = float(t_raw[ret_col].mean() - STOCK_COST_LONG) if not t_raw.empty else 0.0
        ret_atr_net = float(t_atr[ret_col].mean() - STOCK_COST_LONG) if not t_atr.empty else 0.0
        ret_regime_net = ret_atr_net * exp_w

        # 硬停損模擬：若持有期間盤中最低觸及 HARD_SL_PCT，則以停損價出場
        if not t_atr.empty and exp_w > 0:
            hit_sl = t_atr["fwd_min_ret_20d"] <= HARD_SL_PCT
            adj_rets = np.where(hit_sl, HARD_SL_PCT, t_atr[ret_col].values) - STOCK_COST_LONG
            ret_regime_sl_net = float(adj_rets.mean()) * exp_w
            sl_hits_total += int(hit_sl.sum())
            sl_trades_total += int(len(t_atr))
        else:
            ret_regime_sl_net = 0.0

        ret_bench_gross = float(day_df[ret_col].mean()) if not day_df.empty else 0.0

        rebal_rows.append({
            "date": d,
            "mkt_above_ma60_pct": round(mkt_w, 1),
            "exposure": exp_w,
            "raw_top5_net_pct": round(ret_raw_net, 2),
            "atr_top5_net_pct": round(ret_atr_net, 2),
            "regime_top5_net_pct": round(ret_regime_net, 2),
            "regime_sl_top5_net_pct": round(ret_regime_sl_net, 2),
            "bench_gross_pct": round(ret_bench_gross, 2),
            "atr_picks": ",".join(t_atr["code"].tolist()),
        })

    rebal_df = pd.DataFrame(rebal_rows)
    os.makedirs(os.path.dirname(OUT_REBAL_CSV), exist_ok=True)
    rebal_df.to_csv(OUT_REBAL_CSV, index=False, encoding="utf-8-sig")

    stats_raw = calc_equity_stats(rebal_df["raw_top5_net_pct"], HORIZON)
    stats_atr = calc_equity_stats(rebal_df["atr_top5_net_pct"], HORIZON)
    stats_regime = calc_equity_stats(rebal_df["regime_top5_net_pct"], HORIZON)
    stats_regime_sl = calc_equity_stats(rebal_df["regime_sl_top5_net_pct"], HORIZON)
    stats_bench = calc_equity_stats(rebal_df["bench_gross_pct"], HORIZON)

    # 特徵重要度 Top 6
    fi_mean = fi_accum / max(1, n_folds)
    top_feats = (
        pd.DataFrame({"feature": feature_cols, "gain": fi_mean})
        .sort_values("gain", ascending=False)
        .head(6)
    )

    # 訓練最終模型並存檔，產出最新交易日訊號
    final_model = lgb.LGBMClassifier(**lgb_params)
    final_model.fit(sub[feature_cols], sub[tgt_col].astype(int))
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    final_model.booster_.save_model(MODEL_SAVE_PATH)

    latest_date = df["date"].max()
    latest_rows = df[df["date"] == latest_date].dropna(subset=feature_cols).copy()
    latest_mkt_w = float(latest_rows["mkt_pct_above_ma60"].iloc[0]) if not latest_rows.empty else 50.0
    latest_exp = get_regime_exposure(latest_mkt_w)

    latest_atr_top5 = []
    if not latest_rows.empty:
        latest_rows["prob"] = final_model.predict_proba(latest_rows[feature_cols])[:, 1]
        for _, r in latest_rows[latest_rows["atr10_pct"] <= ATR_LIMIT].sort_values("prob", ascending=False).head(TOP_K).iterrows():
            latest_atr_top5.append({
                "code": r["code"],
                "prob": round(float(r["prob"]), 3),
                "atr10": round(float(r["atr10_pct"]), 1),
            })

    sl_rate = round(sl_hits_total / sl_trades_total * 100.0, 1) if sl_trades_total > 0 else 0.0

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "model": "Stock_T20_LightGBM_v3.0",
        "model_file": MODEL_SAVE_PATH,
        "features": feature_cols,
        "oos_range": f"{oos['date'].min()} ~ {oos['date'].max()}",
        "oos_samples": int(len(oos)),
        "auc": round(auc, 3),
        "q4_minus_q1": spread,
        "exposure_dist": exp_counts,
        "sl_trigger_rate_pct": sl_rate,
        "rebalance_stats": {
            "raw_top5_net": stats_raw,
            "atr_top5_net": stats_atr,
            "regime_top5_net": stats_regime,
            "regime_sl_top5_net": stats_regime_sl,
            "benchmark_gross": stats_bench,
        },
        "top_features": [{"feature": r["feature"], "gain": round(float(r["gain"]), 1)} for _, r in top_feats.iterrows()],
        "latest": {
            "date": latest_date,
            "mkt_above_ma60_pct": round(latest_mkt_w, 1),
            "suggested_exposure_pct": int(latest_exp * 100),
            "atr_top5": latest_atr_top5,
        },
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    atr_str = ", ".join(f"{x['code']}({x['prob']*100:.0f}%)" for x in latest_atr_top5)
    lines = [
        f"🧠 <b>【個股 T+20 LightGBM v3.0・風控完備版】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📊 盲測區間：{payload['oos_range']}（{len(oos):,} 筆｜AUC {auc:.3f}｜Q4-Q1 {spread:+.2f}%）",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>📅 每 20 日無重疊換股（{stats_raw['periods']} 期｜Top {TOP_K}｜已扣 {STOCK_COST_LONG:.2f}%）：</b>",
        f"• 原始 Top5：總 {stats_raw['tot_ret_pct']:+.1f}%｜年化 {stats_raw['cagr_pct']:+.1f}%｜MDD <b>{stats_raw['mdd_pct']:.1f}%</b>｜夏普 {stats_raw['sharpe']}",
        f"• ATR≤6% 版：總 {stats_atr['tot_ret_pct']:+.1f}%｜年化 {stats_atr['cagr_pct']:+.1f}%｜MDD <b>{stats_atr['mdd_pct']:.1f}%</b>｜夏普 {stats_atr['sharpe']}",
        f"• 低溫降倉版：總 <b>{stats_regime['tot_ret_pct']:+.1f}%</b>｜年化 {stats_regime['cagr_pct']:+.1f}%｜MDD <b>{stats_regime['mdd_pct']:.1f}%</b>｜夏普 <b>{stats_regime['sharpe']}</b>",
        f"• 降倉+停損(-8%)：總 {stats_regime_sl['tot_ret_pct']:+.1f}%｜年化 {stats_regime_sl['cagr_pct']:+.1f}%｜MDD <b>{stats_regime_sl['mdd_pct']:.1f}%</b>｜夏普 {stats_regime_sl['sharpe']}",
        f"• 全市場基準(毛)：總 {stats_bench['tot_ret_pct']:+.1f}%｜年化 {stats_bench['cagr_pct']:+.1f}%｜MDD {stats_bench['mdd_pct']:.1f}%｜夏普 {stats_bench['sharpe']}",
        f"  （曝險分布：滿倉 {exp_counts.get(1.0,0)} 期 / 半倉 {exp_counts.get(0.5,0)} 期 / 空手 {exp_counts.get(0.0,0)} 期｜停損觸發率 {sl_rate}%）",
        "━━━━━━━━━━━━━━━━━━",
        f"📍 <b>最新交易日（{latest_date}）：</b>",
        f"• 市場寬度(站上季線)：<b>{latest_mkt_w:.1f}%</b> ➔ 建議水位 <b>{int(latest_exp*100)}%</b>",
        f"• ATR≤6% Top5：{atr_str}",
        f"• 模型已存檔：<code>{MODEL_SAVE_PATH}</code>",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    run_stock_ml_v3()
