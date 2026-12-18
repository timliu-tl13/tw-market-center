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
MODEL_SAVE_PATH = "data/stock_t20_lgb_model.txt"
LOG_CSV_PATH = "data/t20_forward_picks_log.csv"
OUT_JSON_PATH = "public/t20_forward_latest.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20               # T+20 波段（約 1 個月）
TOP_N_FACTORS = 9          # 自動挑選 |ICIR| 前 9 名因子
TOP_K = 5                  # 每期追蹤 Top 5 檔
STOCK_COST_LONG = 0.50     # 個股來回交易成本 0.50%（手續費+證交稅）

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
    """與零偷看驗證完全一致的 39 個候選因子"""
    g = df.groupby("code", group_keys=False)

    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) * 100.0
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

    # 未來 20 日報酬與目標（只供已知結果的訓練資料使用）
    df["fwd_ret_20d"] = (g["close"].shift(-HORIZON) / df["close"] - 1.0) * 100.0
    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = (df["fwd_ret_20d"] > med).astype(float)
    df.loc[df["fwd_ret_20d"].isna(), "target_win_20d"] = np.nan

    return df, factors


def select_top_factors(train_df, factors):
    """用過去已結算資料計算 Spearman Rank IC，自動挑出 |ICIR| 前 N 名"""
    rows = []
    for f in factors:
        tmp = train_df[["date", f, "fwd_ret_20d"]].dropna()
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
        rows.append({
            "factor": f,
            "ic": round(mean_ic, 4),
            "icir": round(icir, 3),
            "abs_icir": round(abs(icir), 3),
        })

    ic_df = pd.DataFrame(rows).sort_values("abs_icir", ascending=False).reset_index(drop=True)
    return ic_df.head(TOP_N_FACTORS).copy()


def update_and_eval_forward_log(df, signal_date, top5_df, active_factors):
    """寫入當期 Top 5 並自動結算已滿 20 交易日的歷史名單"""
    os.makedirs(os.path.dirname(LOG_CSV_PATH), exist_ok=True)
    if os.path.exists(LOG_CSV_PATH):
        log_df = pd.read_csv(LOG_CSV_PATH, dtype={"code": str})
    else:
        log_df = pd.DataFrame(columns=[
            "signal_date", "rank", "code", "prob_pct", "entry_close",
            "atr10_pct", "factors_used", "status", "realized_net_pct"
        ])

    # 避免同一天重複寫入
    if signal_date not in set(log_df["signal_date"].astype(str)):
        new_rows = []
        for idx, (_, r) in enumerate(top5_df.iterrows(), start=1):
            new_rows.append({
                "signal_date": signal_date,
                "rank": idx,
                "code": str(r["code"]),
                "prob_pct": round(float(r["prob_lgb"] * 100.0), 1),
                "entry_close": round(float(r["close"]), 2),
                "atr10_pct": round(float(r["atr10_pct"]), 1),
                "factors_used": "|".join(active_factors),
                "status": "OPEN",
                "realized_net_pct": np.nan,
            })
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)

    # 自動結算已經過滿 HORIZON 交易日的紀錄
    price_lookup = df.set_index(["date", "code"])["fwd_ret_20d"]
    for i, r in log_df.iterrows():
        if str(r["status"]) == "OPEN":
            key = (str(r["signal_date"]), str(r["code"]))
            if key in price_lookup.index:
                fwd = price_lookup.loc[key]
                if pd.notna(fwd):
                    log_df.at[i, "realized_net_pct"] = round(float(fwd) - STOCK_COST_LONG, 2)
                    log_df.at[i, "status"] = "CLOSED"

    log_df.to_csv(LOG_CSV_PATH, index=False, encoding="utf-8-sig")

    closed = log_df[log_df["status"] == "CLOSED"]
    summary = {
        "total_batches": int(log_df["signal_date"].nunique()),
        "closed_trades": int(len(closed)),
        "avg_net_pct": round(float(closed["realized_net_pct"].mean()), 2) if not closed.empty else None,
        "wr_pct": round(float((closed["realized_net_pct"] > 0).mean() * 100.0), 1) if not closed.empty else None,
    }
    return summary


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🚀 啟動【T+20 自動因子挖掘 ＋ 滾動 LightGBM 前向追蹤】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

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

    df, all_factors = build_candidate_factors(df)
    latest_date = df["date"].max()

    # 嚴格只用「已結算完畢」的歷史資料（天然保有 20 交易日 embargo）
    train_pool = df[df["fwd_ret_20d"].notna()].copy()
    picked_df = select_top_factors(train_pool, all_factors)
    active_factors = picked_df["factor"].tolist()
    print(f"🧬 本期自動選出 Top {len(active_factors)} 因子：{active_factors}")

    # 訓練當期 LightGBM 並存檔
    tr = train_pool.dropna(subset=active_factors + ["target_win_20d"]).copy()
    model = lgb.LGBMClassifier(**LGB_PARAMS)
    model.fit(tr[active_factors], tr["target_win_20d"].astype(int))
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    model.booster_.save_model(MODEL_SAVE_PATH)

    # 推論最新交易日
    latest_df = df[df["date"] == latest_date].dropna(subset=active_factors).copy()
    if latest_df.empty:
        raise ValueError(f"{latest_date} 無足夠完整特徵可推論")

    latest_df["prob_lgb"] = model.predict_proba(latest_df[active_factors])[:, 1]
    top5_df = latest_df.sort_values("prob_lgb", ascending=False).head(TOP_K).copy()

    # 更新前向追蹤紀錄並結算前期名單
    fwd_summary = update_and_eval_forward_log(df, latest_date, top5_df, active_factors)

    # 輸出 JSON 供前端或後續串接
    top5_list = [
        {
            "rank": i + 1,
            "code": str(r["code"]),
            "prob_pct": round(float(r["prob_lgb"] * 100.0), 1),
            "close": round(float(r["close"]), 2),
            "atr10_pct": round(float(r["atr10_pct"]), 1),
        }
        for i, (_, r) in enumerate(top5_df.iterrows())
    ]
    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "signal_date": latest_date,
        "train_end_date": str(tr["date"].max()),
        "train_samples": int(len(tr)),
        "selected_factors": picked_df.to_dict("records"),
        "top5": top5_list,
        "forward_summary": fwd_summary,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 組裝 Telegram 戰報
    if fwd_summary["closed_trades"] > 0:
        fwd_line = (
            f"已結算 <b>{fwd_summary['closed_trades']}</b> 筆｜勝率 <b>{fwd_summary['wr_pct']}%</b>｜"
            f"扣成本均報酬 <b>{fwd_summary['avg_net_pct']:+.2f}%</b>"
        )
    else:
        fwd_line = f"已啟動前向追蹤（累計 {fwd_summary['total_batches']} 期，待滿 20 交易日自動結算）"

    lines = [
        f"📡 <b>【T+20 自動挖掘 LightGBM・月頻前向觀察】</b>（{latest_date}）",
        f"🔧 訓練截止：{payload['train_end_date']}（{len(tr):,} 筆｜自動保留 20 日隔離期）",
        "━━━━━━━━━━━━━━━━━━",
        f"<b>🏆 本期 AI Top {TOP_K} 觀察名單：</b>",
        *[
            f"{x['rank']}. <code>{x['code']}</code>｜勝率 <b>{x['prob_pct']}%</b>｜收盤 {x['close']}｜ATR10 {x['atr10_pct']}%"
            for x in top5_list
        ],
        "━━━━━━━━━━━━━━━━━━",
        f"<b>🧬 本期自動選出 Top {TOP_N_FACTORS} 因子：</b>",
        ", ".join(f"<code>{f}</code>" for f in active_factors),
        "━━━━━━━━━━━━━━━━━━",
        f"📈 <b>實盤前向紀錄：</b>{fwd_line}",
        f"📁 紀錄檔：<code>{LOG_CSV_PATH}</code>",
        "⚠️ <i>註：高波動選股特性，回測 MDD 約 -40%，實盤請嚴控單期部位比例。</i>",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
