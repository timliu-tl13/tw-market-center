import os
import json
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

CACHE_PATH = "data/stock_5y_cache.parquet"
OUT_CSV_PATH = "data/factor_mining_ic.csv"
OUT_JSON_PATH = "public/factor_mining_report.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

HORIZON = 20  # 評估目標：未來 20 日報酬的橫截面排序力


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
    """批次生成非直覺候選因子（涵蓋價量微結構、統計分佈、波動形態、流動性與籌碼加速度）"""
    g = df.groupby("code", group_keys=False)

    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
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

    # 1. 多週期動能與反轉
    for w in (5, 10, 20, 60):
        name = f"mom_{w}d"
        df[name] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
        factors.append(name)

    # 動能加速度（短動能 - 長動能平均）
    df["mom_accel_5_20"] = df["mom_5d"] - (df["mom_20d"] / 4.0)
    df["mom_accel_10_60"] = df["mom_10d"] - (df["mom_60d"] / 6.0)
    factors.extend(["mom_accel_5_20", "mom_accel_10_60"])

    # 2. 隔夜 vs 日內累積報酬（主力 vs 散戶行為拆解）
    for w in (10, 20):
        df[f"overnight_sum_{w}d"] = g["overnight_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_sum_{w}d"] = g["intraday_ret"].transform(lambda s, win=w: s.rolling(win).sum())
        df[f"intraday_minus_on_{w}d"] = df[f"intraday_sum_{w}d"] - df[f"overnight_sum_{w}d"]
        factors.extend([f"overnight_sum_{w}d", f"intraday_sum_{w}d", f"intraday_minus_on_{w}d"])

    # 3. 報酬分佈高階矩（偏態 Skew / 峰態 / 下行波動）
    for w in (20, 40):
        df[f"ret_skew_{w}d"] = g["ret_1d"].transform(lambda s, win=w: s.rolling(win).skew())
        df[f"ret_std_{w}d"] = g["ret_1d"].transform(lambda s, win=w: s.rolling(win).std())
        factors.extend([f"ret_skew_{w}d", f"ret_std_{w}d"])

    # 波動率壓縮比（短波動 / 長波動）
    df["vol_compress_5_20"] = g["range_pct"].transform(lambda s: s.rolling(5).mean()) / g["range_pct"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    df["vol_compress_10_60"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    factors.extend(["vol_compress_5_20", "vol_compress_10_60"])

    # 4. 價量相關性（收盤價 vs 成交量、報酬 vs 成交量）
    for w in (10, 20):
        df[f"pv_corr_{w}d"] = g.apply(lambda x: x["close"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        df[f"rv_corr_{w}d"] = g.apply(lambda x: x["ret_1d"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    # 5. 上漲量 vs 下跌量比值（買盤力道）
    for w in (10, 20):
        u_sum = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_sum = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_sum / d_sum
        factors.append(f"up_dn_vol_ratio_{w}d")

    # 6. Amihud 非流動性衝擊（|報酬| / 成交金額）與成交量穩定度（CV）
    df["amihud_20d"] = g.apply(
        lambda x: (x["ret_1d"].abs() / x["dollar_vol"].replace(0, np.nan)).rolling(20).mean()
    ).reset_index(level=0, drop=True)
    vol_mean20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    vol_std20 = g["vol_lots"].transform(lambda s: s.rolling(20).std())
    df["vol_cv_20d"] = vol_std20 / vol_mean20
    factors.extend(["amihud_20d", "vol_cv_20d"])

    # 7. K棒結構累積（影線不對稱、實體飽滿度）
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

    # 9. 法人籌碼連續性、加速度與土洋分歧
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

    # 目標變數：未來 20 日報酬
    df["fwd_ret"] = (g["close"].shift(-HORIZON) / df["close"] - 1.0) * 100.0
    return df, factors


def eval_rank_ic(df, factors):
    """計算每日橫截面 Spearman Rank IC 與前後半期穩定度"""
    sub = df.dropna(subset=["fwd_ret"]).copy()
    dates = sorted(sub["date"].unique())
    mid_date = dates[len(dates) // 2]

    rows = []
    for f in factors:
        tmp = sub[["date", f, "fwd_ret"]].dropna()
        if tmp.empty:
            continue
        # 每天至少 15 檔才計算當日 Rank IC
        daily_ic = (
            tmp.groupby("date")
            .filter(lambda x: len(x) >= 15)
            .groupby("date")
            .apply(lambda x: x[f].corr(x["fwd_ret"], method="spearman"))
            .dropna()
        )
        if len(daily_ic) < 100:
            continue

        mean_ic = float(daily_ic.mean())
        std_ic = float(daily_ic.std(ddof=1))
        icir = (mean_ic / std_ic) if std_ic > 0 else 0.0
        ic_first = float(daily_ic[daily_ic.index < mid_date].mean())
        ic_second = float(daily_ic[daily_ic.index >= mid_date].mean())
        same_sign = (ic_first * ic_second) > 0
        win_rate = float(((daily_ic > 0) if mean_ic >= 0 else (daily_ic < 0)).mean() * 100.0)

        rows.append({
            "factor": f,
            "days": int(len(daily_ic)),
            "mean_ic": round(mean_ic, 4),
            "abs_ic": round(abs(mean_ic), 4),
            "icir": round(icir, 3),
            "abs_icir": round(abs(icir), 3),
            "dir_win_pct": round(win_rate, 1),
            "ic_first_half": round(ic_first, 4),
            "ic_second_half": round(ic_second, 4),
            "consistent": bool(same_sign),
            "direction": "正向(+)" if mean_ic >= 0 else "反向(-)",
        })

    res_df = pd.DataFrame(rows).sort_values("abs_icir", ascending=False).reset_index(drop=True)
    return res_df, dates[0], dates[-1], mid_date


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"⛏️ 啟動【台股自動因子挖掘・T+{HORIZON} Rank IC 排行榜】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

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

    df, factors = build_candidate_factors(df)
    print(f"🧬 共自動生成 {len(factors)} 個候選因子，開始計算橫截面 Spearman Rank IC...")

    res_df, d_start, d_end, d_mid = eval_rank_ic(df, factors)
    os.makedirs(os.path.dirname(OUT_CSV_PATH), exist_ok=True)
    res_df.to_csv(OUT_CSV_PATH, index=False, encoding="utf-8-sig")

    top10 = res_df.head(10).to_dict("records")
    consistent_top = res_df[res_df["consistent"]].head(8).to_dict("records")
    worst5 = res_df.tail(5).to_dict("records")

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "horizon": HORIZON,
        "date_range": f"{d_start} ~ {d_end}",
        "mid_date": d_mid,
        "factors_tested": int(len(res_df)),
        "top10": top10,
        "consistent_top8": consistent_top,
        "weakest5": worst5,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [
        f"⛏️ <b>【自動因子挖掘・T+{HORIZON} Rank IC 排行榜】</b>（{now_tw.strftime('%Y-%m-%d')}）",
        f"📅 樣本區間：{d_start} ~ {d_end}（切分點 {d_mid}）｜共測 <b>{len(res_df)}</b> 個因子",
        "━━━━━━━━━━━━━━━━━━",
        "<b>🏆 穩定度 Top 10（依 |ICIR| 排序）：</b>",
        *[
            f"{i+1}. <code>{r['factor']}</code>｜IC <b>{r['mean_ic']:+.3f}</b>｜ICIR <b>{r['icir']:+.2f}</b>｜{'✅一致' if r['consistent'] else '⚠️反轉'} ({r['ic_first_half']:+.3f}/{r['ic_second_half']:+.3f})"
            for i, r in enumerate(top10)
        ],
        "━━━━━━━━━━━━━━━━━━",
        "<b>🗑️ 最無效／迷思因子 Bottom 5：</b>",
        *[
            f"• <code>{r['factor']}</code>｜IC {r['mean_ic']:+.3f}｜ICIR {r['icir']:+.2f}"
            for r in worst5
        ],
        "━━━━━━━━━━━━━━━━━━",
        f"📄 完整排行已存檔：<code>{OUT_CSV_PATH}</code>",
    ]
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
