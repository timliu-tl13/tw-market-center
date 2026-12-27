import os
import sys
import json
import time
import warnings
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np
import lightgbm as lgb

warnings.filterwarnings("ignore")

CACHE_PATH = "data/stock_5y_cache.parquet"
DEALER_HEDGE_PATH = "data/dealer_hedging_5y.parquet"
MARGIN_CACHE_PATH = "data/chip_margin_5y.parquet"
TDCC_CACHE_PATH = "data/chip_tdcc_5y.parquet"
CB_CACHE_PATH = "data/chip_cb_5y.parquet"
CBAS_CACHE_PATH = "data/chip_cbas_5y.parquet"

DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
REGIME_PATH = "public/market_regime_backtest.json"

MODEL_CLS_PATH = "data/stock_t20_lgb_model.txt"
MODEL_REG_PATH = "data/stock_t20_lgb_reg_model.txt"
META_SAVE_PATH = "data/stock_t20_lgb_meta.json"
DAILY_LOG_PATH = "data/t20_daily_top5_log.csv"
OUT_JSON_PATH = "public/t20_forward_latest.json"

MODEL_VERSION = "m1_v2_sponsor"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "0").strip() == "1"

HORIZON = 20
TOP_N_FACTORS = 9
MAX_FACTOR_CORR = 0.72
TOP_K = 5

LGB_CLS_PARAMS = {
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

LGB_REG_PARAMS = {
    "objective": "huber",
    "alpha": 1.0,
    "learning_rate": 0.035,
    "num_leaves": 10,
    "max_depth": 3,
    "min_child_samples": 90,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 3.0,
    "reg_lambda": 5.0,
    "n_estimators": 120,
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
    safe_html = (
        msg.replace("<b>", "__B_OPEN__").replace("</b>", "__B_CLOSE__")
        .replace("<code>", "__C_OPEN__").replace("</code>", "__C_CLOSE__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__B_OPEN__", "<b>").replace("__B_CLOSE__", "</b>")
        .replace("__C_OPEN__", "<code>").replace("__C_CLOSE__", "</code>")
    )
    for chunk in [safe_html[i:i + 3800] for i in range(0, len(safe_html), 3800)]:
        payload = {
            "chat_id": TG_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    break
                if resp.status_code == 400 and "parse entities" in resp.text:
                    plain_text = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = requests.post(
                        url,
                        json={"chat_id": TG_CHAT_ID, "text": plain_text, "disable_web_page_preview": True},
                        timeout=20,
                    )
                    if r2.status_code == 200:
                        break
            except Exception as e:
                print(f"⚠️ Telegram 發送異常 (第 {attempt + 1} 次): {e}")
            time.sleep(2 * (attempt + 1))


def time_decay_weights(dates_series, ref_date_str, half_life_days=365.0, floor_w=0.30):
    ref_dt = pd.to_datetime(ref_date_str)
    days_ago = (ref_dt - pd.to_datetime(dates_series)).dt.days.clip(lower=0).to_numpy(float)
    return floor_w + (1.0 - floor_w) * np.exp(-np.log(2.0) * days_ago / half_life_days)


def rolling_corr_by_group(df, group_col, x_col, y_col, win):
    x = df[x_col].to_numpy(float)
    y = df[y_col].to_numpy(float)
    tmp = pd.DataFrame({"g": df[group_col].values, "x": x, "y": y, "xy": x * y, "x2": x * x, "y2": y * y}, index=df.index)
    grp = tmp.groupby("g", group_keys=False)
    mx = grp["x"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    my = grp["y"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    mxy = grp["xy"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    mx2 = grp["x2"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    my2 = grp["y2"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    cov = mxy - mx * my
    denom = np.sqrt((mx2 - mx * mx).clip(lower=0.0) * (my2 - my * my).clip(lower=0.0))
    return np.where(denom > 1e-12, cov / denom, 0.0)


def load_name_and_regime_context():
    name_map, v7_bs_map = {}, {}
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
            for c, info in dash.get("all_quotes", {}).items():
                name_map[str(c).strip()] = str(info.get("n", "")).strip()
            for s in dash.get("v7_stocks", []):
                c = str(s.get("c", "")).strip()
                if s.get("n"):
                    name_map[c] = str(s["n"]).strip()
                v7_bs_map[c] = int(s.get("bs", 0) or 0)
        except Exception:
            pass

    mkt_temp, mkt_exp = None, None
    if os.path.exists(REGIME_PATH):
        try:
            with open(REGIME_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f).get("latest") or {}
            if "temperature" in reg:
                mkt_temp = int(round(float(reg["temperature"])))
            if "target_exposure_pct" in reg:
                mkt_exp = int(round(float(reg["target_exposure_pct"])))
        except Exception:
            pass
    return name_map, v7_bs_map, mkt_temp, mkt_exp


def build_candidate_factors(df):
    """54 個零偷看候選因子：價量微結構 ＋ 外資投信 ＋ 權證避險 ＋ Sponsor(融資換手/集保大戶/CB/CBAS)"""
    for p_path, cols in [
        (DEALER_HEDGE_PATH, ["code", "date", "dh_lots"]),
        (MARGIN_CACHE_PATH, ["code", "date", "margin_bal", "short_bal"]),
        (CB_CACHE_PATH, ["code", "date", "cb_close", "cb_vol"]),
        (CBAS_CACHE_PATH, ["code", "date", "cbas_amt"]),
    ]:
        if os.path.exists(p_path):
            try:
                sub = pd.read_parquet(p_path)
                sub["code"] = sub["code"].astype(str).str.strip()
                sub["date"] = sub["date"].astype(str).str.slice(0, 10)
                keep_c = [c for c in cols if c in sub.columns]
                df = df.merge(sub[keep_c].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
            except Exception:
                pass

    # 集保大戶週五結算 -> 平移 +1 日至週六生效（週五晚間不偷看當週集保，週一晚間起引用新集保）
    if os.path.exists(TDCC_CACHE_PATH):
        try:
            tdf = pd.read_parquet(TDCC_CACHE_PATH)
            tdf["code"] = tdf["code"].astype(str).str.strip()
            tdf["date"] = tdf["date"].astype(str).str.slice(0, 10)
            tdf = tdf.sort_values(["code", "date"]).drop_duplicates(["code", "date"]).reset_index(drop=True)
            gt = tdf.groupby("code", group_keys=False)
            tdf["tdcc_big_chg1w"] = gt["tdcc_big400_pct"].diff(1)
            tdf["tdcc_big_chg2w"] = gt["tdcc_big400_pct"].diff(2)
            tdf["tdcc_holder_chg2w_pct"] = (tdf["tdcc_holders"] - gt["tdcc_holders"].shift(2)) / gt["tdcc_holders"].shift(2).replace(0, np.nan) * 100.0
            tdf["_eff_dt"] = pd.to_datetime(tdf["date"]) + pd.Timedelta(days=1)
            df["_dt"] = pd.to_datetime(df["date"])
            df = pd.merge_asof(
                df.sort_values("_dt"),
                tdf[["code", "_eff_dt", "tdcc_big400_pct", "tdcc_big_chg1w", "tdcc_big_chg2w", "tdcc_holder_chg2w_pct"]].sort_values("_eff_dt"),
                left_on="_dt", right_on="_eff_dt", by="code", direction="backward",
            ).drop(columns=["_dt", "_eff_dt"])
        except Exception:
            pass

    df = df.sort_values(["code", "date"]).reset_index(drop=True)
    g = df.groupby("code", group_keys=False)

    df["prev_close"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_close"].replace(0, np.nan)
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean()) * 100.0
    df["dollar_vol"] = df["close"] * df["vol_lots"]
    df["up_vol"] = np.where(df["ret_1d"] > 0, df["vol_lots"], 0.0)
    df["dn_vol"] = np.where(df["ret_1d"] < 0, df["vol_lots"], 0.0)
    df["overnight_ret"] = (df["open"] - df["prev_close"]) / df["prev_close"].replace(0, np.nan)
    df["intraday_ret"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    hl_span = (df["max"] - df["min"]).replace(0, np.nan)
    df["body_ratio"] = (df["close"] - df["open"]).abs() / hl_span
    df["upper_sh"] = (df["max"] - df[["open", "close"]].max(axis=1)) / hl_span
    df["lower_sh"] = (df[["open", "close"]].min(axis=1) - df["min"]) / hl_span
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
    df["vol_compress_5_20"] = g["range_pct"].transform(lambda s: s.rolling(5).mean()) / g["range_pct"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    df["vol_compress_10_60"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    factors.extend(["vol_compress_5_20", "vol_compress_10_60"])

    for w in (10, 20):
        df[f"pv_corr_{w}d"] = rolling_corr_by_group(df, "code", "close", "vol_lots", w)
        df[f"rv_corr_{w}d"] = rolling_corr_by_group(df, "code", "ret_1d", "vol_lots", w)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    for w in (10, 20):
        u_sum = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_sum = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_sum / d_sum
        factors.append(f"up_dn_vol_ratio_{w}d")

    df["_illiq"] = df["ret_1d"].abs() / df["dollar_vol"].replace(0, np.nan)
    df["amihud_20d"] = g["_illiq"].transform(lambda s: s.rolling(20, min_periods=10).mean())
    vol_mean20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    vol_std20 = g["vol_lots"].transform(lambda s: s.rolling(20).std())
    df["vol_cv_20d"] = vol_std20 / vol_mean20
    df["sh_asym_10d"] = g["sh_asym"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["body_ratio_10d"] = g["body_ratio"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    factors.extend(["amihud_20d", "vol_cv_20d", "sh_asym_10d", "body_ratio_10d"])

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

    if "dh_lots" in df.columns and df["dh_lots"].notna().sum() > 500:
        df["dh_lots"] = df["dh_lots"].apply(sfloat)
        df["dh_5d_ratio"] = g["dh_lots"].transform(lambda s: s.rolling(5).sum()) / vol_mean20
        df["dh_20d_ratio"] = g["dh_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        df["dh_z60"] = g["dh_lots"].transform(
            lambda s: (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)
        ).fillna(0.0)
        factors.extend(["dh_5d_ratio", "dh_20d_ratio", "dh_z60"])

    # Sponsor 籌碼因子群（無發債或初期空值統一填 0.0，確保全母體皆可參與推論不漏股）
    if "margin_bal" in df.columns and df["margin_bal"].notna().sum() > 500:
        df["margin_bal"] = g["margin_bal"].ffill().fillna(0.0)
        df["short_bal"] = g["short_bal"].ffill().fillna(0.0)
        m5 = g["margin_bal"].shift(5)
        m10 = g["margin_bal"].shift(10)
        df["m_chg_5d_pct"] = np.where(m5 >= 200, (df["margin_bal"] - m5) / m5 * 100.0, 0.0)
        df["m_chg_10d_pct"] = np.where(m10 >= 200, (df["margin_bal"] - m10) / m10 * 100.0, 0.0)
        df["sr_ratio_pct"] = np.where(df["margin_bal"] >= 200, df["short_bal"] / df["margin_bal"] * 100.0, 0.0)
        factors.extend(["m_chg_5d_pct", "m_chg_10d_pct", "sr_ratio_pct"])

    for td_col in ("tdcc_big400_pct", "tdcc_big_chg1w", "tdcc_big_chg2w", "tdcc_holder_chg2w_pct"):
        if td_col in df.columns and df[td_col].notna().sum() > 500:
            df[td_col] = pd.to_numeric(df[td_col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
            factors.append(td_col)

    if "cb_close" in df.columns and df["cb_close"].notna().sum() > 100:
        df["cb_vol_c"] = pd.to_numeric(df["cb_vol"], errors="coerce").fillna(0.0)
        cb_vm20 = g["cb_vol_c"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean()).clip(lower=5.0)
        df["cb_vol_r20"] = (df["cb_vol_c"] / cb_vm20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df["cb_sweet_vol"] = np.where((df["cb_close"] >= 101.0) & (df["cb_close"] <= 128.0), np.clip(df["cb_vol_r20"], 0.0, 10.0), 0.0)
        factors.extend(["cb_vol_r20", "cb_sweet_vol"])

    if "cbas_amt" in df.columns and df["cbas_amt"].notna().sum() > 100:
        df["cbas_amt_c"] = pd.to_numeric(df["cbas_amt"], errors="coerce").fillna(0.0)
        df["cbas_5d"] = g["cbas_amt_c"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        df["cbas_z60"] = g["cbas_5d"].transform(
            lambda s: (s - s.rolling(60, min_periods=15).mean()) / s.rolling(60, min_periods=15).std().replace(0, np.nan)
        ).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        factors.append("cbas_z60")

    mkt_ctx = df.groupby("date", as_index=False).agg(
        mkt_bias20=("bias_ma20", "mean"),
        mkt_above60=("bias_ma60", lambda s: float((s > 0).mean())),
    )
    df = df.merge(mkt_ctx, on="date", how="left")
    factors.extend(["mkt_bias20", "mkt_above60"])

    en_open = g["open"].shift(-1)
    df["fwd_ret_20d"] = ((g["close"].shift(-HORIZON) - en_open) / en_open.replace(0, np.nan)) * 100.0 - 0.25
    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = (df["fwd_ret_20d"] > med).astype(float)
    df.loc[df["fwd_ret_20d"].isna(), "target_win_20d"] = np.nan

    return df, factors


def select_top_factors(train_df, factors, max_corr=MAX_FACTOR_CORR):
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
        if len(daily_ic) < 60:
            continue
        mean_ic = float(daily_ic.mean())
        std_ic = float(daily_ic.std(ddof=1))
        icir = (mean_ic / std_ic) if std_ic > 0 else 0.0
        rows.append({"factor": f, "ic": round(mean_ic, 4), "icir": round(icir, 3), "abs_icir": round(abs(icir), 3)})

    ranked = pd.DataFrame(rows).sort_values("abs_icir", ascending=False).reset_index(drop=True)
    if ranked.empty:
        return ranked

    u_dates = sorted(train_df["date"].unique().tolist())
    cutoff_d = u_dates[-240] if len(u_dates) >= 240 else u_dates[0]
    sample_sub = train_df[train_df["date"] >= cutoff_d]
    cand_names = ranked["factor"].tolist()
    corr_mat = sample_sub[cand_names].corr(method="spearman").abs().fillna(0.0)

    selected_records, selected_names, skipped_records = [], [], []
    for rec in ranked.to_dict("records"):
        fname = rec["factor"]
        is_dup = any(float(corr_mat.loc[fname, s_name]) >= max_corr for s_name in selected_names)
        if not is_dup:
            selected_records.append(rec)
            selected_names.append(fname)
            if len(selected_records) >= TOP_N_FACTORS:
                break
        else:
            skipped_records.append(rec)

    if len(selected_records) < TOP_N_FACTORS:
        selected_records.extend(skipped_records[:(TOP_N_FACTORS - len(selected_records))])
    return pd.DataFrame(selected_records).reset_index(drop=True)


def should_retrain(latest_date):
    if FORCE_RETRAIN:
        return True
    if not (os.path.exists(MODEL_CLS_PATH) and os.path.exists(MODEL_REG_PATH) and os.path.exists(META_SAVE_PATH)):
        return True
    try:
        with open(META_SAVE_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("model_version") != MODEL_VERSION:
            return True
        return latest_date[:7] > str(meta.get("retrain_month", ""))
    except Exception:
        return True


def count_streak(log_df, code, cur_date):
    past_dates = sorted(d for d in log_df["signal_date"].astype(str).unique() if d < cur_date)
    streak = 1
    for d in reversed(past_dates):
        codes_on_d = set(log_df[log_df["signal_date"].astype(str) == d]["code"].astype(str))
        if code in codes_on_d:
            streak += 1
        else:
            break
    return streak


def format_m1_telegram_message(
    latest_date, top5_list, dropped_codes, name_map, is_defensive,
    mkt_temp, mkt_avg_exp, breadth_pass_ratio, retrained, meta, active_factors
):
    """標題下第一行直接寫明早操作結論與可買標的，每檔明確附上初始吊燈停損價，工程細節退至底部"""
    header = f"📡 <b>【晚間波段選股｜M1 v2.0 AI 多單 Top 5】</b>（{latest_date}）"
    eligible = [x for x in top5_list if x["v7_bs"] < 2]

    if is_defensive:
        t_txt = f"溫度 {mkt_temp}/100＜45" if (mkt_temp is not None and mkt_temp < 45) else f"全池期望值 {mkt_avg_exp:+.2f}% 偏弱"
        conclusion = f"👉 <b>結論：🛑 明早暫停買進新倉</b>（現貨護盾啟動：{t_txt}，名單僅供觀察不接刀）"
    elif eligible:
        picks_brief = []
        for x in eligible[:3]:
            sl_w = float(np.clip(1.8 * x["atr10_pct"], 8.0, 14.0))
            sl_p = round(x["close"] * (1.0 - sl_w / 100.0), 2)
            nm = f" {x['name']}" if x["name"] else ""
            picks_brief.append(f"{x['code']}{nm}(收{x['close']}/損{sl_p})")
        more_s = f" 等{len(eligible)}檔" if len(eligible) > 3 else ""
        conclusion = f"👉 <b>結論：🚀 明早 09:00 可手動評估買進 ➔ {'、'.join(picks_brief)}{more_s}</b>（最長抱20日・破吊燈停損）"
    else:
        conclusion = "👉 <b>結論：🛑 明早暫無合格買點</b>（Top 5 短線籌碼皆惡化≥2分，建議觀望）"

    lines = [header, conclusion, "━━━━━━━━━━━━━━━━━━"]

    for x in top5_list:
        icon = "🆕" if x["tag"] == "新進" else ("🔁" if "續留" in x["tag"] else "📍")
        nm_str = f" <b>{x['name']}</b>" if x["name"] else ""
        dual_badge = " 🔥<b>雙模共振</b>" if x["dual_resonance"] else ""
        hl_badge = f" [{ '/'.join(x['chip_highlights']) }]" if x["chip_highlights"] else ""
        sl_w_raw = float(np.clip(1.8 * x["atr10_pct"], 8.0, 14.0))
        sl_w = round(sl_w_raw, 1)
        sl_p = round(x["close"] * (1.0 - sl_w_raw / 100.0), 2)
        if x["v7_bs"] >= 2:
            act_tag = f" ｜ ⚠️<b>籌碼惡化{x['v7_bs']}分(略過不買)</b>"
        elif is_defensive:
            act_tag = " ｜ 🛡️<b>護盾期僅觀察</b>"
        else:
            act_tag = ""

        lines.append(
            f"{x['rank']}. <code>{x['code']}</code>{nm_str} {icon}{x['tag']}{dual_badge}｜昨收 <b>{x['close']}</b> ｜ 🛡️初損 <b>{sl_p}</b> (-{sl_w}%)\n"
            f"   └ 理由：AI勝率 <b>{x['prob_pct']}%</b> / 預估20日 <b>{x['exp_ret_pct']:+.1f}%</b>{hl_badge}{act_tag}"
        )

    if dropped_codes:
        dropped_labels = [f"{c} {name_map.get(c, '')}".strip() for c in dropped_codes]
        lines.append(f"▫️ 跌出前五（原持股仍依吊燈防守，不直接砍倉）：{', '.join(dropped_labels)}")

    mode_str = "🔄 本日已重訓" if retrained else f"沿用 {meta.get('retrain_month')} 雙模"
    temp_note = f"溫度 <b>{mkt_temp}/100</b>｜" if mkt_temp is not None else ""
    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"📊 系統細節：{temp_note}全池20日均報 <b>{mkt_avg_exp:+.2f}%</b>｜高確信廣度 <b>{breadth_pass_ratio}%</b>｜{mode_str}",
        f"🧬 當期 {len(active_factors)} 因子：{', '.join(f'<code>{f}</code>' for f in active_factors)}",
    ])
    return "\n".join(lines)


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🚀 啟動【M1 v2.0 (T+20 Sponsor 籌碼完全體) Top 5 選股】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"找不到 {CACHE_PATH}")

    manual_run = (os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch") or FORCE_RETRAIN or ("--force" in sys.argv)
    if (not manual_run) and os.path.exists(OUT_JSON_PATH):
        try:
            with open(OUT_JSON_PATH, "r", encoding="utf-8") as f:
                prev_sig_d = str(json.load(f).get("signal_date", "")).strip()
            cache_cols = pd.read_parquet(CACHE_PATH, columns=["date"])
            cache_max_d = str(cache_cols["date"].astype(str).str.slice(0, 10).max())
            if prev_sig_d and cache_max_d and (cache_max_d <= prev_sig_d):
                print(f"⏭️ 台股休市或最新交易日 ({cache_max_d}) 之 M1 v2.0 榜單已推播過，自動靜音跳過。")
                return
        except Exception as e:
            print(f"⚠️ M1 休市去重檢核略過：{e}")

    name_map, v7_bs_map, mkt_temp, mkt_exp = load_name_and_regime_context()

    df = pd.read_parquet(CACHE_PATH)
    id_col = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_col].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for col in ["open", "max", "min", "close"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
    df = df[df["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    df["vol_lots"] = df["vol_lots"].apply(sfloat) if "vol_lots" in df.columns else (df["Trading_Volume"].apply(sfloat) / 1000.0 if "Trading_Volume" in df.columns else 0.0)

    df, all_factors = build_candidate_factors(df)
    latest_date = str(df["date"].max())
    if (not manual_run) and os.path.exists(OUT_JSON_PATH):
        try:
            with open(OUT_JSON_PATH, "r", encoding="utf-8") as f:
                if str(json.load(f).get("signal_date", "")).strip() >= latest_date:
                    print(f"⏭️ 最新交易日 ({latest_date}) M1 v2.0 已推播過，安全靜音結束。")
                    return
        except Exception:
            pass

    retrained = should_retrain(latest_date)
    if retrained:
        print(f"🔄 觸發 M1 v2.0 Sponsor 完全體重訓（最新資料日 {latest_date}，候選池 {len(all_factors)} 因子）...")
        train_pool = df[df["fwd_ret_20d"].notna()].copy()
        for f in all_factors:
            train_pool[f] = train_pool[f].replace([np.inf, -np.inf], np.nan)
        picked_df = select_top_factors(train_pool, all_factors, max_corr=MAX_FACTOR_CORR)
        active_factors = picked_df["factor"].tolist()

        tr = train_pool.dropna(subset=active_factors + ["target_win_20d", "fwd_ret_20d"]).copy()
        sw = time_decay_weights(tr["date"], latest_date, half_life_days=365.0, floor_w=0.30)

        cls_model = lgb.LGBMClassifier(**LGB_CLS_PARAMS)
        cls_model.fit(tr[active_factors], tr["target_win_20d"].astype(int))

        reg_model = lgb.LGBMRegressor(**LGB_REG_PARAMS)
        reg_model.fit(tr[active_factors], np.clip(tr["fwd_ret_20d"].to_numpy(float), -15.0, 25.0), sample_weight=sw)
        reg_gate = round(max(0.50, float(np.percentile(reg_model.predict(tr[active_factors]), 85))), 2)

        os.makedirs(os.path.dirname(MODEL_CLS_PATH), exist_ok=True)
        cls_model.booster_.save_model(MODEL_CLS_PATH)
        reg_model.booster_.save_model(MODEL_REG_PATH)

        meta = {
            "model_version": MODEL_VERSION,
            "retrain_date": latest_date,
            "retrain_month": latest_date[:7],
            "train_end_date": str(tr["date"].max()),
            "train_samples": int(len(tr)),
            "candidate_factor_count": len(all_factors),
            "reg_high_conv_gate": reg_gate,
            "active_factors": active_factors,
            "selected_factors": picked_df.to_dict("records"),
        }
        with open(META_SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        booster_cls = cls_model.booster_
        booster_reg = reg_model.booster_
    else:
        print(f"⚡ 載入現有 M1 v2.0 雙引擎推論（最新資料日 {latest_date}）...")
        with open(META_SAVE_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        active_factors = meta["active_factors"]
        reg_gate = float(meta.get("reg_high_conv_gate", 1.50))
        booster_cls = lgb.Booster(model_file=MODEL_CLS_PATH)
        booster_reg = lgb.Booster(model_file=MODEL_REG_PATH)

    latest_sub = df[df["date"] == latest_date].copy()
    for f in active_factors:
        latest_sub[f] = latest_sub[f].replace([np.inf, -np.inf], np.nan)
    latest_df = latest_sub.dropna(subset=active_factors).copy()
    if latest_df.empty:
        raise ValueError(f"{latest_date} 無足夠完整特徵可推論")

    latest_df["prob_lgb"] = booster_cls.predict(latest_df[active_factors])
    latest_df["exp_ret_20d"] = booster_reg.predict(latest_df[active_factors])

    breadth_pass_ratio = round(float((latest_df["exp_ret_20d"] >= reg_gate).mean() * 100.0), 1)
    mkt_avg_exp = round(float(latest_df["exp_ret_20d"].mean()), 2)
    top5_df = latest_df.sort_values(["prob_lgb", "exp_ret_20d"], ascending=[False, False]).head(TOP_K).copy()

    os.makedirs(os.path.dirname(DAILY_LOG_PATH), exist_ok=True)
    if os.path.exists(DAILY_LOG_PATH):
        log_df = pd.read_csv(DAILY_LOG_PATH, dtype={"code": str})
    else:
        log_df = pd.DataFrame(columns=["signal_date", "rank", "code", "prob_pct", "close", "atr10_pct", "status_tag"])

    prev_dates = sorted(d for d in log_df["signal_date"].astype(str).unique() if d < latest_date)
    prev_codes = set(log_df[log_df["signal_date"].astype(str) == prev_dates[-1]]["code"].astype(str)) if prev_dates else set()

    top5_list, new_rows = [], []
    for idx, (_, r) in enumerate(top5_df.iterrows(), start=1):
        code = str(r["code"]).strip()
        cname = name_map.get(code, "")
        v7_bs = v7_bs_map.get(code, 0)
        exp_r = round(float(r["exp_ret_20d"]), 2)
        is_dual = bool(exp_r >= reg_gate)
        streak = count_streak(log_df, code, latest_date)
        tag = "首日" if not prev_codes else (f"續留{streak}日" if code in prev_codes else "新進")

        chip_highlights = []
        if float(r.get("m_chg_10d_pct", 0.0)) <= -3.0:
            chip_highlights.append(f"資減{abs(float(r['m_chg_10d_pct'])):.1f}%")
        if float(r.get("tdcc_big_chg2w", 0.0)) >= 0.5:
            chip_highlights.append(f"大戶+{float(r['tdcc_big_chg2w']):.1f}%")
        if float(r.get("cbas_z60", 0.0)) >= 1.5:
            chip_highlights.append(f"CBAS+{float(r['cbas_z60']):.1f}σ")

        item = {
            "rank": idx, "code": code, "name": cname,
            "prob_pct": round(float(r["prob_lgb"] * 100.0), 1),
            "exp_ret_pct": exp_r, "dual_resonance": is_dual,
            "close": round(float(r["close"]), 2),
            "atr10_pct": round(float(r["atr10_pct"]), 1),
            "v7_bs": v7_bs, "tag": tag,
            "chip_highlights": chip_highlights,
        }
        top5_list.append(item)
        new_rows.append({
            "signal_date": latest_date, "rank": idx, "code": code,
            "prob_pct": item["prob_pct"], "close": item["close"],
            "atr10_pct": item["atr10_pct"], "status_tag": tag,
        })

    if latest_date not in set(log_df["signal_date"].astype(str)):
        log_df = pd.concat([log_df, pd.DataFrame(new_rows)], ignore_index=True)
        log_df.to_csv(DAILY_LOG_PATH, index=False, encoding="utf-8-sig")

    dropped_codes = sorted(prev_codes - {x["code"] for x in top5_list}) if prev_codes else []
    is_defensive = (mkt_temp is not None and mkt_temp < 45) or (mkt_avg_exp < 0.0 and breadth_pass_ratio < 10.0)

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "model_version": MODEL_VERSION,
        "signal_date": latest_date,
        "retrained_today": retrained,
        "model_month": meta.get("retrain_month"),
        "market_temperature": mkt_temp,
        "market_avg_exp_ret20": mkt_avg_exp,
        "high_conv_breadth_pct": breadth_pass_ratio,
        "defensive_shield_alert": is_defensive,
        "active_factors": active_factors,
        "top5": top5_list,
        "dropped_from_prev": dropped_codes,
    }
    os.makedirs(os.path.dirname(OUT_JSON_PATH), exist_ok=True)
    with open(OUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    msg = format_m1_telegram_message(
        latest_date=latest_date,
        top5_list=top5_list,
        dropped_codes=dropped_codes,
        name_map=name_map,
        is_defensive=is_defensive,
        mkt_temp=mkt_temp,
        mkt_avg_exp=mkt_avg_exp,
        breadth_pass_ratio=breadth_pass_ratio,
        retrained=retrained,
        meta=meta,
        active_factors=active_factors,
    )
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
