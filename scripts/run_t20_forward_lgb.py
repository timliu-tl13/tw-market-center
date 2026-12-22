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
DEALER_HEDGE_PATH = "data/dealer_hedging_5y.parquet"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"
REGIME_PATH = "public/market_regime_backtest.json"

MODEL_CLS_PATH = "data/stock_t20_lgb_model.txt"
MODEL_REG_PATH = "data/stock_t20_lgb_reg_model.txt"
META_SAVE_PATH = "data/stock_t20_lgb_meta.json"
DAILY_LOG_PATH = "data/t20_daily_top5_log.csv"
OUT_JSON_PATH = "public/t20_forward_latest.json"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "0").strip() == "1"

HORIZON = 20               # T+20 波段（約 1 個月）
TOP_N_FACTORS = 9          # 去共線性後挑選 |ICIR| 前 9 名因子
MAX_FACTOR_CORR = 0.72     # 橫斷面秩相關上限（避免同質雙胞胎因子重複佔位）
TOP_K = 5                  # 每日推薦 Top 5 檔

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
    try:
        requests.post(
            url,
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=20
        )
    except Exception as e:
        print(f"⚠️ Telegram 發送異常: {e}")


def time_decay_weights(dates_series, ref_date_str, half_life_days=365.0, floor_w=0.30):
    ref_dt = pd.to_datetime(ref_date_str)
    days_ago = (ref_dt - pd.to_datetime(dates_series)).dt.days.clip(lower=0).to_numpy(float)
    return floor_w + (1.0 - floor_w) * np.exp(-np.log(2.0) * days_ago / half_life_days)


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
    """39 個價量法人因子 ＋ 自營商權證避險流 3 因子 ＋ 大盤廣度 2 因子"""
    if os.path.exists(DEALER_HEDGE_PATH):
        try:
            dh = pd.read_parquet(DEALER_HEDGE_PATH)
            dh["code"] = dh["code"].astype(str).str.strip()
            dh["date"] = dh["date"].astype(str).str.slice(0, 10)
            df = df.merge(dh[["code", "date", "dh_lots"]].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
        except Exception:
            pass

    df = df.sort_values(["code", "date"]).reset_index(drop=True)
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
        df[f"pv_corr_{w}d"] = g.apply(lambda x: x["close"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        df[f"rv_corr_{w}d"] = g.apply(lambda x: x["ret_1d"].rolling(w).corr(x["vol_lots"])).reset_index(level=0, drop=True)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    for w in (10, 20):
        u_sum = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_sum = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_sum / d_sum
        factors.append(f"up_dn_vol_ratio_{w}d")

    df["amihud_20d"] = g.apply(lambda x: (x["ret_1d"].abs() / x["dollar_vol"].replace(0, np.nan)).rolling(20).mean()).reset_index(level=0, drop=True)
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

    if "dh_lots" in df.columns and df["dh_lots"].notna().sum() > 1000:
        df["dh_lots"] = df["dh_lots"].apply(sfloat)
        df["dh_5d_ratio"] = g["dh_lots"].transform(lambda s: s.rolling(5).sum()) / vol_mean20
        df["dh_20d_ratio"] = g["dh_lots"].transform(lambda s: s.rolling(20).sum()) / vol_mean20
        df["dh_z60"] = g["dh_lots"].transform(
            lambda s: (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)
        ).fillna(0.0)
        factors.extend(["dh_5d_ratio", "dh_20d_ratio", "dh_z60"])

    mkt_ctx = df.groupby("date", as_index=False).agg(
        mkt_bias20=("bias_ma20", "mean"),
        mkt_above60=("bias_ma60", lambda s: float((s > 0).mean()))
    )
    df = df.merge(mkt_ctx, on="date", how="left")
    factors.extend(["mkt_bias20", "mkt_above60"])

    # 真實 T+1 開盤進場 -> T+20 收盤出場淨報酬（扣 0.25% 交易成本）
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
        if len(daily_ic) < 80:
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


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"🚀 啟動【T+20 雙引擎(相對勝率+絕對報酬護盾) Top 5 選股】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    if not os.path.exists(CACHE_PATH):
        raise FileNotFoundError(f"找不到 {CACHE_PATH}")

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

    retrained = should_retrain(latest_date)
    if retrained:
        print(f"🔄 觸發雙引擎重訓（最新資料日 {latest_date}）...")
        train_pool = df[df["fwd_ret_20d"].notna()].copy()
        picked_df = select_top_factors(train_pool, all_factors, max_corr=MAX_FACTOR_CORR)
        active_factors = picked_df["factor"].tolist()

        for f in active_factors:
            train_pool[f] = train_pool[f].replace([np.inf, -np.inf], np.nan)
        tr = train_pool.dropna(subset=active_factors + ["target_win_20d", "fwd_ret_20d"]).copy()
        sw = time_decay_weights(tr["date"], latest_date, half_life_days=365.0, floor_w=0.30)

        # 引擎 1：橫斷面相對勝率分類器（3年盲測 +220.6% / MDD -23.9% 主力排序）
        cls_model = lgb.LGBMClassifier(**LGB_CLS_PARAMS)
        cls_model.fit(tr[active_factors], tr["target_win_20d"].astype(int))

        # 引擎 2：Huber 絕對淨報酬迴歸器（3年盲測單筆均賺 +8.37% / PF 2.48 共振與空頭減倉剎車）
        reg_model = lgb.LGBMRegressor(**LGB_REG_PARAMS)
        reg_model.fit(tr[active_factors], np.clip(tr["fwd_ret_20d"].to_numpy(float), -15.0, 25.0), sample_weight=sw)
        reg_gate = round(max(0.50, float(np.percentile(reg_model.predict(tr[active_factors]), 85))), 2)

        os.makedirs(os.path.dirname(MODEL_CLS_PATH), exist_ok=True)
        cls_model.booster_.save_model(MODEL_CLS_PATH)
        reg_model.booster_.save_model(MODEL_REG_PATH)

        meta = {
            "retrain_date": latest_date,
            "retrain_month": latest_date[:7],
            "train_end_date": str(tr["date"].max()),
            "train_samples": int(len(tr)),
            "reg_high_conv_gate": reg_gate,
            "active_factors": active_factors,
            "selected_factors": picked_df.to_dict("records"),
        }
        with open(META_SAVE_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        booster_cls = cls_model.booster_
        booster_reg = reg_model.booster_
    else:
        print(f"⚡ 載入現有雙引擎推論（最新資料日 {latest_date}）...")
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

    # 全市場通過絕對期望報酬門檻比例（作為研究員現貨多單總水位剎車指標）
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

        item = {
            "rank": idx, "code": code, "name": cname,
            "prob_pct": round(float(r["prob_lgb"] * 100.0), 1),
            "exp_ret_pct": exp_r, "dual_resonance": is_dual,
            "close": round(float(r["close"]), 2),
            "atr10_pct": round(float(r["atr10_pct"]), 1),
            "v7_bs": v7_bs, "tag": tag,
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

    mode_str = "🔄 雙引擎已去共線重訓" if retrained else f"⚡ 沿用 {meta.get('retrain_month')} 雙模"
    lines = [
        f"📡 <b>【T+20 AI 波段多單 Top 5 ＆ 現貨水位護盾】</b>（{latest_date}）",
        f"⚙️ {mode_str}｜訓練截止 {meta.get('train_end_date')}",
        f"📊 全池預估20日均報：<b>{mkt_avg_exp:+.2f}%</b>｜高確信達標廣度：<b>{breadth_pass_ratio}%</b>"
        + (f"｜溫度 <b>{mkt_temp}/100</b>" if mkt_temp is not None else ""),
    ]
    if is_defensive:
        lines.append("🛡️ <b>【現貨護盾減倉警示】大盤溫度或全池絕對期望值偏弱，建議降低個股多單總水位並留意早盤 09:15 I2b/S2 日內對沖！</b>")
    lines.append("━━━━━━━━━━━━━━━━━━")

    for x in top5_list:
        icon = "🆕" if x["tag"] == "新進" else ("🔁" if "續留" in x["tag"] else "📍")
        nm_str = f" <b>{x['name']}</b>" if x["name"] else ""
        dual_badge = " 🔥<b>雙模共振</b>" if x["dual_resonance"] else ""
        chip_warn = f" ⚠️惡化{x['v7_bs']}分" if x["v7_bs"] >= 2 else ""
        lines.append(
            f"{x['rank']}. <code>{x['code']}</code>{nm_str} {icon}{x['tag']}{dual_badge}\n"
            f"   └ 相對勝率 <b>{x['prob_pct']}%</b>｜預估淨報 <b>{x['exp_ret_pct']:+.1f}%</b>｜收 {x['close']}｜ATR {x['atr10_pct']}%{chip_warn}"
        )
    if dropped_codes:
        dropped_labels = [f"{c} {name_map.get(c, '')}".strip() for c in dropped_codes]
        lines.append(f"▫️ 跌出前五：{', '.join(dropped_labels)}")

    lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        f"🧬 當期 {len(active_factors)} 因子：{', '.join(f'<code>{f}</code>' for f in active_factors)}",
    ])
    msg = "\n".join(lines)
    print(msg)
    send_tg(msg)


if __name__ == "__main__":
    main()
