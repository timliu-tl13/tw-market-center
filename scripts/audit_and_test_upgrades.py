import os
import sys
import subprocess
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
except ImportError:
    print("📦 自動補裝 lightgbm / scikit-learn / scipy...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "scikit-learn", "scipy"])
    import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    send_telegram_text,
    STOCK_CACHE_PATH
)

DEALER_HEDGE_PATH = "data/dealer_hedging_5y.parquet"
HORIZON = 20
TOP_N_FACTORS = 9
MAX_FACTOR_CORR = 0.72
COST_PCT = 0.25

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


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    if gl > 1e-9:
        return round(gw / gl, 2)
    return 9.99 if gw > 0 else 0.0


def _calc_mdd(daily_pnl_arr):
    a = np.asarray(daily_pnl_arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _time_decay_weights(dates_series, ref_date_str, half_life_days=365.0, floor_w=0.30):
    ref_dt = pd.to_datetime(ref_date_str)
    days_ago = (ref_dt - pd.to_datetime(dates_series)).dt.days.clip(lower=0).to_numpy(float)
    return floor_w + (1.0 - floor_w) * np.exp(-np.log(2.0) * days_ago / half_life_days)


def _rolling_corr_by_group(df, group_col, x_col, y_col, win):
    """純向量化分組滾動相關係數（相容 pandas 3.x 且零 MultiIndex 異常）"""
    x = df[x_col].to_numpy(float)
    y = df[y_col].to_numpy(float)
    tmp = pd.DataFrame({
        "g": df[group_col].values,
        "x": x, "y": y, "xy": x * y, "x2": x * x, "y2": y * y
    }, index=df.index)
    grp = tmp.groupby("g", group_keys=False)
    mx = grp["x"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    my = grp["y"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    mxy = grp["xy"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    mx2 = grp["x2"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    my2 = grp["y2"].transform(lambda s: s.rolling(win, min_periods=win // 2).mean())
    cov = mxy - mx * my
    vx = (mx2 - mx * mx).clip(lower=0.0)
    vy = (my2 - my * my).clip(lower=0.0)
    denom = np.sqrt(vx * vy)
    return np.where(denom > 1e-12, cov / denom, 0.0)


def build_full_t20_dataset():
    """建立與線上雙引擎 run_t20_forward_lgb.py 一致的完整 44 個候選因子與 K 棒查表"""
    if not os.path.exists(STOCK_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {STOCK_CACHE_PATH}")

    df = pd.read_parquet(STOCK_CACHE_PATH)
    id_c = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_c].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for c in ["open", "max", "min", "close"]:
        df[c] = df[c].apply(sfloat)
    df = df[df["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    df["vol_lots"] = df["vol_lots"].apply(sfloat) if "vol_lots" in df.columns else (df["Trading_Volume"].apply(sfloat) / 1000.0)

    if os.path.exists(DEALER_HEDGE_PATH):
        try:
            dh = pd.read_parquet(DEALER_HEDGE_PATH)
            dh["code"], dh["date"] = dh["code"].astype(str).str.strip(), dh["date"].astype(str).str.slice(0, 10)
            df = df.merge(dh[["code", "date", "dh_lots"]].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
        except Exception:
            pass

    # 先保留完整原始日 K 序列供逐日路徑停損模擬查表
    code_bars = {}
    for code, grp in df.groupby("code", sort=False):
        gs = grp.sort_values("date").reset_index(drop=True)
        code_bars[str(code)] = {
            "date_to_idx": {d: idx for idx, d in enumerate(gs["date"].astype(str))},
            "dates": gs["date"].astype(str).to_numpy(),
            "open": gs["open"].to_numpy(float),
            "high": gs["max"].to_numpy(float),
            "low": gs["min"].to_numpy(float),
            "close": gs["close"].to_numpy(float),
        }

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
        nm = f"mom_{w}d"
        df[nm] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
        factors.append(nm)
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
        df[f"pv_corr_{w}d"] = _rolling_corr_by_group(df, "code", "close", "vol_lots", w)
        df[f"rv_corr_{w}d"] = _rolling_corr_by_group(df, "code", "ret_1d", "vol_lots", w)
        factors.extend([f"pv_corr_{w}d", f"rv_corr_{w}d"])

    for w in (10, 20):
        u_s = g["up_vol"].transform(lambda s, win=w: s.rolling(win).sum())
        d_s = g["dn_vol"].transform(lambda s, win=w: s.rolling(win).sum()).replace(0, np.nan)
        df[f"up_dn_vol_ratio_{w}d"] = u_s / d_s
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
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    df["bias_ma20"] = (df["close"] - ma20) / ma20
    df["bias_ma60"] = (df["close"] - ma60) / ma60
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

    en_op = g["open"].shift(-1)
    df["fwd_ret_20d"] = ((g["close"].shift(-HORIZON) - en_op) / en_op.replace(0, np.nan)) * 100.0 - COST_PCT
    df["end_t20"] = g["date"].shift(-HORIZON)
    med = df.groupby("date")["fwd_ret_20d"].transform("median")
    df["target_win_20d"] = np.where(df["fwd_ret_20d"].notna(), (df["fwd_ret_20d"] > med).astype(float), np.nan)

    return df, factors, code_bars


def generate_monthly_walk_forward_signals(df, factors, oos_start="2024-01-01"):
    """逐月滾動重訓（共36個月），嚴格 20 日隔離帶 (end_t20 < 當月首日)"""
    df = df.dropna(subset=["mom_60d", "ret_std_40d"]).reset_index(drop=True)
    for f in factors:
        df[f] = df[f].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    rank_f = df.groupby("date")[factors].rank(pct=True) - 0.5
    rank_y = df.groupby("date")["fwd_ret_20d"].rank(pct=True) - 0.5

    df["_ym"] = df["date"].str.slice(0, 7)
    oos_months = sorted(df[df["date"] >= oos_start]["_ym"].unique().tolist())

    df["prob_lgb"] = np.nan
    df["exp_ret"] = np.nan
    df["reg_gate"] = 999.0

    for ym in oos_months:
        m_idx = df[df["_ym"] == ym].index
        m_start = str(df.loc[m_idx, "date"].min())

        tr_mask = (df["end_t20"] < m_start) & df["fwd_ret_20d"].notna()
        tr = df[tr_mask]
        if len(tr) < 5000:
            continue

        rf_sub = rank_f.loc[tr.index]
        ry_sub = rank_y.loc[tr.index]
        ic_by_day = rf_sub.multiply(ry_sub, axis=0).groupby(tr["date"]).mean()
        icir_s = (ic_by_day.mean() / ic_by_day.std().replace(0, np.nan)).abs().dropna().sort_values(ascending=False)
        if len(icir_s) < TOP_N_FACTORS:
            continue

        u_dates = sorted(tr["date"].unique().tolist())
        cutoff_d = u_dates[-240] if len(u_dates) >= 240 else u_dates[0]
        cand_cols = icir_s.index.tolist()
        cmat = tr[tr["date"] >= cutoff_d][cand_cols].corr(method="spearman").abs().fillna(0.0)

        top9 = []
        for fn in cand_cols:
            if not any(float(cmat.loc[fn, sf]) >= MAX_FACTOR_CORR for sf in top9):
                top9.append(fn)
            if len(top9) >= TOP_N_FACTORS:
                break
        if len(top9) < TOP_N_FACTORS:
            for fn in cand_cols:
                if fn not in top9:
                    top9.append(fn)
                if len(top9) >= TOP_N_FACTORS:
                    break

        sw = _time_decay_weights(tr["date"], m_start, half_life_days=365.0, floor_w=0.30)

        cls_m = lgb.LGBMClassifier(**LGB_CLS_PARAMS)
        cls_m.fit(tr[top9], tr["target_win_20d"].astype(int))

        reg_m = lgb.LGBMRegressor(**LGB_REG_PARAMS)
        reg_m.fit(tr[top9], np.clip(tr["fwd_ret_20d"].to_numpy(float), -15.0, 25.0), sample_weight=sw)
        r_gate = max(0.50, float(np.percentile(reg_m.predict(tr[top9]), 85)))

        df.loc[m_idx, "prob_lgb"] = cls_m.predict_proba(df.loc[m_idx, top9])[:, 1]
        df.loc[m_idx, "exp_ret"] = reg_m.predict(df.loc[m_idx, top9])
        df.loc[m_idx, "reg_gate"] = r_gate

    # 僅評估已完整走完 20 日觀察期之樣本外區間，確保 5 種方案出場跑道完全對等
    oos_df = df[(df["date"] >= oos_start) & df["prob_lgb"].notna() & df["end_t20"].notna()].copy()
    return oos_df


def _simulate_single_trade_path(cg, sig_i, atr_ref, scheme):
    """
    零同日高低點順序偷看之單筆波段模擬（T+1 開盤進 -> 最長抱至 T+20 收盤）：
    - 當日先以『前一日收盤已確立』之 cur_stop 檢核今日開盤跳空與今日最低價；
    - 當日未觸損存活後，才於收盤用今日最高價更新『次一交易日起生效』之波段高點與移動停利線。
    """
    op, hi, lo, cl, dates = cg["open"], cg["high"], cg["low"], cg["close"], cg["dates"]
    n = len(op)
    en_idx = sig_i + 1
    last_j = min(sig_i + HORIZON, n - 1)
    if en_idx >= n or en_idx > last_j:
        return None

    en_p = float(op[en_idx])
    if en_p <= 0:
        return None

    atr_v = float(atr_ref) if (np.isfinite(atr_ref) and atr_ref > 0) else 5.0
    sl_w = float(np.clip(1.8 * atr_v, 8.0, 14.0)) / 100.0

    if scheme == "HOLD20":
        cur_stop = -1.0
        trail_active = False
        act_gain, trail_w, be_floor = 999.0, sl_w, 0.0
    elif scheme == "PLAN_A":
        cur_stop = en_p * (1.0 - sl_w)
        trail_active = False
        act_gain, trail_w, be_floor = 999.0, sl_w, 0.0
    elif scheme == "PLAN_B":
        cur_stop = en_p * (1.0 - sl_w)
        trail_active = True
        act_gain, trail_w, be_floor = 0.0, sl_w, 0.0
    elif scheme == "PLAN_C1":
        cur_stop = en_p * (1.0 - sl_w)
        trail_active = False
        act_gain = float(np.clip(2.0 * atr_v, 10.0, 20.0)) / 100.0
        trail_w = sl_w
        be_floor = en_p * 1.010
    elif scheme == "PLAN_C2":
        cur_stop = en_p * (1.0 - sl_w)
        trail_active = False
        act_gain = float(np.clip(1.6 * atr_v, 9.0, 16.0)) / 100.0
        trail_w = float(np.clip(1.35 * atr_v, 6.5, 11.0)) / 100.0
        be_floor = en_p * 1.015
    else:
        raise ValueError(f"未知方案: {scheme}")

    peak_hi = en_p
    ex_p = float(cl[last_j])
    ex_idx = last_j
    reason = "HOLD"
    mtm_points = []

    for j in range(en_idx, last_j + 1):
        b_op, b_hi, b_lo, b_cl = float(op[j]), float(hi[j]), float(lo[j]), float(cl[j])

        # 1. 隔夜跳空開低跌破保護線 -> 直接以開盤跳空價滑價出場
        if j > en_idx and cur_stop > 0 and b_op <= cur_stop:
            ex_p = b_op
            ex_idx = j
            reason = "TRAIL" if cur_stop > en_p else "STOP"
            break

        # 2. 盤中最低價觸及昨日確立之保護線
        if cur_stop > 0 and b_lo <= cur_stop:
            ex_p = cur_stop
            ex_idx = j
            reason = "TRAIL" if cur_stop > en_p else "STOP"
            break

        # 3. 抱滿 20 個交易日收盤到期平倉
        if j == last_j:
            ex_p = b_cl
            ex_idx = j
            reason = "HOLD"
            break

        # 4. 當日存活未出場，記錄當日收盤盯市價值並於盤後更新次日生效之移動保護線
        mtm_points.append((str(dates[j]), b_cl / en_p))

        if b_hi > peak_hi:
            peak_hi = b_hi
        if (not trail_active) and scheme in ("PLAN_C1", "PLAN_C2"):
            if (peak_hi - en_p) / en_p >= act_gain:
                trail_active = True
        if trail_active:
            cand_stop = peak_hi * (1.0 - trail_w)
            if be_floor > 0:
                cand_stop = max(cand_stop, be_floor)
            cur_stop = max(cur_stop, cand_stop)

    net_ret = ((ex_p - en_p) / en_p) * 100.0 - COST_PCT
    mtm_points.append((str(dates[ex_idx]), 1.0 + net_ret / 100.0))

    return {
        "entry_date": str(dates[en_idx]),
        "exit_date": str(dates[ex_idx]),
        "hold_d": ex_idx - en_idx + 1,
        "net_ret": net_ret,
        "reason": reason,
        "mtm_points": mtm_points,
    }


def simulate_m1_portfolio(oos_df, code_bars, all_cal_dates, scheme, require_dual_resonance=True, max_slots=5, max_new_day=2, slot_eq_pct=10.0):
    """
    模擬 M1 獨立波段倉位池（5 槽 × 單檔 10 萬 = 佔 100 萬帳戶 10%，最高動用 50 萬現貨多單；同股續留不疊倉）
    並以逐日盯市 (Daily Mark-to-Market) 統計真實持倉淨值曲線與 2026 下半年震盪期表現
    """
    # 預計算每日全池現貨護盾狀態
    day_shield = oos_df.groupby("date", as_index=False).agg(
        avg_exp=("exp_ret", "mean"),
        pass_pct=("exp_ret", lambda s: float((s >= oos_df.loc[s.index, "reg_gate"]).mean() * 100.0))
    )
    safe_dates = set(day_shield[~((day_shield["avg_exp"] < 0.0) & (day_shield["pass_pct"] < 10.0))]["date"].astype(str))

    top5_per_day = (
        oos_df.sort_values(["date", "prob_lgb", "exp_ret"], ascending=[True, False, False])
        .groupby("date", sort=False)
        .head(5)
    )
    if require_dual_resonance:
        top5_per_day = top5_per_day[top5_per_day["exp_ret"] >= top5_per_day["reg_gate"]]

    by_sig_date = {str(d): grp for d, grp in top5_per_day.groupby("date", sort=False)}
    daily_mtm_pnl = {d: 0.0 for d in all_cal_dates}

    active_until = {}  # code -> exit_date (平倉當日收盤後才釋放槽位供次日新訊號使用)
    trades = []

    for d_sig in sorted(oos_df["date"].astype(str).unique()):
        # 釋放昨日及更早以前已平倉之槽位（若 exit_date == d_sig，於今日盤後已空出，可排入明日 T+1 開盤新單）
        active_until = {c: ex_d for c, ex_d in active_until.items() if ex_d > d_sig}
        if (d_sig not in safe_dates) or (len(active_until) >= max_slots) or (d_sig not in by_sig_date):
            continue

        added = 0
        for _, row in by_sig_date[d_sig].iterrows():
            if len(active_until) >= max_slots or added >= max_new_day:
                break
            c = str(row["code"])
            if c in active_until or c not in code_bars:
                continue

            cg = code_bars[c]
            sig_i = cg["date_to_idx"].get(d_sig)
            if sig_i is None:
                continue

            sim = _simulate_single_trade_path(cg, sig_i, row["atr10_pct"], scheme)
            if sim is None:
                continue

            active_until[c] = sim["exit_date"]
            added += 1
            trades.append(sim)

            prev_v = 1.0
            for dt_m, cur_v in sim["mtm_points"]:
                if dt_m in daily_mtm_pnl:
                    daily_mtm_pnl[dt_m] += slot_eq_pct * (cur_v - prev_v)
                prev_v = cur_v

    mtm_series = pd.Series([daily_mtm_pnl[d] for d in all_cal_dates], index=all_cal_dates, dtype=float)
    return trades, mtm_series


def format_scheme_line(label, trades, mtm_series):
    if not trades:
        return f"• {label}：0筆"

    rets = np.array([t["net_ret"] for t in trades], float)
    hds = np.array([t["hold_d"] for t in trades], float)
    wr = (rets > 0).mean() * 100.0
    pf = _calc_pf(rets)

    wins = rets[rets > 0]
    losses = np.abs(rets[rets < 0])
    payoff = round(float(wins.mean() / losses.mean()), 2) if (len(wins) > 0 and len(losses) > 0) else 0.0

    tot_eq = float(mtm_series.sum())
    mdd_eq = _calc_mdd(mtm_series.to_numpy(float))
    calmar = round(tot_eq / mdd_eq, 2) if mdd_eq > 0.05 else 99.0

    # 2026 下半年 (2026-07-01 起) 震盪回檔期表現
    s_26h2 = mtm_series[mtm_series.index >= "2026-07-01"]
    eq_26h2 = float(s_26h2.sum())
    mdd_26h2 = _calc_mdd(s_26h2.to_numpy(float))

    n = len(trades)
    r_hold = sum(1 for t in trades if t["reason"] == "HOLD") / n * 100.0
    r_trail = sum(1 for t in trades if t["reason"] == "TRAIL") / n * 100.0
    r_stop = sum(1 for t in trades if t["reason"] == "STOP") / n * 100.0

    return (
        f"• <b>{label}</b>\n"
        f"  ├ {n}筆(均抱{hds.mean():.1f}日)｜勝率 <b>{wr:.1f}%</b>｜賺賠 {payoff}:1｜單筆均 <b>{rets.mean():+.2f}%</b>｜PF <b>{pf}</b>\n"
        f"  ├ 3年帳戶淨值：<b>{tot_eq:+.1f}%</b>｜逐日盯市MDD：<b>-{mdd_eq:.1f}%</b>｜報風比(淨值/MDD)：<b>{calmar}x</b>\n"
        f"  └ 2026H2大震盪：淨值 <b>{eq_26h2:+.1f}%</b> (MDD -{mdd_26h2:.1f}%)｜出場結構：滿20日 {r_hold:.0f}% / 鎖利 {r_trail:.0f}% / 停損 {r_stop:.0f}%"
    )


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    print(f"🔬 啟動【M1 (T+20 AI波段多單) 出場風控 A / B / C 三方案真實盲測對決】...")

    df, factors, code_bars = build_full_t20_dataset()
    oos_df = generate_monthly_walk_forward_signals(df, factors, oos_start="2024-01-01")
    all_cal_dates = sorted(df[df["date"] >= "2024-01-01"]["date"].astype(str).unique().tolist())

    schemes = [
        ("基準0｜無停損・純抱滿20日 (原始標籤對照)", "HOLD20"),
        ("方案A｜純成本硬停損 -1.8×ATR10 (-8%~-14%)", "PLAN_A"),
        ("方案B｜首日起高點回檔 -1.8×ATR10 (全程吊燈)", "PLAN_B"),
        ("方案C1｜二段式：賺2.0×ATR啟動高點回檔-1.8×ATR (+1%保底)", "PLAN_C1"),
        ("方案C2｜二段式緊縮：賺1.6×ATR啟動高點回檔-1.35×ATR (+1.5%保底)", "PLAN_C2"),
    ]

    lines_m1 = [
        f"🤖 <b>【第7主力 M1 (T+20 AI波段多單) 出場方案 3年逐月盲測對決】</b>（{today_str}）",
        "📏 規格：2024-01~2026-12 (36次月頻重訓・20日隔離・T+1開盤進扣0.25%)｜獨立波段5槽×10萬(最高動用100萬帳戶之50%)｜逐日盯市MDD",
        "━━━━━━━━━━━━━━━━━━",
        "🔥 <b>【模式一：M1 雙模共振嚴選池 (Top 5 ∩ 絕對期望達標)】</b>"
    ]
    for lbl, sc in schemes:
        trs, mtm = simulate_m1_portfolio(oos_df, code_bars, all_cal_dates, sc, require_dual_resonance=True)
        lines_m1.append(format_scheme_line(lbl, trs, mtm))

    lines_top5 = [
        "━━━━━━━━━━━━━━━━━━",
        "📊 <b>【模式二：Top 5 常態選股池 (不限雙模共振・有空槽即補)】</b>"
    ]
    for lbl, sc in schemes:
        trs, mtm = simulate_m1_portfolio(oos_df, code_bars, all_cal_dates, sc, require_dual_resonance=False)
        lines_top5.append(format_scheme_line(lbl, trs, mtm))

    msg1 = "\n".join(lines_m1)
    msg2 = "\n".join(lines_top5)
    print(msg1)
    print(msg2)
    send_telegram_text(msg1, label="M1波段出場方案對決(雙模共振池)")
    send_telegram_text(msg2, label="M1波段出場方案對決(Top5常態池)")


if __name__ == "__main__":
    main()
