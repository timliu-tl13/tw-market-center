import os
import sys
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text
)

PARQUET_1M_PATH = "data/tx_1m_5y.parquet"
CERT_INTRA_REPORT_PATH = "public/intraday_vol_cert_report.json"

ACCOUNT_EQUITY = 1_000_000      # 帳戶淨值 100 萬台幣
RISK_PER_TRADE_PCT = 0.012      # 日內波動策略單筆風險預算 1.2% = 12,000 元
TMF_POINT_VALUE = 10            # 微台指每點 10 元
N_SIMULATIONS = 5000            # 蒙地卡羅平行宇宙模擬次數

CRISIS_WINDOWS = [
    ("2022升息空頭年", "2022-01-01", "2022-10-31"),
    ("2024/08千點熔斷股災", "2024-07-15", "2024-08-15"),
    ("2025/04關稅風暴急殺", "2025-03-25", "2025-04-30")
]


def load_tx_1m_dataframe():
    """優先載入本地台指期 1 分鐘 K 線快取，修正 date+minute 並鎖定每日主力合約"""
    df = pd.DataFrame()
    if os.path.exists(PARQUET_1M_PATH):
        try:
            df = pd.read_parquet(PARQUET_1M_PATH)
            print(f"✅ 成功載入本地台指期 1 分鐘 K 線快取：{len(df):,} 筆")
        except Exception as e:
            print(f"⚠️ 讀取 parquet 警告: {e}")

    if df.empty:
        now_tw = datetime.utcnow() + timedelta(hours=8)
        end_str = now_tw.strftime("%Y-%m-%d")
        start_str = (now_tw - timedelta(days=730)).strftime("%Y-%m-%d")
        print("📡 從 FinMind 下載台指期 1 分鐘 K 線資料...")
        df = fetch_finmind("TaiwanFuturesKLine", data_id="TX", start_date=start_str, end_date=end_str, ignore_budget=True)

    if df.empty:
        return pd.DataFrame()

    col_map = {}
    if "max" in df.columns and "high" not in df.columns:
        col_map["max"] = "high"
    if "min" in df.columns and "low" not in df.columns:
        col_map["min"] = "low"
    if col_map:
        df = df.rename(columns=col_map)

    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
        else:
            df[col] = 0.0

    df = df[df["close"] > 0].copy()
    if "minute" in df.columns:
        dt_series = pd.to_datetime(
            df["date"].astype(str).str.slice(0, 10) + " " + df["minute"].astype(str).str.strip(),
            errors="coerce"
        )
    else:
        dt_series = pd.to_datetime(df["date"], errors="coerce")

    df["dt"] = dt_series
    df = df.dropna(subset=["dt"]).copy()
    df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
    df["hhmm"] = df["dt"].dt.hour * 100 + df["dt"].dt.minute

    reg_cnt = int(((df["hhmm"] >= 845) & (df["hhmm"] <= 1345)).sum())
    utc_cnt = int(((df["hhmm"] >= 45) & (df["hhmm"] <= 545)).sum())
    if reg_cnt == 0 and utc_cnt > 0:
        print("🛠️ 偵測到 UTC 時間，自動 +8 小時轉換為台灣時間...")
        df["dt"] = df["dt"] + pd.Timedelta(hours=8)
        df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["hhmm"] = df["dt"].dt.hour * 100 + df["dt"].dt.minute

    if "contract_date" in df.columns:
        vol_by_contract = df.groupby(["trade_date", "contract_date"])["volume"].sum().reset_index()
        main_contracts = (
            vol_by_contract.sort_values(["trade_date", "volume"], ascending=[True, False])
            .drop_duplicates("trade_date")[["trade_date", "contract_date"]]
        )
        df = df.merge(main_contracts, on=["trade_date", "contract_date"], how="inner")
        print(f"🔎 [診斷] 已鎖定每日主力合約，過濾後總筆數: {len(df):,} | 合約範例: {main_contracts['contract_date'].head(3).tolist()}")

    df = df.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    print(f"🔎 [診斷] 實際資料區間: {df['trade_date'].min()} ~ {df['trade_date'].max()} | 總筆數: {len(df):,}")
    return df


def build_daily_atr_and_prev_levels(df_1m):
    """計算每日日盤基準（08:45~13:45）的 ATR20、前日收盤、前日低點與 20 日早盤均量"""
    reg = df_1m[(df_1m["hhmm"] >= 845) & (df_1m["hhmm"] <= 1345)].copy()
    daily = reg.groupby("trade_date").agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
        day_vol=("volume", "sum")
    ).reset_index().sort_values("trade_date").reset_index(drop=True)

    morning = reg[(reg["hhmm"] >= 845) & (reg["hhmm"] <= 1015)].groupby("trade_date")["volume"].sum().rename("morn_vol")
    daily = daily.merge(morning, on="trade_date", how="left")
    daily["morn_vol"] = daily["morn_vol"].fillna(0.0)
    daily["morn_vol_ma20"] = daily["morn_vol"].rolling(20).mean().shift(1).fillna(1.0)

    prev_c = daily["day_close"].shift(1)
    tr = pd.concat([
        daily["day_high"] - daily["day_low"],
        (daily["day_high"] - prev_c).abs(),
        (daily["day_low"] - prev_c).abs()
    ], axis=1).max(axis=1)
    daily["atr_20"] = tr.rolling(20).mean().shift(1).fillna(240.0)
    daily["prev_close"] = prev_c.fillna(daily["day_open"])
    daily["prev_low"] = daily["day_low"].shift(1).fillna(daily["day_low"])
    return daily.set_index("trade_date").to_dict("index")


def simulate_ab_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=6.0):
    """
    同場回測 V1 (Baseline) 與 V2 (Optimized) 共 4 支日內策略（13:40 強制平倉）：
    - VOL_A_V1: 舊版 V 轉多（1.25x ATR20、站回 38.2% 與 VWAP 進場）
    - VOL_A_V2: W 底 V 轉多（1.00x ATR20、反彈->第二腳不破低->破頸線＋連5根站穩 VWAP）
    - VOL_B_V1: 舊版順勢空（破前低即空，追蹤停利 0.45x / 0.25x）
    - VOL_B_V2: 優化順勢空（連3根壓在前低與VWAP下且不過前30分高＋寬追蹤 0.70x / 0.35x）
    """
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT
    trades = {"VOL_A_V1": [], "VOL_A_V2": [], "VOL_B_V1": [], "VOL_B_V2": []}

    reg_df = df_1m[(df_1m["hhmm"] >= 845) & (df_1m["hhmm"] <= 1345)].copy()
    grouped = reg_df.groupby("trade_date", sort=True)

    for d_str, day_bars in grouped:
        info = daily_map.get(d_str)
        if not info or len(day_bars) < 60:
            continue

        atr20 = float(info["atr_20"])
        prev_close = float(info["prev_close"])
        prev_low = float(info["prev_low"])
        morn_vol_avg = max(float(info["morn_vol_ma20"]), 1.0)
        if atr20 <= 30 or prev_close <= 0:
            continue

        bars = day_bars.reset_index(drop=True)
        pv_cum = (bars["close"] * bars["volume"].clip(lower=1.0)).cumsum()
        v_cum = bars["volume"].clip(lower=1.0).cumsum()
        bars["vwap"] = pv_cum / v_cum

        morn_mask = bars["hhmm"] <= 1015
        if morn_mask.sum() < 15:
            continue

        morn_bars = bars[morn_mask]
        morn_low = float(morn_bars["low"].min())
        morn_vol = float(morn_bars["volume"].sum())
        morn_drop_pts = prev_close - morn_low
        morn_vol_ratio = morn_vol / morn_vol_avg

        first30_bars = bars[bars["hhmm"] <= 915]
        first30_high = float(first30_bars["high"].max()) if not first30_bars.empty else float(bars.iloc[0]["high"])

        # ------------------------------------------------------------------
        # 1) VOL_A_V1（舊版 V 轉多）
        # ------------------------------------------------------------------
        if morn_drop_pts >= (atr20 * 1.25 * param_mult) and morn_vol_ratio >= (1.20 * param_mult):
            rebound_trigger = morn_low + morn_drop_pts * 0.382
            in_pos, entry, sl_pts, best, exit_raw = False, 0.0, 0.0, 0.0, None
            for _, b in bars[bars["hhmm"] > 1015].iterrows():
                hhmm = int(b["hhmm"])
                hi, lo, cl, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["vwap"])
                if not in_pos:
                    if hhmm <= 1230 and lo > morn_low and cl >= rebound_trigger and cl > vwap:
                        in_pos = True
                        entry = cl
                        sl_pts = float(np.clip((entry - morn_low) + atr20 * 0.20, 70.0, 260.0))
                else:
                    if hhmm >= 1340:
                        exit_raw = cl - entry
                        break
                    cur_sl = -(best - atr20 * 0.30) if best >= atr20 * 0.60 else sl_pts
                    if (lo - entry) <= -cur_sl:
                        exit_raw = -cur_sl
                        break
                    best = max(best, hi - entry)
            if in_pos and exit_raw is None:
                exit_raw = float(bars.iloc[-1]["close"]) - entry
            if in_pos and exit_raw is not None:
                net_pts = exit_raw - cost_pts
                lots = max(1, int(risk_budget_ntd // (sl_pts * TMF_POINT_VALUE)))
                trades["VOL_A_V1"].append({"date": d_str, "pnl_ntd": net_pts * TMF_POINT_VALUE * lots, "pts": net_pts, "lots": lots})

        # ------------------------------------------------------------------
        # 2) VOL_A_V2（W 底確認＋連 5 根 1 分 K 站穩 VWAP）
        # ------------------------------------------------------------------
        if morn_drop_pts >= (atr20 * 1.00 * param_mult) and morn_vol_ratio >= (1.15 * param_mult):
            in_pos, entry, sl_pts, best, exit_raw = False, 0.0, 0.0, 0.0, None
            stage = 0  # 0=等反彈, 1=等第二腳回測, 2=等破頸線+連5根站穩VWAP
            neck_high = morn_low
            second_low = morn_low
            vwap_hold_cnt = 0
            for _, b in bars[bars["hhmm"] > 1000].iterrows():
                hhmm = int(b["hhmm"])
                hi, lo, cl, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["vwap"])
                vwap_hold_cnt = (vwap_hold_cnt + 1) if cl > vwap else 0
                if not in_pos:
                    if lo < morn_low:
                        # 破早盤新低，重設結構
                        morn_low = lo
                        neck_high = lo
                        second_low = lo
                        stage = 0
                        continue
                    if stage == 0:
                        if hi >= morn_low + atr20 * 0.20:
                            neck_high = hi
                            stage = 1
                    elif stage == 1:
                        if hi > neck_high:
                            neck_high = hi
                        elif lo <= neck_high - atr20 * 0.12 and lo > morn_low:
                            second_low = lo
                            stage = 2
                    elif stage == 2:
                        second_low = min(second_low, lo)
                        if hhmm <= 1245 and cl >= neck_high and vwap_hold_cnt >= 5:
                            in_pos = True
                            entry = cl
                            sl_pts = float(np.clip((entry - second_low) + atr20 * 0.15, 60.0, 220.0))
                else:
                    if hhmm >= 1340:
                        exit_raw = cl - entry
                        break
                    cur_sl = -(best - atr20 * 0.30) if best >= atr20 * 0.65 else sl_pts
                    if (lo - entry) <= -cur_sl:
                        exit_raw = -cur_sl
                        break
                    best = max(best, hi - entry)
            if in_pos and exit_raw is None:
                exit_raw = float(bars.iloc[-1]["close"]) - entry
            if in_pos and exit_raw is not None:
                net_pts = exit_raw - cost_pts
                lots = max(1, int(risk_budget_ntd // (sl_pts * TMF_POINT_VALUE)))
                trades["VOL_A_V2"].append({"date": d_str, "pnl_ntd": net_pts * TMF_POINT_VALUE * lots, "pts": net_pts, "lots": lots})

        # ------------------------------------------------------------------
        # 3) VOL_B_V1（舊版波動順勢空）
        # ------------------------------------------------------------------
        in_pos, entry, best, exit_raw = False, 0.0, 0.0, None
        sl_pts_b1 = float(np.clip(atr20 * 0.45 * param_mult, 65.0, 220.0))
        r_hi, r_lo, r_vol = float(bars.iloc[0]["high"]), float(bars.iloc[0]["low"]), 0.0
        for _, b in bars.iterrows():
            hhmm = int(b["hhmm"])
            hi, lo, cl, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["vwap"])
            r_hi, r_lo, r_vol = max(r_hi, hi), min(r_lo, lo), r_vol + float(b["volume"])
            if not in_pos:
                if 910 <= hhmm <= 1200 and (r_hi - r_lo) >= (atr20 * 1.15 * param_mult) and cl < prev_low and cl < vwap and (r_vol / morn_vol_avg) >= 1.15:
                    in_pos = True
                    entry = cl
            else:
                if hhmm >= 1340:
                    exit_raw = entry - cl
                    break
                eff_sl = -(best - atr20 * 0.25) if best >= atr20 * 0.45 else sl_pts_b1
                if (entry - hi) <= -eff_sl:
                    exit_raw = -eff_sl
                    break
                best = max(best, entry - lo)
        if in_pos and exit_raw is None:
            exit_raw = entry - float(bars.iloc[-1]["close"])
        if in_pos and exit_raw is not None:
            net_pts = exit_raw - cost_pts
            lots = max(1, int(risk_budget_ntd // (sl_pts_b1 * TMF_POINT_VALUE)))
            trades["VOL_B_V1"].append({"date": d_str, "pnl_ntd": net_pts * TMF_POINT_VALUE * lots, "pts": net_pts, "lots": lots})

        # ------------------------------------------------------------------
        # 4) VOL_B_V2（假跌破過濾：連 3 根壓在前低與VWAP下且不過前30分高＋寬追蹤）
        # ------------------------------------------------------------------
        in_pos, entry, best, exit_raw = False, 0.0, 0.0, None
        sl_pts_b2 = float(np.clip(atr20 * 0.45 * param_mult, 65.0, 220.0))
        r_hi, r_lo, r_vol = float(bars.iloc[0]["high"]), float(bars.iloc[0]["low"]), 0.0
        below_cnt = 0
        for _, b in bars.iterrows():
            hhmm = int(b["hhmm"])
            hi, lo, cl, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["vwap"])
            r_hi, r_lo, r_vol = max(r_hi, hi), min(r_lo, lo), r_vol + float(b["volume"])
            below_cnt = (below_cnt + 1) if (cl < prev_low and cl < vwap) else 0
            if not in_pos:
                if (
                    915 <= hhmm <= 1215
                    and (r_hi - r_lo) >= (atr20 * 1.15 * param_mult)
                    and below_cnt >= 3
                    and r_hi <= first30_high * 1.001
                    and (r_vol / morn_vol_avg) >= 1.15
                ):
                    in_pos = True
                    entry = cl
            else:
                if hhmm >= 1340:
                    exit_raw = entry - cl
                    break
                # 寬追蹤移動停利：浮盈達 0.70x ATR20 後，回吐 0.35x ATR20 才出場
                eff_sl = -(best - atr20 * 0.35) if best >= atr20 * 0.70 else sl_pts_b2
                if (entry - hi) <= -eff_sl:
                    exit_raw = -eff_sl
                    break
                best = max(best, entry - lo)
        if in_pos and exit_raw is None:
            exit_raw = entry - float(bars.iloc[-1]["close"])
        if in_pos and exit_raw is not None:
            net_pts = exit_raw - cost_pts
            lots = max(1, int(risk_budget_ntd // (sl_pts_b2 * TMF_POINT_VALUE)))
            trades["VOL_B_V2"].append({"date": d_str, "pnl_ntd": net_pts * TMF_POINT_VALUE * lots, "pts": net_pts, "lots": lots})

    return trades


# ==============================================================================
# 五關機構級極端壓力認證引擎
# ==============================================================================

def gate1_monte_carlo(pnl_arr, max_mdd_limit=150_000.0):
    arr = np.asarray(pnl_arr, dtype=float)
    n = len(arr)
    rng = np.random.default_rng(42)
    idx_mat = rng.integers(0, n, size=(N_SIMULATIONS, n))
    noise = rng.normal(loc=-120.0, scale=450.0, size=(N_SIMULATIONS, n))
    sim_pnls = arr[idx_mat] + noise

    cum = np.cumsum(sim_pnls, axis=1)
    cum_z = np.concatenate([np.zeros((N_SIMULATIONS, 1)), cum], axis=1)
    peaks = np.maximum.accumulate(cum_z, axis=1)
    max_dds = np.max(peaks[:, 1:] - cum, axis=1)
    totals = cum[:, -1]

    p95_mdd = float(np.percentile(max_dds, 95))
    p99_mdd = float(np.percentile(max_dds, 99))
    p05_tot = float(np.percentile(totals, 5))
    ruin_pct = float(np.mean(max_dds >= max_mdd_limit) * 100.0)
    passed = (p95_mdd <= max_mdd_limit) and (ruin_pct < 5.0) and (p05_tot > 0)
    return passed, {
        "p95_mdd": int(round(p95_mdd)),
        "p99_mdd": int(round(p99_mdd)),
        "p05_total": int(round(p05_tot)),
        "ruin_pct": round(ruin_pct, 2)
    }


def gate2_crisis_stress(records, max_crisis_loss=120_000.0):
    worst_loss = 0.0
    win_map = {}
    for c_name, c_start, c_end in CRISIS_WINDOWS:
        net_c = sum(r["pnl_ntd"] for r in records if c_start <= r["date"] <= c_end)
        win_map[c_name] = int(round(net_c))
        if net_c < worst_loss:
            worst_loss = net_c
    return abs(worst_loss) <= max_crisis_loss, {"worst_crisis_pnl": int(round(worst_loss)), "windows": win_map}


def gate3_parameter_plateau(neighbor_totals):
    pos_cnt = sum(1 for tot in neighbor_totals if tot > 0)
    ratio = round(pos_cnt / len(neighbor_totals) * 100.0, 1) if neighbor_totals else 100.0
    return ratio >= 75.0, {"positive_ratio": ratio}


def gate4_execution_degradation(degraded_pnl_arr):
    arr = np.sort(np.asarray(degraded_pnl_arr, dtype=float))
    if len(arr) < 8:
        return False, {"net_after_trim": 0, "pf_after_trim": 0.0}
    cut_n = max(1, int(len(arr) * 0.05))
    trimmed = arr[:-cut_n]
    net_sum = float(np.sum(trimmed))
    gross_win = float(np.sum(trimmed[trimmed > 0]))
    gross_loss = abs(float(np.sum(trimmed[trimmed < 0])))
    pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else 9.99
    return (net_sum > 0) and (pf >= 1.15), {"net_after_trim": int(round(net_sum)), "pf_after_trim": pf}


def gate5_walk_forward_recent(records, cutoff_date):
    recent = [r["pnl_ntd"] for r in records if r["date"] >= cutoff_date]
    if len(recent) < 3:
        return True, {"recent_trades": len(recent), "recent_pnl": int(round(sum(recent))), "recent_wr": 0.0}
    net_rec = float(np.sum(recent))
    wr_rec = round(sum(1 for x in recent if x > 0) / len(recent) * 100.0, 1)
    return (net_rec > 0) and (wr_rec >= 45.0), {
        "recent_trades": len(recent),
        "recent_pnl": int(round(net_rec)),
        "recent_wr": wr_rec
    }


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    recent_12m_cutoff = (now_tw - timedelta(days=365)).strftime("%Y-%m-%d")

    print(f"⚡ 啟動【超大波動日內雙向策略（1分K）・V1 vs V2 A/B 對照認證】({now_tw.strftime('%Y-%m-%d %H:%M')})...")
    df_1m = load_tx_1m_dataframe()
    if df_1m.empty:
        print("❌ 無法取得台指期 1 分鐘 K 線資料。")
        return

    date_span = f"{df_1m['trade_date'].min()} ~ {df_1m['trade_date'].max()}"
    daily_map = build_daily_atr_and_prev_levels(df_1m)
    print(f"🔎 [診斷] 有效交易日數: {len(daily_map)}")

    base_trades = simulate_ab_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=6.0)
    deg_trades = simulate_ab_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=14.0)
    neigh_runs = [
        simulate_ab_strategies(df_1m, daily_map, param_mult=m, cost_pts=6.0)
        for m in [0.80, 0.90, 1.10, 1.20]
    ]

    catalog = [
        ("VOL_A_V1", "🅰️ V1 舊版 V 轉多"),
        ("VOL_A_V2", "🅰️ V2 W底+連5站VWAP多"),
        ("VOL_B_V1", "🅱️ V1 舊版順勢空"),
        ("VOL_B_V2", "🅱️ V2 假跌破濾網+寬追蹤空")
    ]

    lines = [
        "⚡ <b>【超大波動日內雙向策略・V1 vs V2 A/B 對照報告】</b>",
        f"（區間：{date_span}｜100萬淨值 1.2%風控｜13:40 平倉）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    report_json = {"updated_at": now_tw.strftime("%Y-%m-%d %H:%M"), "date_span": date_span, "strategies": {}}

    for sid, sname in catalog:
        recs = base_trades.get(sid, [])
        if len(recs) < 5:
            lines.append(f"• <b>{sname}</b>：樣本不足（{len(recs)} 筆）")
            continue

        pnls = [x["pnl_ntd"] for x in recs]
        pts_list = [x["pts"] for x in recs]
        deg_pnls = [x["pnl_ntd"] for x in deg_trades.get(sid, [])]
        neigh_tots = [sum(x["pnl_ntd"] for x in r.get(sid, [])) for r in neigh_runs]

        wr = round(sum(1 for x in pnls if x > 0) / len(pnls) * 100.0, 1)
        tot_ntd = int(round(sum(pnls)))
        avg_pts = round(float(np.mean(pts_list)), 1)
        g_win = sum(x for x in pnls if x > 0)
        g_loss = abs(sum(x for x in pnls if x < 0))
        pf = round(g_win / g_loss, 2) if g_loss > 0 else 9.99

        g1_ok, g1_d = gate1_monte_carlo(pnls, max_mdd_limit=150_000.0)
        g2_ok, g2_d = gate2_crisis_stress(recs, max_crisis_loss=120_000.0)
        g3_ok, g3_d = gate3_parameter_plateau(neigh_tots)
        g4_ok, g4_d = gate4_execution_degradation(deg_pnls)
        g5_ok, g5_d = gate5_walk_forward_recent(recs, recent_12m_cutoff)

        gates = [g1_ok, g2_ok, g3_ok, g4_ok, g5_ok]
        pass_cnt = sum(1 for g in gates if g)
        icons = "".join("✅" if g else "❌" for g in gates)
        tier = "🏆 AAA" if pass_cnt == 5 else ("✅ AA" if pass_cnt == 4 else f"⚠️ B({pass_cnt}/5)")

        report_json["strategies"][sid] = {
            "name": sname,
            "trades": len(recs),
            "win_rate": wr,
            "pf": pf,
            "avg_pts": avg_pts,
            "total_ntd": tot_ntd,
            "pass_count": pass_cnt,
            "tier": tier,
            "details": {"mc": g1_d, "crisis": g2_d, "plateau": g3_d, "degrade": g4_d, "recent_12m": g5_d}
        }

        lines.append(
            f"• <b>{sname}</b>\n"
            f"   ├ 實測：<b>{len(recs)} 筆</b>｜勝率 <b>{wr}%</b>｜PF <b>{pf}</b>｜均 <b>{avg_pts:+.1f}點</b>（<b>{tot_ntd:+,}元</b>）\n"
            f"   └ 五關：[{icons}] {tier}｜MDD <b>-{g1_d['p95_mdd']:,}</b>｜劣化PF <b>{g4_d['pf_after_trim']}</b>｜近1年 <b>{g5_d['recent_pnl']:+,}</b>"
        )

    # 雙向組合 A/B 加總對照
    for label, ids in [("V1 舊版組合 (A1+B1)", ["VOL_A_V1", "VOL_B_V1"]), ("V2 優化組合 (A2+B2)", ["VOL_A_V2", "VOL_B_V2"])]:
        c_recs = sorted([r for i in ids for r in base_trades.get(i, [])], key=lambda x: x["date"])
        c_deg = [r["pnl_ntd"] for i in ids for r in deg_trades.get(i, [])]
        if len(c_recs) >= 5:
            c_pnls = [x["pnl_ntd"] for x in c_recs]
            c_wr = round(sum(1 for x in c_pnls if x > 0) / len(c_pnls) * 100.0, 1)
            c_tot = int(round(sum(c_pnls)))
            _, p_g1_d = gate1_monte_carlo(c_pnls, max_mdd_limit=160_000.0)
            _, p_g4_d = gate4_execution_degradation(c_deg)
            lines.append(
                f"━━━━━━━━━━━━━━━━━━\n"
                f"🔥 <b>{label}</b>：{len(c_pnls)}筆｜勝率 <b>{c_wr}%</b>｜淨賺 <b>{c_tot:+,}元</b>｜MDD <b>-{p_g1_d['p95_mdd']:,}</b>｜劣化PF <b>{p_g4_d['pf_after_trim']}</b>"
            )

    os.makedirs(os.path.dirname(CERT_INTRA_REPORT_PATH), exist_ok=True)
    with open(CERT_INTRA_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="超大波動日內雙向策略V1vsV2對照報告")


if __name__ == "__main__":
    main()
