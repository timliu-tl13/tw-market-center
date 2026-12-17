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
    """優先載入本地快取的 5 年 1 分鐘 K 線，若無則透過 FinMind 補抓"""
    df = pd.DataFrame()
    if os.path.exists(PARQUET_1M_PATH):
        try:
            df = pd.read_parquet(PARQUET_1M_PATH)
            print(f"✅ 成功載入本地 5 年台指期 1 分鐘 K 線快取：{len(df):,} 筆")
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

    # 統一欄位命名（相容 max/min 與 high/low）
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
    # 鎖定每個交易日總成交量最大的主力近月合約，避免混入遠月冷門合約造成價格跳空
    if "contract_date" in df.columns:
        vol_by_contract = df.groupby(["trade_date", "contract_date"])["volume"].sum().reset_index()
        main_contracts = (
            vol_by_contract.sort_values(["trade_date", "volume"], ascending=[True, False])
            .drop_duplicates("trade_date")[["trade_date", "contract_date"]]
        )
        df = df.merge(main_contracts, on=["trade_date", "contract_date"], how="inner")
        print(f"🔎 [診斷] 已鎖定每日主力合約，過濾後總筆數: {len(df):,} | 合約範例: {main_contracts['contract_date'].head(3).tolist()}")

    df = df.sort_values("dt").drop_duplicates("dt", keep="last").reset_index(drop=True)
    print(f"🔎 [診斷] 原始欄位: {list(df.columns)}")
    print(f"🔎 [診斷] 時間範圍: {df['dt'].min()} ~ {df['dt'].max()} | 總筆數: {len(df):,}")
    reg_cnt = int(((df["hhmm"] >= 845) & (df["hhmm"] <= 1345)).sum())
    utc_cnt = int(((df["hhmm"] >= 45) & (df["hhmm"] <= 545)).sum())
    print(f"🔎 [診斷] hhmm 0845~1345 筆數: {reg_cnt:,} | 0045~0545 筆數(疑似UTC): {utc_cnt:,}")
    if reg_cnt == 0 and utc_cnt > 0:
        print("🛠️ 偵測到 UTC 時間，自動 +8 小時轉換為台灣時間...")
        df["dt"] = df["dt"] + pd.Timedelta(hours=8)
        df["trade_date"] = df["dt"].dt.strftime("%Y-%m-%d")
        df["hhmm"] = df["dt"].dt.hour * 100 + df["dt"].dt.minute
    print(f"🔎 [診斷] volume 最大值: {df['volume'].max()} | 平均: {df['volume'].mean():.1f}")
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


def simulate_intraday_vol_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=6.0):
    """
    在 1 分鐘 K 線上逐日模擬兩大超大波動日內策略（13:40 前強制全數平倉）：
    - VOL_A: 日內恐慌竭盡 V 轉多（早盤急殺超跌爆量 -> 10:15後止跌站回38.2%與VWAP做多）
    - VOL_B: 波動爆發非對稱順勢空（破前低＋振幅爆量＋壓在VWAP下順勢放空＋緊移動停利）
    """
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT
    trades = {"VOL_A": [], "VOL_B": []}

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
        # 計算盤中即時 VWAP
        pv_cum = (bars["close"] * bars["volume"].clip(lower=1.0)).cumsum()
        v_cum = bars["volume"].clip(lower=1.0).cumsum()
        bars["vwap"] = pv_cum / v_cum

        morn_mask = bars["hhmm"] <= 1015
        if morn_mask.sum() < 15:
            continue

        morn_bars = bars[morn_mask]
        morn_low = float(morn_bars["low"].min())
        morn_high = float(morn_bars["high"].max())
        morn_vol = float(morn_bars["volume"].sum())
        morn_drop_pts = prev_close - morn_low
        morn_vol_ratio = morn_vol / morn_vol_avg

        # ======================================================================
        # 策略 A：日內恐慌竭盡 V 轉多（專吃開低急殺爆量後的暴力 V 轉）
        # ======================================================================
        drop_thresh = atr20 * 1.25 * param_mult
        vol_thresh_a = 1.20 * param_mult
        if morn_drop_pts >= drop_thresh and morn_vol_ratio >= vol_thresh_a:
            rebound_trigger = morn_low + morn_drop_pts * 0.382
            in_pos_a = False
            entry_a = 0.0
            sl_pts_a = 0.0
            best_a = 0.0
            exit_raw_a = None

            after_bars = bars[bars["hhmm"] > 1015]
            for _, b in after_bars.iterrows():
                hhmm = int(b["hhmm"])
                hi, lo, cl, op, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["open"]), float(b["vwap"])

                if not in_pos_a:
                    # 10:15~12:30 之間不再破早盤低點，且收盤站回 38.2% 反彈位與 VWAP 之上
                    if hhmm <= 1230 and lo > morn_low and cl >= rebound_trigger and cl > vwap:
                        in_pos_a = True
                        entry_a = cl
                        raw_sl = (entry_a - morn_low) + atr20 * 0.20
                        sl_pts_a = float(np.clip(raw_sl, 70.0, 260.0))
                else:
                    if hhmm >= 1340:
                        exit_raw_a = cl - entry_a
                        break
                    # 修正後移動停利：獲利達 0.6x ATR20 後鎖利（回吐 0.3x ATR20 即出場）
                    if best_a >= atr20 * 0.60:
                        locked_a = best_a - atr20 * 0.30
                        cur_sl_level = -locked_a
                    else:
                        cur_sl_level = sl_pts_a
                    if (lo - entry_a) <= -cur_sl_level:
                        exit_raw_a = -cur_sl_level
                        break
                    best_a = max(best_a, hi - entry_a)

            if in_pos_a and exit_raw_a is None:
                exit_raw_a = float(bars.iloc[-1]["close"]) - entry_a

            if in_pos_a and exit_raw_a is not None:
                net_pts = exit_raw_a - cost_pts
                lots = max(1, int(risk_budget_ntd // (sl_pts_a * TMF_POINT_VALUE)))
                trades["VOL_A"].append({
                    "date": d_str,
                    "pnl_ntd": net_pts * TMF_POINT_VALUE * lots,
                    "pts": net_pts,
                    "lots": lots
                })

        # ======================================================================
        # 策略 B：Moreira/Muir 波動爆發非對稱順勢空（破前低＋爆量＋壓在VWAP下）
        # ======================================================================
        in_pos_b = False
        entry_b = 0.0
        sl_pts_b = float(np.clip(atr20 * 0.45 * param_mult, 65.0, 220.0))
        best_b = 0.0
        exit_raw_b = None
        running_hi = float(bars.iloc[0]["high"])
        running_lo = float(bars.iloc[0]["low"])
        running_vol = 0.0

        for idx_b, b in bars.iterrows():
            hhmm = int(b["hhmm"])
            hi, lo, cl, vwap = float(b["high"]), float(b["low"]), float(b["close"]), float(b["vwap"])
            running_hi = max(running_hi, hi)
            running_lo = min(running_lo, lo)
            running_vol += float(b["volume"])

            if not in_pos_b:
                if 910 <= hhmm <= 1200:
                    cur_range = running_hi - running_lo
                    # 振幅突破 1.15 倍 ATR20、跌破前日低點、且壓在 VWAP 均價線下
                    if cur_range >= (atr20 * 1.15 * param_mult) and cl < prev_low and cl < vwap and (running_vol / morn_vol_avg) >= 1.15:
                        in_pos_b = True
                        entry_b = cl
            else:
                if hhmm >= 1340:
                    exit_raw_b = entry_b - cl
                    break
                # 緊追蹤移動停利：浮盈超過 0.45x ATR20 後，回吐 0.25x ATR20 即鎖利出場防 V 轉
                if best_b >= atr20 * 0.45:
                    locked = best_b - atr20 * 0.25
                    eff_sl = -locked
                else:
                    eff_sl = sl_pts_b

                if (entry_b - hi) <= -eff_sl:
                    exit_raw_b = -eff_sl
                    break
                best_b = max(best_b, entry_b - lo)

        if in_pos_b and exit_raw_b is None:
            exit_raw_b = entry_b - float(bars.iloc[-1]["close"])

        if in_pos_b and exit_raw_b is not None:
            net_pts = exit_raw_b - cost_pts
            lots = max(1, int(risk_budget_ntd // (sl_pts_b * TMF_POINT_VALUE)))
            trades["VOL_B"].append({
                "date": d_str,
                "pnl_ntd": net_pts * TMF_POINT_VALUE * lots,
                "pts": net_pts,
                "lots": lots
            })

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
    if len(arr) < 10:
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

    print(f"⚡ 啟動【超大波動日內雙向策略（1分K）・回測與五關壓力認證】({now_tw.strftime('%Y-%m-%d %H:%M')})...")
    df_1m = load_tx_1m_dataframe()
    if df_1m.empty:
        print("❌ 無法取得台指期 1 分鐘 K 線資料，請確認 data/tx_1m_5y.parquet 或 FinMind 額度。")
        return

    daily_map = build_daily_atr_and_prev_levels(df_1m)
    print(f"🔎 [診斷] 有效交易日數: {len(daily_map)} | 前 1 筆日資訊: {next(iter(daily_map.items())) if daily_map else '空'}")  # ← 加在這裡

    # 基準組（6點交易成本）
    base_trades = simulate_intraday_vol_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=6.0)
    for k in ["VOL_A", "VOL_B"]:
        print(f"🔎 [{k}] 前 5 筆交易明細: {base_trades.get(k, [])[:5]}")
    # 成本翻倍劣化組（14點交易成本）
    deg_trades = simulate_intraday_vol_strategies(df_1m, daily_map, param_mult=1.0, cost_pts=14.0)
    # 參數高原鄰域組（0.80x, 0.90x, 1.10x, 1.20x）
    neigh_runs = [
        simulate_intraday_vol_strategies(df_1m, daily_map, param_mult=m, cost_pts=6.0)
        for m in [0.80, 0.90, 1.10, 1.20]
    ]

    catalog = [
        ("VOL_A", "🅰️ 日內恐慌竭盡 V 轉多（專吃殺千點爆量反轉）"),
        ("VOL_B", "🅱️ 波動爆發非對稱順勢空（Moreira/Muir 變形）")
    ]

    lines = [
        "⚡ <b>【超大波動日內雙向策略（1分K）・回測與五關壓力認證】</b>",
        "（100萬淨值 1.2%風控｜13:40 收盤前全平倉・零隔夜跳空風險）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    report_json = {"updated_at": now_tw.strftime("%Y-%m-%d %H:%M"), "strategies": {}}
    combined_recs = []
    combined_deg = []

    for sid, sname in catalog:
        recs = base_trades.get(sid, [])
        if len(recs) < 8:
            lines.append(f"• <b>{sname}</b>：樣本不足（{len(recs)} 筆）")
            continue

        combined_recs.extend(recs)
        pnls = [x["pnl_ntd"] for x in recs]
        pts_list = [x["pts"] for x in recs]
        deg_pnls = [x["pnl_ntd"] for x in deg_trades.get(sid, [])]
        combined_deg.extend(deg_pnls)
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
        tier = "🏆 AAA級（可正式上線）" if pass_cnt == 5 else ("✅ AA級（可上線・1.0%風險）" if pass_cnt == 4 else "⚠️ B級（留實驗室調整）")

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
            f"   ├ 5年實測：<b>{len(recs)} 筆</b>｜勝率 <b>{wr}%</b>｜PF <b>{pf}</b>｜均賺 <b>{avg_pts:+.1f}點</b>（累計 {tot_ntd:+,}元）\n"
            f"   ├ 五關認證：[{icons}] <b>{tier}</b>\n"
            f"   └ MC 95%MDD：<b>-{g1_d['p95_mdd']:,}元</b>｜崩盤最差：<b>{g2_d['worst_crisis_pnl']:+,}元</b>｜劣化PF：<b>{g4_d['pf_after_trim']}</b>｜近1年：<b>{g5_d['recent_pnl']:+,}元</b>"
        )

    if combined_recs:
        combined_recs.sort(key=lambda x: x["date"])
        c_pnls = [x["pnl_ntd"] for x in combined_recs]
        c_wr = round(sum(1 for x in c_pnls if x > 0) / len(c_pnls) * 100.0, 1)
        c_tot = int(round(sum(c_pnls)))
        p_g1, p_g1_d = gate1_monte_carlo(c_pnls, max_mdd_limit=160_000.0)
        p_g4, p_g4_d = gate4_execution_degradation(combined_deg)
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"🔥 <b>【日內雙向組合（A+B）加總表現】</b>",
            f"• 總交易：<b>{len(c_pnls)} 筆</b>｜勝率 <b>{c_wr}%</b>｜累計淨賺 <b>{c_tot:+,} 元</b>",
            f"• 5,000次蒙地卡羅 95% MDD：<b>-{p_g1_d['p95_mdd']:,} 元</b>｜成本翻倍拔Top5%後 PF：<b>{p_g4_d['pf_after_trim']}</b>"
        ])

    os.makedirs(os.path.dirname(CERT_INTRA_REPORT_PATH), exist_ok=True)
    with open(CERT_INTRA_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_json, f, ensure_ascii=False, indent=2)

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="超大波動日內雙向策略五關認證報告")


if __name__ == "__main__":
    main()
