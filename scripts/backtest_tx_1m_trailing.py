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
    calc_risk_metrics,
    send_telegram_text,
    TX_1M_CACHE_PATH
)


def parse_1m_parquet(path):
    """自動兼容各種 Parquet 時間欄位命名（date/time合併、datetime、index 或獨立欄位）"""
    m_df = pd.read_parquet(path)
    if m_df.index.name in ["date", "datetime", "time", "ts"] or isinstance(m_df.index, pd.DatetimeIndex):
        m_df = m_df.reset_index()

    cols_lower = {c.lower(): c for c in m_df.columns}

    if "time" in cols_lower and "date" in cols_lower:
        d_col = cols_lower["date"]
        t_col = cols_lower["time"]
        m_df["date_only"] = m_df[d_col].astype(str).str.slice(0, 10)
        m_df["t_str"] = m_df[t_col].astype(str).str.slice(0, 5)
    else:
        # 尋找合併時間戳欄位（如 date = '2026-12-15 08:45:00' 或 datetime / timestamp）
        dt_col = None
        for cand in ["datetime", "date", "timestamp", "ts"]:
            if cand in cols_lower:
                dt_col = cols_lower[cand]
                break
        if dt_col is None:
            dt_col = m_df.columns[0]

        dt_series = pd.to_datetime(m_df[dt_col], errors="coerce")
        if dt_series.notna().sum() > len(m_df) * 0.5:
            m_df["date_only"] = dt_series.dt.strftime("%Y-%m-%d")
            m_df["t_str"] = dt_series.dt.strftime("%H:%M")
        else:
            raw_s = m_df[dt_col].astype(str)
            m_df["date_only"] = raw_s.str.slice(0, 10)
            m_df["t_str"] = raw_s.str.slice(11, 16)

    for col in ["open", "max", "min", "close"]:
        c_actual = cols_lower.get(col, col)
        if c_actual in m_df.columns:
            m_df[col] = m_df[c_actual].apply(sfloat)
        elif col == "max" and "high" in cols_lower:
            m_df["max"] = m_df[cols_lower["high"]].apply(sfloat)
        elif col == "min" and "low" in cols_lower:
            m_df["min"] = m_df[cols_lower["low"]].apply(sfloat)

    m_df = m_df.dropna(subset=["date_only", "t_str", "open", "max", "min", "close"]).copy()
    m_df = m_df[m_df["close"] > 0].copy()
    return m_df


def load_tx_1m_and_daily(start_date, end_date):
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到台指期 1 分 K 快取檔：{TX_1M_CACHE_PATH}")

    m_df = parse_1m_parquet(TX_1M_CACHE_PATH)

    # 僅取日盤 08:45 ~ 13:45
    day_m = m_df[(m_df["t_str"] >= "08:45") & (m_df["t_str"] <= "13:45")].copy()
    day_m = day_m.sort_values(["date_only", "t_str"]).reset_index(drop=True)

    daily = day_m.groupby("date_only").agg(
        open=("open", "first"),
        max=("max", "max"),
        min=("min", "min"),
        close=("close", "last")
    ).reset_index().rename(columns={"date_only": "date"}).sort_values("date").reset_index(drop=True)

    # 計算近 3 日真實波幅 ATR_3（嚴格使用前 3 日已收盤數據，絕無未來函數）
    prev_c = daily["close"].shift(1)
    tr1 = daily["max"] - daily["min"]
    tr2 = (daily["max"] - prev_c).abs()
    tr3 = (daily["min"] - prev_c).abs()
    daily["tr"] = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    daily["atr_3"] = daily["tr"].rolling(3).mean().shift(1).fillna(250.0)

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        daily = daily.merge(taiex[["date", "idx_c"]], on="date", how="left")
        daily["basis_pct"] = (daily["close"] - daily["idx_c"]) / daily["idx_c"] * 100.0
    else:
        daily["basis_pct"] = 0.0

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tot_s = inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi")
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        daily = daily.merge(tot_s, on="date", how="left").merge(f_s, on="date", how="left")
    else:
        daily["inst_total_yi"] = 0.0
        daily["foreign_yi"] = 0.0

    daily["inst_total_yi"] = daily["inst_total_yi"].fillna(0.0)
    daily["foreign_yi"] = daily["foreign_yi"].fillna(0.0)
    daily["foreign_3d_yi"] = daily["foreign_yi"].rolling(3).sum()
    daily["ma5"] = daily["close"].rolling(5).mean()
    daily["ma20"] = daily["close"].rolling(20).mean()
    daily["bias_ma5"] = (daily["close"] - daily["ma5"]) / daily["ma5"] * 100.0
    daily["bias_ma20"] = (daily["close"] - daily["ma20"]) / daily["ma20"] * 100.0

    bars_by_date = {d: grp.to_dict("records") for d, grp in day_m.groupby("date_only")}
    return daily, bars_by_date


def simulate_short_trade_1m(
    dates_seq,
    bars_by_date,
    hard_stop_pts,
    be_trigger_pts=None,
    be_lock_pts=15.0,
    trail_trigger_pts=None,
    trail_giveback_pts=None,
    cost_pts=6.0
):
    entry_price = None
    best_profit = 0.0
    current_stop_loss_pts = hard_stop_pts
    trail_active = False

    for d_idx, d_str in enumerate(dates_seq):
        bars = bars_by_date.get(d_str, [])
        if not bars:
            continue

        for bar in bars:
            if entry_price is None:
                entry_price = bar["open"]
                continue

            # 檢查隔夜跳空開盤是否已直接跳穿停損線（模擬真實跳空滑價）
            open_unreal = entry_price - bar["open"]
            if open_unreal <= -current_stop_loss_pts:
                return round(open_unreal - cost_pts, 1)

            worst_unreal = entry_price - bar["max"]
            best_unreal = entry_price - bar["min"]

            if worst_unreal <= -current_stop_loss_pts:
                return round(-current_stop_loss_pts - cost_pts, 1)

            if best_unreal > best_profit:
                best_profit = best_unreal

            if be_trigger_pts is not None and best_profit >= be_trigger_pts:
                current_stop_loss_pts = min(current_stop_loss_pts, -be_lock_pts)

            if trail_trigger_pts is not None and trail_giveback_pts is not None:
                if best_profit >= trail_trigger_pts:
                    trail_active = True
                if trail_active:
                    locked_profit = best_profit - trail_giveback_pts
                    current_stop_loss_pts = min(current_stop_loss_pts, -locked_profit)

        if d_idx == len(dates_seq) - 1 and entry_price is not None:
            close_p = bars[-1]["close"]
            return round((entry_price - close_p) - cost_pts, 1)

    return 0.0


def evaluate_config_list(trades_list, bars_by_date, all_dates, configs):
    results = []
    for cfg in configs:
        pnls = []
        dates_used = []
        for tr in trades_list:
            d_seq = tr["dates"]
            atr3 = tr["atr_3"]

            if cfg.get("is_atr"):
                hs = float(np.clip(atr3 * cfg["sl_mult"], cfg["sl_min"], cfg["sl_max"]))
                be_t = atr3 * cfg["be_mult"] if cfg.get("be_mult") else None
                tr_t = atr3 * cfg["trig_mult"] if cfg.get("trig_mult") else None
                tr_b = atr3 * cfg["back_mult"] if cfg.get("back_mult") else None
            else:
                hs = cfg["hard_stop"]
                be_t = cfg.get("be_trig")
                tr_t = cfg.get("trail_trig")
                tr_b = cfg.get("trail_back")

            pnl = simulate_short_trade_1m(
                d_seq,
                bars_by_date,
                hard_stop_pts=hs,
                be_trigger_pts=be_t,
                be_lock_pts=cfg.get("be_lock", 15.0),
                trail_trigger_pts=tr_t,
                trail_giveback_pts=tr_b,
                cost_pts=6.0
            )
            pnls.append(pnl)
            dates_used.append(d_seq[0])

        s = pd.Series(pnls, index=dates_used)
        mdd, worst, pf, sharpe, payoff = calc_risk_metrics(s, all_dates)
        wr = round(float((s > 0).mean() * 100), 1) if len(s) > 0 else 0.0
        avg_p = round(float(s.mean()), 1) if len(s) > 0 else 0.0
        tot_p = int(round(float(s.sum()), 0)) if len(s) > 0 else 0
        results.append({
            "label": cfg["label"],
            "cnt": len(s),
            "wr": wr,
            "payoff": payoff,
            "avg_pts": avg_p,
            "tot_pts": tot_p,
            "pf": pf,
            "sharpe": sharpe,
            "mdd": int(round(mdd, 0)),
            "worst": int(round(worst, 0))
        })
    return results


def run_1m_trailing_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print("📥 載入台指期 5 年 1 分 K 與近 3 日 ATR 波動資料進行實測...")
    daily, bars_by_date = load_tx_1m_and_daily(start_str, end_str)
    all_dates = daily["date"].tolist()

    # 策略 ⑦：三大法人賣超>100億＋正價差>0.15% 日內空
    s7_trades = []
    for i in range(3, len(daily) - 1):
        row = daily.iloc[i]
        if row["inst_total_yi"] < -100.0 and row["basis_pct"] > 0.15:
            s7_trades.append({
                "dates": [daily.iloc[i + 1]["date"]],
                "atr_3": float(row["atr_3"])
            })
