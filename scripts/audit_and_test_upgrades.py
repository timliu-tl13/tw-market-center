import os
import sys
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    get_stock_universe,
    build_stock_dataset,
    calc_stock_trade_pnl,
    calc_risk_metrics,
    send_telegram_text,
    TX_1M_CACHE_PATH
)
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade,
    _summarize_trade_df
)
from quant_upgrades import calc_parkinson_range_pts


def stress_test_tx_0930_breakout_long():
    """第一部分：對剛達標的『09:30 非開低強電子突破多 (1B)』做逐年拆解與參數鄰域穩健度體檢"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return ["⚠️ 找不到台指 1m/5m 快取。"]

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    snap_rows = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 80:
            continue
        op = float(g.iloc[0]["open"])
        g30 = g[g["t5"] <= "09:30"]
        if op <= 0 or g30.empty:
            continue
        p30 = float(g30.iloc[-1]["close"])
        hi30, lo30 = float(g30["max"].max()), float(g30["min"].min())
        pos30 = (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        snap_rows.append({
            "date": str(d),
            "d_high": float(g["max"].max()),
            "d_low": float(g["min"].min()),
            "d_close": float(g.iloc[-1]["close"]),
            "pos30": pos30
        })

    base_df = pd.DataFrame(snap_rows).sort_values("date").reset_index(drop=True)
    highs = base_df["d_high"].to_numpy(dtype=float)
    lows = base_df["d_low"].to_numpy(dtype=float)
    closes = base_df["d_close"].to_numpy(dtype=float)
    park_list = [np.nan]
    for i in range(1, len(base_df)):
        pk = calc_parkinson_range_pts(highs[max(0, i - 5):i], lows[max(0, i - 5):i], closes[max(0, i - 5):i], window=5)
        park_list.append(pk if pk else np.nan)
    base_df["prev_park5_pts"] = park_list

    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH)
    feat_df["date"] = feat_df["date"].astype(str).str.slice(0, 10)
    df = base_df.merge(feat_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    df["prev_park5_pts"] = df["prev_park5_pts"].fillna(df["prev_atr3_pts"])
    all_dates = sorted(df["date"].unique().tolist())

    variants = [
        (
            "原版 1B (電子≥+0.45% & 電金≤20%黑 & 位階≥70%)",
            "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.60) & (pos30 >= 0.70) & (s30_tech_ret >= 0.45) & (s30_core_bk <= 0.20)"
        ),
        (
            "鄰域放寬 (電子≥+0.35% & 電金≤30%黑 & 位階≥65%)",
            "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.65) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.30)"
        ),
        (
            "中庸平衡 (電子≥+0.40% & 電金≤20%黑 & 位階≥65%)",
            "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.65) & (pos30 >= 0.65) & (s30_tech_ret >= 0.40) & (s30_core_bk <= 0.20)"
        ),
    ]

    lines = ["<b>一、台指 09:30「強電子擴散多(1.5R)」鄰域與逐年體檢</b>"]
    for label, expr in variants:
        sub = df[df.eval(expr, engine="python").fillna(False)]
        rows = []
        for _, r in sub.iterrows():
            d = str(r["date"])
            tx_g = tx_day_groups.get(d)
            if tx_g is None:
                continue
            sl = float(np.clip(float(r["prev_park5_pts"]) * 0.55, 70.0, 900.0))
            res = simulate_tx_1m_intraday_trade(tx_g, "09:31", "long", sl_pts=sl, tp_pts=sl * 1.5, exit_time_str="13:30", cost_pts=6.0)
            if res:
                rows.append({"date": d, "year": d[:4], "_r": float(res["net_pts"]) / sl, **res})
        if not rows:
            continue
        tdf = pd.DataFrame(rows)
        s = _summarize_trade_df(tdf, all_dates)
        yr_parts = []
        for yr, g in tdf.groupby("year"):
            if yr >= "2024":
                yr_parts.append(f"{yr}:{len(g)}筆/{g['_r'].sum():+.1f}R")
        lines.append(
            f"• <b>{label}</b>\n"
            f"  ├ 3年：{s['n']}筆｜勝率 <b>{s['wr']}%</b>｜均 {s['avg_pts']:+.1f}點｜R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD -{s['mdd_r']}R\n"
            f"  └ 逐年：{'｜'.join(yr_parts)}"
        )
    return lines


def _simulate_stock_5m_path(post_bars, prev_c, is_long, sl_pct, tp_pct=None, exit_time="13:20", cost_pct=0.30):
    sub = post_bars[post_bars["time"] <= exit_time]
    if len(sub) < 3:
        return None

    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["high"].to_numpy(dtype=float)
    lows = sub["low"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)

    ep = float(opens[0])
    if ep <= 0 or prev_c <= 0:
        return None
    # 排除進場瞬間已近漲跌停鎖死、實盤買不進或空不到的極端標的
    if is_long and ep >= prev_c * 1.090:
        return None
    if (not is_long) and (ep <= prev_c * 0.910 or ep >= prev_c * 1.095):
        return None

    exit_raw = None
    for idx in range(len(opens)):
        op_ret = ((opens[idx] - ep) / ep * 100.0) if is_long else ((ep - opens[idx]) / ep * 100.0)
        if idx > 0 and op_ret <= -sl_pct:
            exit_raw = op_ret
            break
        if idx > 0 and tp_pct is not None and op_ret >= tp_pct:
            exit_raw = op_ret
            break

        worst_ret = ((lows[idx] - ep) / ep * 100.0) if is_long else ((ep - highs[idx]) / ep * 100.0)
        if worst_ret <= -sl_pct:
            exit_raw = -sl_pct
            break

        best_ret = ((highs[idx] - ep) / ep * 100.0) if is_long else ((ep - lows[idx]) / ep * 100.0)
        if tp_pct is not None and best_ret >= tp_pct:
            exit_raw = tp_pct
            break

    if exit_raw is None:
        exit_raw = ((closes[-1] - ep) / ep * 100.0) if is_long else ((ep - closes[-1]) / ep * 100.0)

    return round(float(exit_raw - cost_pct), 3)


def test_tier2_stock_5m_intraday():
    """第二部分：利用剛建好的 59 日全市場 5分K (2,046檔) 實測個股當沖多空新策略（0 API）"""
    files = sorted(glob("data/stock_5m/monthly/*.parquet")) + sorted(glob("data/stock_5m/daily/*.parquet"))
    if not files:
        return ["⚠️ 尚未找到 data/stock_5m 快取檔。"]

    frames = [pd.read_parquet(fp) for fp in files]
    df5 = pd.concat(frames, ignore_index=True)
    # 僅保留 4
