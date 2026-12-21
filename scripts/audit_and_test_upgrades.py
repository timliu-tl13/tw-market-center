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

STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
REV_5Y_PATH = "data/monthly_revenue_5y.parquet"


def stress_test_tx_i6_candidate():
    """壓力測試 09:30 非開低強電子擴散順勢多 (I6 候選)：參數鄰域擴樣本 ＋ 2024~2026 逐年拆解"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return ["⚠️ 找不到台指 1m/5m 快取，跳過 I6 壓力測試。"]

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
            "pos30": pos30,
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
    df["weekday"] = pd.to_datetime(df["date"]).dt.weekday
    all_dates = sorted(df["date"].unique().tolist())

    i2b_dates = set(
        df[df.eval("(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (weekday != 2)", engine="python").fillna(False)]["date"].tolist()
    )

    lines = ["<b>一、台指黑馬「09:30 非開低強電子多(1.5R)」擴樣本與跨年壓測</b>"]
    variants = [
        ("I6-嚴格版 (電子≥+0.45% & 翻黑≤20% & 位階≥70%)", "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.60) & (pos30 >= 0.70) & (s30_tech_ret >= 0.45) & (s30_core_bk <= 0.20)"),
        ("I6-中度放寬 (電子≥+0.35% & 翻黑≤25% & 位階≥65%)", "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.80) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.25)"),
        ("I6-寬鬆擴樣 (電子≥+0.30% & 翻黑≤30% & 位階≥60%)", "(tx_gap_pct > -0.25) & (tx_gap_pct <= 1.00) & (pos30 >= 0.60) & (s30_tech_ret >= 0.30) & (s30_core_bk <= 0.30)"),
    ]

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
        overlap_cnt = len(set(tdf["date"].tolist()) & i2b_dates)
        yr_parts = []
        for yr in ("2024", "2025", "2026"):
            g = tdf[tdf["year"] == yr]
            if not g.empty:
                yr_parts.append(f"{yr}: {len(g)}筆/{g['_r'].sum():+.1f}R")
        lines.append(
            f"• <b>{label}</b>\n"
            f"  ├ 3年 <b>{s['n']}筆</b>｜勝率 <b>{s['wr']}%</b>｜均 {s['avg_pts']:+.1f}點｜R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD -{s['mdd_r']}R\n"
            f"  └ 逐年：{'｜'.join(yr_parts)}（與 I2b 同日重疊 {overlap_cnt} 日）"
        )
    return lines


def test_tier2_stock_swing_short(start_5y, today_str):
    """第二梯隊：個股 5 年日 K 波段空（高檔過熱後初破均線＋法人同步棄守，扣 0.35% 成本假設）"""
    universe = get_stock_universe()
    sdf = build_stock_dataset(universe, start_5y, today_str)
    if sdf.empty:
        return ["━━━━━━━━━━━━━━━━━━", "⚠️ 無法載入個股 5 年日 K 快取。"]

    sdf = sdf.sort_values(["code", "date"]).reset_index(drop=True)
    sdf["max_bias20_15d"] = sdf.groupby("code")["bias_ma20"].transform(lambda s: s.shift(1).rolling(15, min_periods=5).max())
    sdf["prev_bias20"] = sdf.groupby("code")["bias_ma20"].shift(1)
    all_dates = sorted(sdf["date"].unique().tolist())

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、第二梯隊：個股波段空（5年無偷看・扣0.35%融券稅費）</b>"
    ]
    specs = [
        (
            "個股波段空A｜前高過熱(>10%)＋初破月線＋法人同賣 (抱5日)",
            "(max_bias20_15d >= 10.0) & (prev_bias20 >= -0.5) & (bias_ma20 < 0.0) & (bias_ma20 >= -6.0) & (foreign_3d_lots < 0) & (trust_3d_lots <= 0) & (next_gap_pct > -2.5)",
            5
        ),
        (
            "個股波段空B｜高檔爆量長黑破5日線＋外資投信賣 (抱3日)",
            "(bias_ma20 >= 4.0) & (bias_ma5 < -0.5) & (body_pct <= -2.5) & (vr5 >= 1.4) & (foreign_lots < 0) & (trust_lots <= 0) & (next_gap_pct > -2.5)",
            3
        ),
    ]
    for label, expr, hold_d in specs:
        mask = sdf.eval(expr, engine="python").fillna(False).astype(bool)
        sub = sdf[mask].dropna(subset=[f"fwd_{hold_d}d_oc"]).sort_values(["date", "code"]).copy()
        if len(sub) < 25:
            lines.append(f"• {label}：樣本不足 ({len(sub)}筆)")
            continue
        sub["net_ret"] = calc_stock_trade_pnl(sub, hold_d, direction="short", cost_pct=0.35, use_dynamic_atr=True, use_trailing=True)
        daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(hold_d)
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_dates, hold_days=hold_d)
        wr = round(float((sub["net_ret"] > 0).mean() * 100.0), 1)
        avg_r = round(float(sub["net_ret"].mean()), 2)
        tag = "🔥 達標" if (pf >= 1.25 and sh >= 0.50) else ("🔍 觀察" if pf >= 1.12 else "❌ 淘汰")
        lines.append(
            f"• <b>{label}</b>｜{tag}\n"
            f"  └ {len(sub)}筆({sub['date'].nunique()}日)｜勝率 {wr}%｜賺賠 {pay}:1｜均 <b>{avg_r:+.2f}%</b>｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜MDD -{mdd:.1f}%"
        )
    return lines


def _build_zero_lookahead_high_rev_set(min_date_str):
    """從 monthly_revenue_5y.parquet 建立『無偷看高成長營收股 (YoY>=30%)』查詢表（嚴格次月11日起才生效）"""
    if not os.path.exists(REV_5Y_PATH):
        return None
    try:
        rdf = pd.read_parquet(REV_5Y_PATH)
        c_col = "stock_id" if "stock_id" in rdf.columns else ("code" if "code" in rdf.columns else None)
        if not c_col or "revenue" not in rdf.columns:
            return None
        rdf["code"] = rdf[c_col].astype(str).str.strip()
        rdf["revenue"] = pd.to_numeric(rdf["revenue"], errors="coerce")

        if {"revenue_year", "revenue_month"}.issubset(set(rdf.columns)):
            rdf["ry"] = pd.to_numeric(rdf["revenue_year"], errors="coerce").astype("Int64")
            rdf["rm"] = pd.to_numeric(rdf["revenue_month"], errors="coerce").astype("Int64")
        elif "date" in rdf.columns:
            dt = pd.to_datetime(rdf["date"], errors="coerce") - pd.DateOffset(months=1)
            rdf["ry"] = dt.dt.year
            rdf["rm"] = dt.dt.month
        else:
            return None

        rdf = rdf.dropna(subset=["ry", "rm", "revenue"]).sort_values(["code", "ry", "rm"]).drop_duplicates(["code", "ry", "rm"], keep="last")
        prev_yr = rdf[["code", "ry", "rm", "revenue"]].copy()
        prev_yr["ry"] = prev_yr["ry"] + 1
        prev_yr = prev_yr.rename(columns={"revenue": "rev_prev_y"})
        rdf = rdf.merge(prev_yr, on=["code", "ry", "rm"], how="left")
        rdf["yoy"] = (rdf["revenue"] - rdf["rev_prev_y"]) / rdf["rev_prev_y"].replace(0, np.nan) * 100.0

        # 營收於次月 10 日截止公告 -> 嚴格設定自「次月 11 日」至「隔月 10 日」為已知有效視窗
        eff_start = []
        eff_end = []
        for ry, rm in zip(rdf["ry"].astype(int), rdf["rm"].astype(int)):
            ny, nm = (ry + 1, 1) if rm == 12 else (ry, rm + 1)
            n2y, n2m = (ny + 1, 1) if nm == 12 else (ny, nm + 1)
            eff_start.append(f"{ny:04d}-{nm:02d}-11")
            eff_end.append(f"{n2y:04d}-{n2m:02d}-10")
        rdf["eff_start"] = eff_start
        rdf["eff_end"] = eff_end
        hot = rdf[(rdf["yoy"] >= 30.0) & (rdf["eff_end"] >= min_date_str)][["code", "eff_start", "eff_end", "yoy"]].copy()
        return hot if not hot.empty else None
    except Exception as e:
        print(f"⚠️ 讀取 5 年營收快取略過：{e}")
        return None


def test_tier2_stock_5m_intraday():
    """第二梯隊：使用新建立之 59 日 × 2,046 檔全市場 5 分 K 逐棒回測個股當沖多 & 隔日沖爆量破 VWAP 閃電空"""
    files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet"))) + sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    if not files:
        return ["━━━━━━━━━━━━━━━━━━", "⚠️ 尚未找到 data/stock_5m 快取檔。"]

    frames = [pd.read_parquet(fp) for fp in files]
    df = pd.concat(frames, ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    # 聚焦一般 4 碼上市櫃普通股（排除 ETF 與金融股，對齊現股當沖證交稅減半 0.15% 標的）
    df = df[(df["code"].str.len() == 4) & df["code"].str.isdigit() & (~df["code"].str.startswith(("00", "28", "58", "60")))].copy()
    df = df.drop_duplicates(subset=["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)

    all_dates = sorted(df["date"].unique().tolist())
    if len(all_dates) < 15:
        return ["━━━━━━━━━━━━━━━━━━", f"⚠️ 全市場 5 分 K 天數不足 ({len(all_dates)}日)。"]

    # 1. 向量化計算每日 T-1 基準（零未來函數）
    daily = df.groupby(["code", "date"], as_index=False).agg(
        d_open=("open", "first"), d_close=("close", "last"), d_vol=("volume", "sum")
    ).sort_values(["code", "date"]).reset_index(drop=True)
    daily["prev_c"] = daily.groupby("code")["d_close"].shift(1)
    daily["prev2_c"] = daily.groupby("code")["d_close"].shift(2)
    daily["prev_vol"] = daily.groupby("code")["d_vol"].shift(1)
    daily["vol_ma5"] = daily.groupby("code")["d_vol"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
    daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]
    # 過濾前一日成交金額 ≥ 8,000 萬台幣之具流動性個股，避免冷門股滑價失真
    liquid_daily = daily[(daily["prev_c"] >= 15.0) & (daily["prev_amt"] >= 8e7) & (daily["prev_vol"] > 0)].copy()

    # 2. 向量化計算早盤 09:10 (time <= 09:05) 與 09:15 (time <= 09:10) 盤中 VWAP 與高低點快照
    df["tp_v"] = ((df["high"].astype(float) + df["low"].astype(float) + df["close"].astype(float)) / 3.0) * df["volume"].astype(float)

    s10 = df[df["time"] <= "09:05"].groupby(["code", "date"], as_index=False).agg(
        op0900=("open", "first"), hi10=("high", "max"), lo10=("low", "min"),
        cl10=("close", "last"), vol10=("volume", "sum"), pv10=("tp_v", "sum")
    )
    s10["vwap10"] = s10["pv10"] / s10["vol10"].replace(0, np.nan)

    s15 = df[df["time"] <= "09:10"].groupby(["code", "date"], as_index=False).agg(
        op0900=("open", "first"), hi15=("high", "max"), lo15=("low", "min"),
        cl15=("close", "last"), vol15=("volume", "sum"), pv15=("tp_v", "sum")
    )
    s15["vwap15"] = s15["pv15"] / s15["vol15"].replace(0, np.nan)

    m10 = liquid_daily.merge(s10, on=["code", "date"], how="inner")
    m10["gap_pct"] = (m10["op0900"] - m10["prev_c"]) / m10["prev_c"] * 100.0
    m10["vol10_share"] = m10["vol10"] / m10["prev_vol"]

    m15 = liquid_daily.merge(s15, on=["code", "date"], how="inner")
    m15["gap_pct"] = (m15["op0900"] - m15["prev_c"]) / m15["prev_c"] * 100.0
    m15["vol15_ratio5"] = m15["vol15"] / m15["vol_ma5"].replace(0, np.nan)
    m15["pos15"] = np.where(m15["hi15"] > m15["lo15"], (m15["cl15"] - m15["lo15"]) / (m15["hi15"] - m15["lo15"]), 0.5)

    # 併入無偷看高成長營收標記 (YoY >= 30%)
    hot_rev = _build_zero_lookahead_high_rev_set(all_dates[0])
    if hot_rev is not None:
        m15_rev = m15.merge(hot_rev, on="code", how="inner")
        m15_rev = m15_rev[(m15_rev["date"] >= m15_rev["eff_start"]) & (m15_rev["date"] <= m15_rev["eff_end"])]
        rev_keys = set(zip(m15_rev["code"], m15_rev["date"]))
        m15["has_hot_rev"] = [1 if (c, d) in rev_keys else 0 for c, d in zip(m15["code"], m15["date"])]
    else:
        m15["has_hot_rev"] = 0

    def _simulate_stock_5m(cand_df, entry_t, exit_t, direction, rank_col, tp_pct=None, cost_pct=0.30):
        if cand_df.empty:
            return None
        # 每日按爆量強度只取前 3 檔，貼合實盤當沖集中度
        picked = cand_df.sort_values(["date", rank_col], ascending=[True, False]).groupby("date").head(3).copy()
        picked["cd_key"] = picked["code"] + "_" + picked["date"]
        key_set = set(picked["cd_key"].tolist())

        sub_5m = df[(df["date"].isin(picked["date"].unique())) & (df["code"].isin(picked["code"].unique()))].copy()
        sub_5m["cd_key"] = sub_5m["code"] + "_" + sub_5m["date"]
        sub_5m = sub_5m[sub_5m["cd_key"].isin(key_set) & (sub_5m["time"] >= entry_t) & (sub_5m["time"] <= exit_t)]
        bar_groups = {k: g for k, g in sub_5m.groupby("cd_key", sort=False)}

        trade_rows = []
        is_long = (direction == "long")
        for _, r in picked.iterrows():
            bars = bar_groups.get(r["cd_key"])
            if bars is None or len(bars) < 3 or str(bars.iloc[0]["time"]) != entry_t:
                continue
            entry_p = float(bars.iloc[0]["open"])
            prev_c = float(r["prev_c"])
            if entry_p <= 0 or entry_p >= prev_c * 1.090 or entry_p <= prev_c * 0.910:
                continue

            if is_long:
                sl_p = max(entry_p * 0.965, min(float(r["vwap15"]) * 0.992, entry_p * 0.985))
                tp_p = entry_p * (1.0 + tp_pct / 100.0) if tp_pct else None
            else:
                sl_p = min(entry_p * 1.045, max(float(r["hi10"]) * 1.008, entry_p * 1.015))
                tp_p = entry_p * (1.0 - tp_pct / 100.0) if tp_pct else None
            lu_p = prev_c * 1.098

            hi_arr = bars["high"].to_numpy(dtype=float)
            lo_arr = bars["low"].to_numpy(dtype=float)
            cl_arr = bars["close"].to_numpy(dtype=float)

            raw_ret = None
            for idx in range(len(cl_arr)):
                if is_long:
                    if lo_arr[idx] <= sl_p:
                        raw_ret = (sl_p - entry_p) / entry_p * 100.0
                        break
                    if tp_p and hi_arr[idx] >= tp_p:
                        raw_ret = tp_pct
                        break
                else:
                    if hi_arr[idx] >= lu_p:
                        # 放空觸及漲停鎖死懲罰額外 0.5% 隔日滑價風險
                        raw_ret = -((lu_p - entry_p) / entry_p * 100.0 + 0.50)
                        break
                    if hi_arr[idx] >= sl_p:
                        raw_ret = -((sl_p - entry_p) / entry_p * 100.0)
                        break
                    if tp_p and lo_arr[idx] <= tp_p:
                        raw_ret = tp_pct
                        break

            if raw_ret is None:
                exit_p = float(cl_arr[-1])
                raw_ret = ((exit_p - entry_p) / entry_p * 100.0) if is_long else ((entry_p - exit_p) / entry_p * 100.0)

            trade_rows.append({"date": str(r["date"]), "code": str(r["code"]), "net_ret": raw_ret - cost_pct})

        if len(trade_rows) < 12:
            return {"n": len(trade_rows)}

        tdf = pd.DataFrame(trade_rows)
        daily_port = tdf.groupby("date")["net_ret"].mean().sort_index()
        mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_dates, hold_days=1)
        return {
            "n": len(tdf),
            "days": int(tdf["date"].nunique()),
            "wr": round(float((tdf["net_ret"] > 0).mean() * 100.0), 1),
            "avg": round(float(tdf["net_ret"].mean()), 2),
            "pf": pf,
            "sh": sh,
            "pay": pay,
            "tot": round(float(daily_port.sum()), 1),
            "mdd": round(mdd, 1),
        }

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        f"<b>三、第二梯隊：全市場個股 5分K 當沖實測</b>（{all_dates[0]}~{all_dates[-1]} 共 {len(all_dates)} 日｜扣0.30%稅費滑價｜每日取前3強）"
    ]

    # 測試 A：個股當沖空（前日大漲 ≥5.5% ➔ 開高 +1%~+6.5% ➔ 09:10 爆昨日全天 ≥15% 巨量且破 VWAP 收黑）
    c_short = m10[
        (m10["prev_ret"] >= 5.5)
        & (m10["gap_pct"] >= 1.0) & (m10["gap_pct"] <= 6.5)
        & (m10["vol10_share"] >= 0.15)
        & (m10["cl10"] < m10["vwap10"])
        & (m10["cl10"] < m10["op0900"])
    ]
    # 測試 B：個股當沖多（前日收紅 1.5%~7.5% ➔ 開高 0.5%~4.0% ➔ 09:15 爆量站穩 VWAP 且收早盤高檔 ≥80%）
    c_long_orb = m15[
        (m15["prev_ret"] >= 1.5) & (m15["prev_ret"] <= 7.5)
        & (m15["gap_pct"] >= 0.5) & (m15["gap_pct"] <= 4.0)
        & (m15["vol15_ratio5"] >= 0.18)
        & (m15["cl15"] > m15["vwap15"] * 1.002)
        & (m15["pos15"] >= 0.80)
    ]
    c_long_rev = c_long_orb[c_long_orb["has_hot_rev"] == 1]

    cases = [
        ("隔日沖閃電空2A｜09:10 爆巨量破VWAP ➔ 10:30早盤快閃補", c_short, "09:10", "10:30", "short", "vol10_share", 3.5),
        ("隔日沖閃電空2B｜09:10 爆巨量破VWAP ➔ 13:20尾盤平倉", c_short, "09:10", "13:20", "short", "vol10_share", None),
        ("強勢突破當沖多1A｜09:15 帶量守VWAP創高 ➔ 13:20尾盤平", c_long_orb, "09:15", "13:20", "long", "vol15_ratio5", None),
        ("營收高成長突破多1B｜YoY≥30%＋09:15守VWAP創高 ➔ 13:20平", c_long_rev, "09:15", "13:20", "long", "vol15_ratio5", None),
    ]

    for title, cdf, ent, ext, dirc, rcol, tp_v in cases:
        s = _simulate_stock_5m(cdf, ent, ext, dirc, rcol, tp_pct=tp_v, cost_pct=0.30)
        if not s or s.get("n", 0) < 12 or "pf" not in s:
            lines.append(f"• {title}：樣本不足 ({s.get('n', 0) if s else 0}筆)")
            continue
        tag = "🔥 潛力" if (s["pf"] >= 1.25 and s["avg"] >= 0.25) else ("🔍 觀察" if s["pf"] >= 1.10 else "❌ 淘汰")
        lines.append(
            f"• <b>{title}</b>｜{tag}\n"
            f"  └ {s['n']}筆({s['days']}日)｜勝率 <b>{s['wr']}%</b>｜均 <b>{s['avg']:+.2f}%</b>｜PF <b>{s['pf']}</b>｜夏普 <b>{s['sh']}</b>｜累計 {s['tot']:+.1f}%｜MDD -{s['mdd']:.1f}%"
        )

    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    p1 = stress_test_tx_i6_candidate()
    p2 = test_tier2_stock_swing_short(start_5y, today_str)
    p3 = test_tier2_stock_5m_intraday()

    msg = "\n".join([
        f"🔬 <b>【I6擴樣壓測 ＋ 第二梯隊個股(波段空/5m當沖)實測報告】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
        *p1,
        *p2,
        *p3
    ])
    print(msg)
    send_telegram_text(msg, label="第二梯隊個股5m與I6壓測報告")


if __name__ == "__main__":
    main()
