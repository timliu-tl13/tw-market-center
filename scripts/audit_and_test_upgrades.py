import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    build_futures_dataset,
    apply_derived_features,
    safe_eval_condition,
    requires_day_open_entry,
    calc_futures_trade_pnl,
    calc_risk_metrics,
    send_telegram_text,
    TX_1M_CACHE_PATH,
    TXO_CACHE_PATH
)
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade,
    _summarize_trade_df
)
from quant_upgrades import calc_parkinson_range_pts


def test_tier1_swing_futures(start_5y, today_str):
    """實測台指波段新策略 1（法人雙作多升級）與 波段新策略 2（初破月線 Call 牆空）"""
    df, _ = build_futures_dataset(start_5y, today_str)
    if df.empty:
        return ["⚠️ 無法建立台指 5 年日線特徵庫。"]

    df = df.sort_values("date").reset_index(drop=True)
    df["above_ma60"] = (df["close"] > df["ma60"]).astype(int)
    df["prev_above_ma20"] = (df["close"].shift(1) > df["ma20"].shift(1)).fillna(False).astype(int)
    all_dates = sorted(df["date"].unique().tolist())

    lines = ["<b>一、台指期波段新策略（5年無偷看・08:45日盤進場）</b>"]

    # 0. 自動調出候補池唯一存活策略「法人雙作多起漲策略」原始公式作為基準線
    history = load_history()
    cand_item = next(
        (x for x in history.get("experiments", []) if "法人雙作多起漲" in str(x.get("name", ""))),
        None
    )
    specs = []
    if cand_item and cand_item.get("pandas_expr"):
        c_hold = int(cand_item.get("hold_days", 3) or 3)
        if c_hold not in (1, 3, 5):
            c_hold = 3
        specs.append((
            f"基準｜候補原版：{cand_item.get('name')} (抱{c_hold}日)",
            str(cand_item["pandas_expr"]),
            cand_item.get("derived_features", []),
            c_hold,
            True
        ))

    # 1. 台指波段新策略 1（做多）：法人雙買 ＋ 季線上洗盤不追高 ＋ TXO Put 支撐
    specs.extend([
        (
            "波段多1A｜外資投信同買＋季線上洗盤 (抱3日)",
            "(foreign_yi > 10) & (trust_yi > 5) & (above_ma60 == 1) & (bias_ma20 >= -2.5) & (bias_ma20 <= 2.0) & (next_day_gap_pct <= 0.8)",
            [],
            3,
            True
        ),
        (
            "波段多1B｜外資投信同買＋季線上＋TXO支撐 (抱5日)",
            "(foreign_yi > 0) & (trust_yi > 0) & (above_ma60 == 1) & (bias_ma20 >= -3.0) & (bias_ma20 <= 2.2) & (txo_pc_bias20 > -2.0) & (next_day_gap_pct <= 0.8)",
            [],
            5,
            True
        ),
        # 2. 台指波段新策略 2（放空）：初破月線 ＋ 外資大賣 ＋ Call 牆壓頂 ＋ 拒追大開低
        (
            "波段空2A｜跌破月線＋外資賣超>100億＋拒追空 (抱3日)",
            "(bias_ma20 < -0.1) & (bias_ma20 >= -3.0) & (foreign_yi < -100) & (next_day_gap_pct > -0.40)",
            [],
            3,
            False
        ),
        (
            "波段空2B｜初破月線＋外資大賣＋Call牆壓頂 (抱3日)",
            "(bias_ma20 < 0.0) & (bias_ma20 >= -3.0) & (foreign_yi < -80) & (dist_call_oi_pct <= 2.2) & (dist_call_oi_pct >= 0.1) & (next_day_gap_pct > -0.40)",
            [],
            3,
            False
        ),
    ])

    for label, expr, derived, hold_d, is_long in specs:
        try:
            work_df, _ = apply_derived_features(df, derived, group_col=None)
            mask = safe_eval_condition(work_df, expr)
            use_day_open = requires_day_open_entry(expr, derived)
            pts_col = f"fwd_{hold_d}d_dayopen_pts" if use_day_open else f"fwd_{hold_d}d_pts"
            sub = work_df[mask].dropna(subset=[pts_col]).sort_values("date").copy()
            if len(sub) < 18:
                lines.append(f"• {label}：樣本偏少 ({len(sub)}筆)")
                continue

            sl_mult = 0.8 if hold_d >= 3 else 0.6
            dyn_sl = (sub["atr3_pts"] * sl_mult).clip(lower=80.0, upper=600.0)
            sub["net_pts"] = calc_futures_trade_pnl(
                sub, hold_d, is_long=is_long, dyn_sl_series=dyn_sl,
                use_intraday=False, use_day_open=use_day_open, use_trailing=True
            )
            daily_pts = sub.set_index("date")["net_pts"]
            mdd, _, pf, sh, pay = calc_risk_metrics(daily_pts, all_dates, hold_days=hold_d)
            wr = round(float((sub["net_pts"] > 0).mean() * 100.0), 1)
            avg_p = round(float(sub["net_pts"].mean()), 1)
            tag = "🔥 達標" if (pf >= 1.30 and sh >= 0.55 and avg_p >= 25.0) else ("🔍 候補" if (pf >= 1.20 and sh >= 0.45) else "❌ 淘汰")
            lines.append(
                f"• <b>{label}</b>｜{tag}\n"
                f"  └ {len(sub)}筆｜勝率 {wr}%｜賺賠 {pay}:1｜均 <b>{avg_p:+.1f}點</b>｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜MDD -{mdd:.0f}點"
            )
        except Exception as e:
            lines.append(f"• {label}：執行略過 ({str(e)[:55]})")

    return lines


def test_tier1_intraday_futures():
    """實測台指當沖新策略 1（09:30 平開強電子突破多）與 當沖新策略 2（週三 10:00 莊家釘住均值回歸）"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return ["⚠️ 找不到本地 1m/5m 快取，跳過日內新策略回測。"]

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    snap_rows = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 80:
            continue
        op = float(g.iloc[0]["open"])
        if op <= 0:
            continue
        d_hi = float(g["max"].max())
        d_lo = float(g["min"].min())
        d_cl = float(g.iloc[-1]["close"])

        g30 = g[g["t5"] <= "09:30"]
        g60 = g[g["t5"] <= "10:00"]
        if g30.empty or g60.empty:
            continue

        p30 = float(g30.iloc[-1]["close"])
        hi30, lo30 = float(g30["max"].max()), float(g30["min"].min())
        pos30 = (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        r30 = (p30 - op) / op * 100.0

        p60 = float(g60.iloc[-1]["close"])
        hi60, lo60 = float(g60["max"].max()), float(g60["min"].min())
        pos60 = (p60 - lo60) / (hi60 - lo60) if hi60 > lo60 else 0.5
        r60 = (p60 - op) / op * 100.0

        snap_rows.append({
            "date": str(d), "open_0845": op, "d_high": d_hi, "d_low": d_lo, "d_close": d_cl,
            "p30": p30, "r30_tx": r30, "pos30": pos30,
            "p60": p60, "r60_tx": r60, "pos60": pos60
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

    # 併入 T-1 日已知之選擇權最大 Call/Put OI 履約價（嚴格 shift(1) 避免同日盤後未來函數）
    if os.path.exists(TXO_CACHE_PATH):
        try:
            txo = pd.read_parquet(TXO_CACHE_PATH).sort_values("date").drop_duplicates("date")
            txo["date"] = txo["date"].astype(str).str.slice(0, 10)
            txo["prev_call_wall"] = pd.to_numeric(txo.get("txo_max_call_oi_strike"), errors="coerce").shift(1)
            txo["prev_put_wall"] = pd.to_numeric(txo.get("txo_max_put_oi_strike"), errors="coerce").shift(1)
            df = df.merge(txo[["date", "prev_call_wall", "prev_put_wall"]], on="date", how="left")
        except Exception:
            df["prev_call_wall"] = np.nan
            df["prev_put_wall"] = np.nan
    else:
        df["prev_call_wall"] = np.nan
        df["prev_put_wall"] = np.nan

    all_dates = sorted(df["date"].unique().tolist())

    def _run_1m(expr, entry_t, exit_t, direction, sl_mult, tp_r):
        sub = df[df.eval(expr, engine="python").fillna(False)]
        rows = []
        for _, r in sub.iterrows():
            tx_g = tx_day_groups.get(str(r["date"]))
            if tx_g is None:
                continue
            sl = float(np.clip(float(r["prev_park5_pts"]) * sl_mult, 70.0, 900.0))
            tp = (sl * tp_r) if tp_r is not None else None
            res = simulate_tx_1m_intraday_trade(tx_g, entry_t, direction, sl_pts=sl, tp_pts=tp, exit_time_str=exit_t, cost_pts=6.0)
            if res:
                rows.append({"date": str(r["date"]), **res})
        return _summarize_trade_df(pd.DataFrame(rows), all_dates) if len(rows) >= 12 else {"n": len(rows)}

    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、台指期日內新策略（3年1m逐棒無偷看・扣6點成本）</b>"
    ]

    intra_tests = [
        # 當沖新策略 1：09:30 非開低之強電子真擴散突破多（與 I5-C 零重疊互補）
        (
            "當沖多1A｜09:30 非開低＋強電子擴散(≥+0.45%)＋裸抱13:30",
            "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.60) & (pos30 >= 0.70) & (s30_tech_ret >= 0.45) & (s30_core_bk <= 0.20)",
            "09:31", "13:30", "long", 0.55, None
        ),
        (
            "當沖多1B｜09:30 非開低＋強電子擴散＋1.5R箱型停利",
            "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.60) & (pos30 >= 0.70) & (s30_tech_ret >= 0.45) & (s30_core_bk <= 0.20)",
            "09:31", "13:30", "long", 0.55, 1.5
        ),
        # 當沖新策略 2：週三週選結算 10:00 莊家釘住均值回歸
        (
            "週三結算2A｜10:00 急殺過度(<-0.35%) 逆勢回歸做多 (13:15平)",
            "(weekday == 2) & (r60_tx <= -0.35) & (pos60 <= 0.35)",
            "10:01", "13:15", "long", 0.50, 1.2
        ),
        (
            "週三結算2B｜10:00 急拉過度(>+0.35%) 逆勢回歸放空 (13:15平)",
            "(weekday == 2) & (r60_tx >= 0.35) & (pos60 >= 0.65)",
            "10:01", "13:15", "short", 0.50, 1.2
        ),
    ]

    for title, expr, ent, ext, dirc, sm, tpr in intra_tests:
        s = _run_1m(expr, ent, ext, dirc, sm, tpr)
        if not s or s.get("n", 0) < 12 or "pf_r" not in s:
            lines.append(f"• {title}：觸發樣本不足 ({s.get('n', 0)}筆)")
            continue
        tag = "🔥 達標" if (s["pf_r"] >= 1.35 and s["sh_r"] >= 0.60) else ("🔍 候補" if s["pf_r"] >= 1.18 else "❌ 淘汰")
        lines.append(
            f"• <b>{title}</b>｜{tag}\n"
            f"  └ {s['n']}筆｜勝率 <b>{s['wr']}%</b>｜均 {s['avg_pts']:+.1f}點｜R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD -{s['mdd_r']}R"
        )

    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    part1 = test_tier1_swing_futures(start_5y, today_str)
    part2 = test_tier1_intraday_futures()

    msg = "\n".join([
        f"🧪 <b>【第一梯隊：4大台指新策略無偷看實測報告】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
        *part1,
        *part2
    ])
    print(msg)
    send_telegram_text(msg, label="第一梯隊台指新策略實測")


if __name__ == "__main__":
    main()
