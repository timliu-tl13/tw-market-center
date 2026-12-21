import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    load_history,
    get_stock_universe,
    build_stock_dataset,
    build_futures_dataset,
    calc_stock_trade_pnl,
    calc_futures_trade_pnl,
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
from quant_upgrades import (
    calc_hurst_exponent,
    calc_parkinson_range_pts,
    evaluate_bounded_risk_gate,
    deduplicate_literature,
    build_antipattern_memory
)


def audit_legacy_live_strategies(today_str, start_5y):
    """對現有日線實盤策略 S3/S4/S5/S7/S8 執行完全同源、無未來函數的 5 年總體檢"""
    universe = get_stock_universe()
    stock_df = build_stock_dataset(universe, start_5y, today_str)
    futures_df, _ = build_futures_dataset(start_5y, today_str)

    results = []
    if not stock_df.empty:
        dt_s = pd.to_datetime(stock_df["date"])
        stock_df["month"] = dt_s.dt.month
        stock_df["day"] = dt_s.dt.day
        all_s_dates = sorted(stock_df["date"].unique().tolist())

        s_specs = [
            (
                "S3 Wave_Long v3.0 (5日)",
                "(trust_3d_lots > 50) & (bias_ma20 >= 0) & (bias_ma20 <= 15) & (atr10_pct <= 6.0) & (((vol_contraction_3d <= 0.85) & (vr1 >= 1.6) & (ret_1d >= 1.5) & (ret_1d <= 7.5)) | ((prev_limit_up == 1) & (upper_shadow_ratio <= 0.25) & (ret_1d > 0) & (ret_1d <= 6.5)))",
                5, "long"
            ),
            (
                "S4 除權息土洋雙買 (5日)",
                "(month >= 3) & (month <= 6) & (foreign_3d_lots > 100) & (trust_3d_lots > 50) & (vol_contraction_3d <= 0.90) & (bias_ma20 > 0) & (bias_ma60 > 0)",
                5, "long"
            ),
            (
                "S5 營收前法人潛伏 (5日)",
                "(day >= 1) & (day <= 8) & (foreign_3d_lots > 100) & (trust_3d_lots > 30) & (vol_contraction_3d <= 0.85) & (bias_ma60 > 0)",
                5, "long"
            ),
        ]
        for label, expr, hold_d, direction in s_specs:
            mask = stock_df.eval(expr, engine="python").fillna(False).astype(bool)
            sub = stock_df[mask].dropna(subset=[f"fwd_{hold_d}d_oc"]).sort_values(["date", "code"]).copy()
            if len(sub) < 10:
                results.append(f"• {label}：樣本不足 ({len(sub)}筆)")
                continue
            sub["net_ret"] = calc_stock_trade_pnl(sub, hold_d, direction=direction, use_dynamic_atr=True, use_trailing=True)
            daily_port = sub.groupby("date")["net_ret"].mean().sort_index() / float(hold_d)
            mdd, _, pf, sh, pay = calc_risk_metrics(daily_port, all_s_dates, hold_days=hold_d)
            wr = round(float((sub["net_ret"] > 0).mean() * 100), 1)
            avg_r = round(float(sub["net_ret"].mean()), 2)
            verdict = "✅ 保留" if (pf >= 1.25 and sh >= 0.6) else ("🔍 需重構" if pf >= 1.10 else "❌ 建議廢除")
            results.append(f"• <b>{label}</b>｜{verdict}\n   └ {len(sub)}筆({sub['date'].nunique()}日)｜勝率 {wr}%｜均 {avg_r:+.2f}%｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜MDD -{mdd:.1f}%")

    if not futures_df.empty:
        dt_f = pd.to_datetime(futures_df["date"])
        # 計算隔日是否為每月第三個星期三（月結算日）
        next_d = dt_f.shift(-1)
        futures_df["next_is_3rd_wed"] = ((next_d.dt.weekday == 2) & (next_d.dt.day >= 15) & (next_d.dt.day <= 21)).fillna(False).astype(int)
        all_f_dates = sorted(futures_df["date"].unique().tolist())

        f_specs = [
            ("S7 法人賣超正價差空(08:45)", "(inst_total_yi < -100) & (basis_pct > 0.25) & (txo_pc_bias20 < 0)", 1, False),
            ("S8 月結算日偏多順勢(08:45)", "(next_is_3rd_wed == 1) & (bias_ma20 > 0) & (foreign_yi > 0)", 1, True),
        ]
        for label, expr, hold_d, is_long in f_specs:
            try:
                mask = futures_df.eval(expr, engine="python").fillna(False).astype(bool)
            except Exception as e:
                results.append(f"• {label}：欄位缺失 ({e})")
                continue
            sub = futures_df[mask].dropna(subset=[f"fwd_{hold_d}d_dayopen_pts"]).sort_values("date").copy()
            if len(sub) < 10:
                results.append(f"• {label}：樣本不足 ({len(sub)}筆)")
                continue
            dyn_sl = (sub["atr3_pts"] * 0.6).clip(lower=80.0, upper=500.0)
            sub["net_pts"] = calc_futures_trade_pnl(sub, hold_d, is_long=is_long, dyn_sl_series=dyn_sl, use_intraday=False, use_day_open=True, use_trailing=True)
            daily_pts = sub.set_index("date")["net_pts"]
            mdd, _, pf, sh, pay = calc_risk_metrics(daily_pts, all_f_dates, hold_days=hold_d)
            wr = round(float((sub["net_pts"] > 0).mean() * 100), 1)
            avg_p = round(float(sub["net_pts"].mean()), 1)
            verdict = "✅ 保留" if (pf >= 1.35 and sh >= 0.65) else ("🔍 觀察調整" if pf >= 1.15 else "❌ 建議廢除")
            results.append(f"• <b>{label}</b>｜{verdict}\n   └ {len(sub)}筆｜勝率 {wr}%｜賺賠 {pay}:1｜均 {avg_p:+.1f}點｜PF <b>{pf}</b>｜夏普 <b>{sh}</b>｜MDD -{mdd:.0f}點")

    return results


def test_hurst_parkinson_and_gate_on_intraday():
    """以本地 3 年 1m/5m 資料（0 API）實測 Hurst 動態出場、Parkinson 波動停損與 SKIP 風控閘門"""
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return ["⚠️ 找不到本地 1m/5m 快取，跳過日內升級實測。"]

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {d: grp for d, grp in tx_day.groupby("date", sort=False)}

    # 嚴格無偷看：用截至 T-1 日之日盤 OHLC 計算 Rolling Hurst (60日) 與 Parkinson 波動率 (5日)
    daily_ohlc = tx_day.groupby("date", as_index=False).agg(
        d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last")
    ).sort_values("date").reset_index(drop=True)

    hurst_map = {}
    park_map = {}
    closes = daily_ohlc["d_close"].to_numpy(dtype=float)
    highs = daily_ohlc["d_high"].to_numpy(dtype=float)
    lows = daily_ohlc["d_low"].to_numpy(dtype=float)
    dates = daily_ohlc["date"].tolist()

    for i in range(1, len(dates)):
        d_curr = dates[i]
        # 嚴格只取 [:i]（截至 T-1 日）
        start_h = max(0, i - 60)
        hurst_map[d_curr] = calc_hurst_exponent(closes[start_h:i])
        pk = calc_parkinson_range_pts(highs[max(0, i - 5):i], lows[max(0, i - 5):i], closes[max(0, i - 5):i], window=5)
        park_map[d_curr] = pk

    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH).sort_values("date").reset_index(drop=True)
    feat_df["prev_hurst60"] = feat_df["date"].map(hurst_map).fillna(0.50)
    feat_df["prev_park5_pts"] = feat_df["date"].map(park_map).fillna(feat_df["prev_atr3_pts"])
    all_eval_dates = sorted(feat_df["date"].unique().tolist())

    # 測試 I2b 四種模式對比
    mask_i2b = feat_df.eval("(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65)", engine="python").fillna(False)
    cand_i2b = feat_df[mask_i2b].copy()

    def _sim_i2b(mode):
        rows = []
        for _, r in cand_i2b.iterrows():
            d = str(r["date"])
            tx_g = tx_day_groups.get(d)
            if tx_g is None:
                continue
            atr3 = float(r["prev_atr3_pts"])
            pk5 = float(r["prev_park5_pts"])
            h60 = float(r["prev_hurst60"])

            if mode == "B_baseline":
                sl = float(np.clip(atr3 * 0.55, 70.0, 900.0))
                tp = sl * 1.5
            elif mode == "A_hold1330":
                sl = float(np.clip(atr3 * 0.65, 70.0, 900.0))
                tp = None
            elif mode == "Hurst_switch":
                # 趨勢盤 (H >= 0.55) 裸抱 13:30，震盪盤 (H < 0.55) 採 1.5R 箱型落袋
                if h60 >= 0.55:
                    sl = float(np.clip(atr3 * 0.65, 70.0, 900.0))
                    tp = None
                else:
                    sl = float(np.clip(atr3 * 0.55, 70.0, 900.0))
                    tp = sl * 1.5
            elif mode == "Parkinson_1.5R":
                sl = float(np.clip(pk5 * 0.55, 70.0, 900.0))
                tp = sl * 1.5
            else:
                continue

            res = simulate_tx_1m_intraday_trade(tx_g, "09:16", "short", sl_pts=sl, tp_pts=tp, exit_time_str="13:30", cost_pts=6.0)
            if res:
                rows.append({"date": d, **res})
        return _summarize_trade_df(pd.DataFrame(rows), all_eval_dates) if rows else None

    out = []
    for label, m in [
        ("I2b 原版 B (ATR3・1.5R箱型)", "B_baseline"),
        ("I2b 對照 A (ATR3・裸抱13:30)", "A_hold1330"),
        ("I2b 升級1 (Hurst動態切換A/B)", "Hurst_switch"),
        ("I2b 升級2 (Parkinson波動停損1.5R)", "Parkinson_1.5R"),
    ]:
        s = _sim_i2b(m)
        if s:
            out.append(
                f"• <b>{label}</b>：{s['n']}筆｜勝率 {s['wr']}%｜均 {s['avg_pts']:+.1f}點｜"
                f"R-PF <b>{s['pf_r']}</b>｜R-夏普 <b>{s['sh_r']}</b>｜總 <b>{s['tot_r']:+.1f}R</b>｜MDD <b>-{s['mdd_r']}R</b>"
            )

    # 測試 I5-C 加上有界 SKIP 閘門前後對比
    mask_i5 = feat_df.eval("(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.30)", engine="python").fillna(False)
    cand_i5 = feat_df[mask_i5].copy()
    i5_raw_rows, i5_gate_rows = [], []
    skipped_cnt = 0
    for _, r in cand_i5.iterrows():
        d = str(r["date"])
        tx_g = tx_day_groups.get(d)
        if tx_g is None:
            continue
        sl = float(np.clip(float(r["prev_atr3_pts"]) * 0.60, 70.0, 900.0))
        res = simulate_tx_1m_intraday_trade(tx_g, "09:31", "long", sl_pts=sl, tp_pts=None, exit_time_str="11:30", cost_pts=6.0)
        if not res:
            continue
        i5_raw_rows.append({"date": d, **res})
        gate = evaluate_bounded_risk_gate(sl_pts=sl, risk_pct=0.005, max_overrun_ratio=1.30)
        if gate["decision"] != "SKIP":
            i5_gate_rows.append({"date": d, **res})
        else:
            skipped_cnt += 1

    s_i5_raw = _summarize_trade_df(pd.DataFrame(i5_raw_rows), all_eval_dates) if i5_raw_rows else None
    s_i5_gate = _summarize_trade_df(pd.DataFrame(i5_gate_rows), all_eval_dates) if i5_gate_rows else None
    if s_i5_raw and s_i5_gate:
        out.append(f"• <b>I5-C 原版無閘門</b>：{s_i5_raw['n']}筆｜R-PF <b>{s_i5_raw['pf_r']}</b>｜R-夏普 <b>{s_i5_raw['sh_r']}</b>｜MDD <b>-{s_i5_raw['mdd_r']}R</b>")
        out.append(f"• <b>I5-C 升級3 (+SKIP閘門，擋掉{skipped_cnt}筆極端高波動)</b>：{s_i5_gate['n']}筆｜R-PF <b>{s_i5_gate['pf_r']}</b>｜R-夏普 <b>{s_i5_gate['sh_r']}</b>｜MDD <b>-{s_i5_gate['mdd_r']}R</b>")

    return out


def run_all_audit():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    history = load_history()
    lit_before = len(history.get("literature", []))
    lit_after = len(deduplicate_literature(history.get("literature", [])))
    antipattern_preview = build_antipattern_memory(history, max_items=5)

    legacy_lines = audit_legacy_live_strategies(today_str, start_5y)
    upgrade_lines = test_hurst_parkinson_and_gate_on_intraday()

    msg = [
        f"🔬 <b>【舊策略存廢體檢 ＋ 三大升級實測報告】</b>（{today_str}）",
        "━━━━━━━━━━━━━━━━━━",
        "<b>一、現有日線實盤策略 5 年無偷看體檢（決定留／改／廢）</b>",
        *legacy_lines,
        "━━━━━━━━━━━━━━━━━━",
        "<b>二、三大升級實測（3年1m無偷看：Hurst / Parkinson / SKIP閘門）</b>",
        *upgrade_lines,
        "━━━━━━━━━━━━━━━━━━",
        "<b>三、知識庫去重與失敗墓誌銘預檢</b>",
        f"• 經典理論導讀去重預估：<b>{lit_before} 篇 ➔ {lit_after} 篇</b>",
        f"• 已自動整理 v2 失敗墓誌銘供 23:00 AI 實驗室避坑（取前 5 筆載入驗證完成）"
    ]
    print("\n".join(msg))
    print("\n" + antipattern_preview)
    send_telegram_text("\n".join(msg), label="舊策略存廢體檢與三大升級實測")


if __name__ == "__main__":
    run_all_audit()
