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


def load_tx_1m_and_daily(start_date, end_date):
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到台指期 1 分 K 快取檔：{TX_1M_CACHE_PATH}")

    m_df = pd.read_parquet(TX_1M_CACHE_PATH)
    m_df["date"] = m_df["date"].astype(str)
    m_df["t_str"] = m_df["time"].astype(str).str.slice(0, 5)
    for col in ["open", "max", "min", "close"]:
        m_df[col] = m_df[col].apply(sfloat)

    day_m = m_df[(m_df["t_str"] >= "08:45") & (m_df["t_str"] <= "13:45")].copy()
    day_m = day_m.sort_values(["date", "t_str"]).reset_index(drop=True)

    daily = day_m.groupby("date").agg(
        open=("open", "first"),
        max=("max", "max"),
        min=("min", "min"),
        close=("close", "last")
    ).reset_index().sort_values("date").reset_index(drop=True)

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

    bars_by_date = {d: grp.to_dict("records") for d, grp in day_m.groupby("date")}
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
                # 依近 3 日 ATR 動態縮放，並設合理安全上下限防極端値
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

    s7_configs = [
        {"label": "基準：固定150硬停損 / 無移動停利", "hard_stop": 150},
        {"label": "B固定：賺150點啟動 / 回吐70點出", "hard_stop": 150, "trail_trig": 150, "trail_back": 70},
        {"label": "C固定：賺250點啟動 / 回吐120點出", "hard_stop": 150, "trail_trig": 250, "trail_back": 120},
        {
            "label": "E動態ATR3：停損0.5x / 賺0.8x回吐0.4x",
            "is_atr": True, "sl_mult": 0.5, "sl_min": 80, "sl_max": 600,
            "trig_mult": 0.8, "back_mult": 0.4
        },
        {
            "label": "F動態ATR3雙段：0.4x保本 / 0.9x回吐0.45x",
            "is_atr": True, "sl_mult": 0.5, "sl_min": 80, "sl_max": 600,
            "be_mult": 0.4, "be_lock": 15, "trig_mult": 0.9, "back_mult": 0.45
        }
    ]
    s7_res = evaluate_config_list(s7_trades, bars_by_date, all_dates, s7_configs)

    # 策略 ⑥：外資高檔誘多波段空（抱 3 日）
    s6_trades = []
    for i in range(20, len(daily) - 3):
        row = daily.iloc[i]
        nxt = daily.iloc[i + 1]
        gap_pct = (nxt["open"] - row["close"]) / row["close"] * 100.0
        if row["bias_ma20"] < 0 and row["foreign_3d_yi"] < 0 and row["foreign_yi"] < 0 and row["bias_ma5"] < 0.8:
            if 0.0 <= gap_pct <= 1.5:
                s6_trades.append({
                    "dates": [daily.iloc[i + 1]["date"], daily.iloc[i + 2]["date"], daily.iloc[i + 3]["date"]],
                    "atr_3": float(row["atr_3"])
                })

    s6_configs = [
        {"label": "基準：固定200硬停損 / 抱3日無移動", "hard_stop": 200},
        {"label": "B固定：賺250點啟動 / 回吐120點出", "hard_stop": 200, "trail_trig": 250, "trail_back": 120},
        {"label": "C固定：賺400點啟動 / 回吐200點出", "hard_stop": 200, "trail_trig": 400, "trail_back": 200},
        {
            "label": "E動態ATR3：停損0.7x / 賺1.2x回吐0.6x",
            "is_atr": True, "sl_mult": 0.7, "sl_min": 120, "sl_max": 800,
            "trig_mult": 1.2, "back_mult": 0.6
        },
        {
            "label": "F動態ATR3雙段：0.5x保本 / 1.4x回吐0.7x",
            "is_atr": True, "sl_mult": 0.7, "sl_min": 120, "sl_max": 800,
            "be_mult": 0.5, "be_lock": 20, "trig_mult": 1.4, "back_mult": 0.7
        }
    ]
    s6_res = evaluate_config_list(s6_trades, bars_by_date, all_dates, s6_configs)

    lines = [
        "🔬 <b>【台指期 5 年 1 分 K：固定 vs 近3日ATR動態移動停利實測】</b>",
        "（隨近3日真實波幅自動放大縮小，已扣每趟 6 點成本）",
        "━━━━━━━━━━━━━━━━━━",
        f"⚡ <b>一、策略⑦：法人賣超>100億＋正價差日內空（{len(s7_trades)} 次）</b>"
    ]
    for r in s7_res:
        lines.append(
            f"• <b>{r['label']}</b>\n"
            f"   勝率 <b>{r['wr']}%</b>｜賺賠比 {r['payoff']}:1｜均 <b>{r['avg_pts']:+.1f}點</b>｜PF <b>{r['pf']}</b>｜夏普 <b>{r['sharpe']}</b>｜MDD <b>-{r['mdd']}點</b>"
        )

    lines.append("━━━━━━━━━━━━━━━━━━")
    lines.append(f"🌊 <b>二、策略⑥：外資高檔誘多波段空・抱3日（{len(s6_trades)} 次）</b>")
    for r in s6_res:
        lines.append(
            f"• <b>{r['label']}</b>\n"
            f"   勝率 <b>{r['wr']}%</b>｜賺賠比 {r['payoff']}:1｜均 <b>{r['avg_pts']:+.1f}點</b>｜PF <b>{r['pf']}</b>｜夏普 <b>{r['sharpe']}</b>｜MDD <b>-{r['mdd']}點</b>"
        )

    report_text = "\n".join(lines)
    print(report_text.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(report_text, label="台指期ATR3動態移動停利實測")


if __name__ == "__main__":
    run_1m_trailing_study()
