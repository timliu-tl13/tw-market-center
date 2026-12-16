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

    # 僅取日盤 08:45 ~ 13:45
    day_m = m_df[(m_df["t_str"] >= "08:45") & (m_df["t_str"] <= "13:45")].copy()
    day_m = day_m.sort_values(["date", "t_str"]).reset_index(drop=True)

    # 組裝日K
    daily = day_m.groupby("date").agg(
        open=("open", "first"),
        max=("max", "max"),
        min=("min", "min"),
        close=("close", "last")
    ).reset_index().sort_values("date").reset_index(drop=True)

    # 抓加權指數計算正逆價差
    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        daily = daily.merge(taiex[["date", "idx_c"]], on="date", how="left")
        daily["basis_pct"] = (daily["close"] - daily["idx_c"]) / daily["idx_c"] * 100.0
    else:
        daily["basis_pct"] = 0.0

    # 抓三大法人現貨買賣超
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

    # 分組建立每日 1 分 K 字典加速查詢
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
    """逐分鐘模擬放空部位（包含硬停損、保本移動、寬鬆移動停利、到期收盤平倉）"""
    entry_price = None
    best_profit = 0.0
    current_stop_loss_pts = hard_stop_pts  # 正數代表允許的最大虧損點數；負數代表已鎖定獲利點數
    trail_active = False

    for d_idx, d_str in enumerate(dates_seq):
        bars = bars_by_date.get(d_str, [])
        if not bars:
            continue

        for b_idx, bar in enumerate(bars):
            if entry_price is None:
                entry_price = bar["open"]
                continue

            # 放空方向：當根最高價決定最差浮虧，最低價決定最大浮盈
            worst_unreal = entry_price - bar["max"]
            best_unreal = entry_price - bar["min"]

            # 1. 檢查是否觸及當前停損 / 移動停利線
            if worst_unreal <= -current_stop_loss_pts:
                exit_pnl = -current_stop_loss_pts - cost_pts
                return round(exit_pnl, 1)

            # 2. 更新歷史最大浮盈
            if best_unreal > best_profit:
                best_profit = best_unreal

            # 3. 檢查保本門檻（不讓賺錢單變賠錢單）
            if be_trigger_pts is not None and best_profit >= be_trigger_pts:
                # 停損線移至獲利 be_lock_pts（即允許虧損為 -be_lock_pts）
                current_stop_loss_pts = min(current_stop_loss_pts, -be_lock_pts)

            # 4. 檢查寬鬆移動停利啟動與回吐線
            if trail_trigger_pts is not None and trail_giveback_pts is not None:
                if best_profit >= trail_trigger_pts:
                    trail_active = True
                if trail_active:
                    locked_profit = best_profit - trail_giveback_pts
                    current_stop_loss_pts = min(current_stop_loss_pts, -locked_profit)

        # 最後一個交易日收盤平倉
        if d_idx == len(dates_seq) - 1 and entry_price is not None:
            close_p = bars[-1]["close"]
            raw_pnl = entry_price - close_p
            return round(raw_pnl - cost_pts, 1)

    return 0.0


def evaluate_config_list(trades_dates_list, bars_by_date, all_dates, configs):
    results = []
    for cfg in configs:
        pnls = []
        dates_used = []
        for d_seq in trades_dates_list:
            pnl = simulate_short_trade_1m(
                d_seq,
                bars_by_date,
                hard_stop_pts=cfg["hard_stop"],
                be_trigger_pts=cfg.get("be_trig"),
                be_lock_pts=cfg.get("be_lock", 15.0),
                trail_trigger_pts=cfg.get("trail_trig"),
                trail_giveback_pts=cfg.get("trail_back"),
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

    print("📥 載入台指期 5 年 1 分 K 與三大法人資料進行逐分鐘移動停利實測...")
    daily, bars_by_date = load_tx_1m_and_daily(start_str, end_str)
    all_dates = daily["date"].tolist()

    # -------------------------------------------------------------------------
    # 測試 1：策略 ⑦【三大法人賣超>100億＋期貨正價差>0.15% 隔日日內空】
    # -------------------------------------------------------------------------
    s7_trades = []
    for i in range(len(daily) - 1):
        row = daily.iloc[i]
        if row["inst_total_yi"] < -100.0 and row["basis_pct"] > 0.15:
            s7_trades.append([daily.iloc[i + 1]["date"]])

    s7_configs = [
        {"label": "基準：無移動停利（150硬停損/收盤平）", "hard_stop": 150},
        {"label": "A緊湊：賺80點啟動 / 回吐40點出", "hard_stop": 150, "trail_trig": 80, "trail_back": 40},
        {"label": "B中庸：賺150點啟動 / 回吐70點出", "hard_stop": 150, "trail_trig": 150, "trail_back": 70},
        {"label": "C寬鬆：賺250點啟動 / 回吐120點出", "hard_stop": 150, "trail_trig": 250, "trail_back": 120},
        {"label": "D雙段：賺100保本+15 / 賺250回吐120", "hard_stop": 150, "be_trig": 100, "be_lock": 15, "trail_trig": 250, "trail_back": 120}
    ]
    s7_res = evaluate_config_list(s7_trades, bars_by_date, all_dates, s7_configs)

    # -------------------------------------------------------------------------
    # 測試 2：策略 ⑥【外資高檔誘多波段空（抱 3 日）】
    # -------------------------------------------------------------------------
    s6_trades = []
    for i in range(20, len(daily) - 3):
        row = daily.iloc[i]
        nxt = daily.iloc[i + 1]
        gap_pct = (nxt["open"] - row["close"]) / row["close"] * 100.0
        # 弱勢結構濾網（大盤跌破月線）＋外資連賣＋隔日開高 0%~1.5%
        if row["bias_ma20"] < 0 and row["foreign_3d_yi"] < 0 and row["foreign_yi"] < 0 and row["bias_ma5"] < 0.8:
            if 0.0 <= gap_pct <= 1.5:
                s6_trades.append([daily.iloc[i + 1]["date"], daily.iloc[i + 2]["date"], daily.iloc[i + 3]["date"]])

    s6_configs = [
        {"label": "基準：無移動停利（200硬停損/抱3日）", "hard_stop": 200},
        {"label": "A緊湊：賺150點啟動 / 回吐80點出", "hard_stop": 200, "trail_trig": 150, "trail_back": 80},
        {"label": "B中庸：賺250點啟動 / 回吐120點出", "hard_stop": 200, "trail_trig": 250, "trail_back": 120},
        {"label": "C寬鬆：賺400點啟動 / 回吐200點出", "hard_stop": 200, "trail_trig": 400, "trail_back": 200},
        {"label": "D雙段：賺150保本+20 / 賺450回吐220", "hard_stop": 200, "be_trig": 150, "be_lock": 20, "trail_trig": 450, "trail_back": 220}
    ]
    s6_res = evaluate_config_list(s6_trades, bars_by_date, all_dates, s6_configs)

    # 輸出終端機與 Telegram 戰報
    lines = [
        "🔬 <b>【台指期 5 年 1 分 K 盤中移動停利實測報告】</b>",
        "（逐分鐘模擬高波動洗盤與反轉鎖利，已扣每趟 6 點成本）",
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
    send_telegram_text(report_text, label="台指期1分K移動停利實測")


if __name__ == "__main__":
    run_1m_trailing_study()
