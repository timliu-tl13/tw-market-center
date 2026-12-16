import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    calc_risk_metrics,
    send_telegram_text
)

ACCOUNT_EQUITY = 1_000_000
RISK_PER_TRADE_PCT = 0.015
TMF_POINT_VALUE = 10


def load_full_session_tx(start_date, end_date):
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty:
        raise RuntimeError("無法從 FinMind 取得台指期資料")

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}

    full_rows = []
    dates_list = day_df["date"].tolist()
    for idx, row in day_df.iterrows():
        d_str = str(row["date"])
        prev_d_str = str(dates_list[idx - 1]) if idx > 0 else ""
        n_bar = night_map.get(prev_d_str)

        sess_open = n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"]
        sess_high = max(row["max"], n_bar["max"]) if n_bar and n_bar["max"] > 0 else row["max"]
        sess_low = min(row["min"], n_bar["min"]) if n_bar and n_bar["min"] > 0 else row["min"]

        full_rows.append({
            "date": d_str,
            "open": sess_open,
            "max": sess_high,
            "min": sess_low,
            "close": row["close"],
            "day_open": row["open"],
            "day_max": row["max"],
            "day_min": row["min"],
            "night_open": n_bar["open"] if n_bar else row["open"],
            "night_max": n_bar["max"] if n_bar else row["max"],
            "night_min": n_bar["min"] if n_bar else row["min"],
            "night_close": n_bar["close"] if n_bar else row["open"]
        })

    daily = pd.DataFrame(full_rows)
    prev_c = daily["close"].shift(1)
    tr = pd.concat([
        daily["max"] - daily["min"],
        (daily["max"] - prev_c).abs(),
        (daily["min"] - prev_c).abs()
    ], axis=1).max(axis=1)
    daily["atr_3"] = tr.rolling(3).mean().shift(1).fillna(250.0)
    daily["atr_20"] = tr.rolling(20).mean().shift(1).fillna(220.0)
    daily["vol_panic_ratio"] = daily["atr_3"] / daily["atr_20"].replace(0, np.nan)
    daily["ret_1d"] = (daily["close"] - prev_c) / prev_c * 100.0
    daily["ret_3d"] = (daily["close"] - daily["close"].shift(3)) / daily["close"].shift(3) * 100.0
    daily["ma5"] = daily["close"].rolling(5).mean()
    daily["ma20"] = daily["close"].rolling(20).mean()
    daily["bias_ma5"] = (daily["close"] - daily["ma5"]) / daily["ma5"] * 100.0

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
    return daily


def simulate_asymmetric_trade(df_slice, direction, atr3, hard_stop_pts, parabolic_short=False, cost_pts=6.0):
    """多空不對稱移動停利引擎：空方急跌拋物線加速鎖利 vs 多方緩漲寬鬆追蹤"""
    is_long = direction == "long"
    entry_price = float(df_slice.iloc[0]["open"])
    current_sl = hard_stop_pts
    best_profit = 0.0

    for idx in range(len(df_slice)):
        row = df_slice.iloc[idx]
        segments = [
            (row["night_open"], row["night_max"], row["night_min"]),
            (row["day_open"], row["day_max"], row["day_min"])
        ]
        for s_open, s_hi, s_lo in segments:
            open_pnl = (s_open - entry_price) if is_long else (entry_price - s_open)
            if open_pnl <= -current_sl:
                return round(open_pnl - cost_pts, 1)

            worst_pnl = (s_lo - entry_price) if is_long else (entry_price - s_hi)
            best_pnl = (s_hi - entry_price) if is_long else (entry_price - s_lo)

            if worst_pnl <= -current_sl:
                return round(-current_sl - cost_pts, 1)

            if best_pnl > best_profit:
                best_profit = best_pnl

            if is_long:
                # 多頭緩漲：賺滿 0.7x ATR3 保本 +20 點；賺滿 1.5x ATR3 寬鬆回吐 0.75x 出場
                if best_profit >= atr3 * 0.7:
                    current_sl = min(current_sl, -20.0)
                if best_profit >= atr3 * 1.5:
                    locked = best_profit - (atr3 * 0.75)
                    current_sl = min(current_sl, -locked)
            else:
                # 空頭急跌：賺滿 0.45x ATR3 保本 +20 點；賺滿 0.8x 回吐 0.4x；若啟用拋物線加速且賺破 1.5x，回吐收緊至 0.25x
                if best_profit >= atr3 * 0.45:
                    current_sl = min(current_sl, -20.0)
                if best_profit >= atr3 * 0.8:
                    back_mult = 0.25 if (parabolic_short and best_profit >= atr3 * 1.5) else 0.45
                    locked = best_profit - (atr3 * back_mult)
                    current_sl = min(current_sl, -locked)

        if idx == len(df_slice) - 1:
            final_cl = float(row["close"])
            raw_pnl = (final_cl - entry_price) if is_long else (entry_price - final_cl)
            return round(raw_pnl - cost_pts, 1)
    return 0.0


def run_asymmetric_and_vix_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    daily = load_full_session_tx(start_str, end_str)
    all_dates = daily["date"].tolist()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT

    def eval_group(meta_list, direction, sl_mult, sl_cap, parabolic=False):
        pts_l, ntd_l, d_l = [], [], []
        for m in meta_list:
            atr3 = m["atr_3"]
            sl = float(np.clip(min(atr3 * sl_mult, sl_cap), 80.0, sl_cap))
            pts = simulate_asymmetric_trade(m["slice"], direction, atr3, sl, parabolic_short=parabolic, cost_pts=6.0)
            lots = max(1, int(risk_budget_ntd // (sl * TMF_POINT_VALUE)))
            pts_l.append(pts)
            ntd_l.append(pts * TMF_POINT_VALUE * lots)
            d_l.append(m["date"])
        if not pts_l:
            return "樣本不足"
        sp = pd.Series(pts_l, index=d_l)
        sn = pd.Series(ntd_l, index=d_l)
        _, _, pf, sharpe, payoff = calc_risk_metrics(sp, all_dates)
        mdd_n, _, _, _, _ = calc_risk_metrics(sn, all_dates)
        return (
            f"({len(sp)}次) 勝率 <b>{round(float((sp>0).mean()*100), 1)}%</b>｜賺賠比 {payoff}:1｜"
            f"均 <b>{round(float(sp.mean()), 1):+.1f}點</b>｜夏普 <b>{sharpe}</b>｜"
            f"100萬淨值累計 <b>{int(round(sn.sum())):+,}元</b>（MDD -{int(round(mdd_n)):,}元）"
        )

    # 1. VIX 恐慌右側止跌確認做多（前1~2日曾爆發恐慌波動 >= 1.5倍且3日跌 > 3%，今日收紅K且低點不破昨日低點，抱3日多）
    vix_right_meta = []
    for i in range(20, len(daily) - 3):
        prev = daily.iloc[i - 1]
        curr = daily.iloc[i]
        panic_cond = (prev["vol_panic_ratio"] >= 1.50 or curr["vol_panic_ratio"] >= 1.50) and (prev["ret_3d"] <= -3.0 or curr["ret_3d"] <= -3.0)
        stop_falling_cond = (curr["close"] > curr["open"]) and (curr["min"] >= prev["min"] * 0.998)
        if panic_cond and stop_falling_cond:
            vix_right_meta.append({"date": daily.iloc[i + 1]["date"], "atr_3": curr["atr_3"], "slice": daily.iloc[i + 1:i + 4]})

    # 2. 策略⑦（法人賣超>100億＋正價差空）：標準版 vs 拋物線加速收緊版
    s7_meta = [
        {"date": daily.iloc[i + 1]["date"], "atr_3": daily.iloc[i]["atr_3"], "slice": daily.iloc[i + 1:i + 2]}
        for i in range(5, len(daily) - 1)
        if daily.iloc[i]["inst_total_yi"] < -100.0 and daily.iloc[i]["basis_pct"] > 0.15
    ]

    msg = "\n".join([
        "🧬 <b>【多空不對稱移動停利 ＆ VIX右側止跌抄底 5年實測】</b>",
        "（日盤＋夜盤全天候｜100萬淨值 1.5% 動態微台口數）",
        "━━━━━━━━━━━━━━━━━━",
        "😱 <b>一、S9 VIX 恐慌極限＋右側止跌確認做多（抱3日）</b>",
        f"• 恐慌≥1.5倍＋急跌>3% 後「收紅不破前低」進場：{eval_group(vix_right_meta, 'long', 0.8, 600)}",
        "━━━━━━━━━━━━━━━━━━",
        "⚡ <b>二、S7 急跌空方：標準移動停利 vs 拋物線加速收緊</b>",
        f"• 標準版（賺0.8x回吐0.45x）：{eval_group(s7_meta, 'short', 0.6, 500, parabolic=False)}",
        f"• 拋物線加速版（賺破1.5x收緊至0.25x）：{eval_group(s7_meta, 'short', 0.6, 500, parabolic=True)}"
    ])
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="多空不對稱與VIX右側實測")


if __name__ == "__main__":
    run_asymmetric_and_vix_study()
