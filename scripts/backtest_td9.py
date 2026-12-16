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

ACCOUNT_EQUITY = 1_000_000  # 淨值 100 萬台幣
RISK_PER_TRADE_PCT = 0.015  # 單筆最大風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10        # 微台指每點 10 元


def load_tx_td9_data(start_date, end_date):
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

    # 融合前一晚夜盤 + 當日日盤形成完整全天候交易日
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
    daily["ma20"] = daily["close"].rolling(20).mean()
    daily["bias_ma20"] = (daily["close"] - daily["ma20"]) / daily["ma20"] * 100.0

    # 計算正規 TD 序列九轉（TD Setup 9）與連續漲跌計數
    td_buy_cnt = 0   # 連續 close < close.shift(4) 次數（達 9 為低檔買進九轉）
    td_sell_cnt = 0  # 連續 close > close.shift(4) 次數（達 9 為高檔賣出九轉）
    consec_down = 0  # 連續 close < close.shift(1)
    consec_up = 0    # 連續 close > close.shift(1)

    td_buy_list, td_sell_list = [], []
    cd_list, cu_list = [], []

    closes = daily["close"].tolist()
    for i in range(len(closes)):
        if i >= 4 and closes[i] < closes[i - 4]:
            td_buy_cnt += 1
        else:
            td_buy_cnt = 0

        if i >= 4 and closes[i] > closes[i - 4]:
            td_sell_cnt += 1
        else:
            td_sell_cnt = 0

        if i >= 1 and closes[i] < closes[i - 1]:
            consec_down += 1
        else:
            consec_down = 0

        if i >= 1 and closes[i] > closes[i - 1]:
            consec_up += 1
        else:
            consec_up = 0

        td_buy_list.append(td_buy_cnt)
        td_sell_list.append(td_sell_cnt)
        cd_list.append(consec_down)
        cu_list.append(consec_up)

    daily["td_buy_cnt"] = td_buy_list
    daily["td_sell_cnt"] = td_sell_list
    daily["consec_down"] = cd_list
    daily["consec_up"] = cu_list

    # 抓取三大法人現貨買賣超
    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        daily = daily.merge(f_s, on="date", how="left")
    else:
        daily["foreign_yi"] = 0.0
    daily["foreign_yi"] = daily["foreign_yi"].fillna(0.0)

    return daily


def sim_session_trade(df_slice, direction, hard_stop_pts, trail_trig=None, trail_back=None, cost_pts=6.0):
    is_long = direction == "long"
    entry_price = float(df_slice.iloc[0]["open"])
    current_sl = hard_stop_pts
    best_profit = 0.0
    trail_active = False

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

            if trail_trig is not None and trail_back is not None:
                if best_profit >= trail_trig:
                    trail_active = True
                if trail_active:
                    locked = best_profit - trail_back
                    current_sl = min(current_sl, -locked)

        if idx == len(df_slice) - 1:
            final_cl = float(row["close"])
            raw_pnl = (final_cl - entry_price) if is_long else (entry_price - final_cl)
            return round(raw_pnl - cost_pts, 1)
    return 0.0


def run_td9_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    print("🔮 正在載入台指期 5 年日盤＋夜盤全天候數據回測【神奇九轉 TD Sequential】...")
    daily = load_tx_td9_data(start_str, end_str)
    all_dates = daily["date"].tolist()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT  # 15,000 元

    def eval_rule(name, cond_mask, direction, hold_days, use_trail=False):
        pts_list, ntd_list, dates_used = [], [], []
        idxs = daily.index[cond_mask].tolist()
        for i in idxs:
            if i + hold_days >= len(daily):
                continue
            r = daily.iloc[i]
            atr3 = float(r["atr_3"])
            # 動態 ATR3 停損（上限：做多 600 點、做空 450 點，符合緩漲急跌不對稱風控）
            sl_cap = 600.0 if direction == "long" else 450.0
            sl_mult = 0.8 if direction == "long" else 0.55
            dyn_sl = float(np.clip(min(atr3 * sl_mult, sl_cap), 80.0, sl_cap))

            if use_trail:
                trig = atr3 * (1.4 if direction == "long" else 0.8)
                back = atr3 * (0.7 if direction == "long" else 0.4)
            else:
                trig, back = None, None

            pts = sim_session_trade(
                daily.iloc[i + 1:i + 1 + hold_days],
                direction=direction,
                hard_stop_pts=dyn_sl,
                trail_trig=trig,
                trail_back=back,
                cost_pts=6.0
            )
            tmf_lots = max(1, int(risk_budget_ntd // (dyn_sl * TMF_POINT_VALUE)))
            pts_list.append(pts)
            ntd_list.append(pts * TMF_POINT_VALUE * tmf_lots)
            dates_used.append(daily.iloc[i + 1]["date"])

        if not pts_list:
            return f"• <b>{name}</b>：5年觸發 0 次"

        s_pts = pd.Series(pts_list, index=dates_used)
        s_ntd = pd.Series(ntd_list, index=dates_used)
        mdd_pts, _, pf, sharpe, payoff = calc_risk_metrics(s_pts, all_dates)
        mdd_ntd, _, _, _, _ = calc_risk_metrics(s_ntd, all_dates)
        wr = round(float((s_pts > 0).mean() * 100), 1)
        avg_p = round(float(s_pts.mean()), 1)
        tot_ntd = int(round(float(s_ntd.sum()), 0))
        return (
            f"• <b>{name}</b>（{len(s_pts)}次）\n"
            f"   勝率 <b>{wr}%</b>｜賺賠比 {payoff}:1｜均 <b>{avg_p:+.1f}點</b>｜PF <b>{pf}</b>｜夏普 <b>{sharpe}</b>\n"
            f"   💰 100萬淨值動態微台：累計 <b>{tot_ntd:+,}元</b>｜MDD <b>-{int(round(mdd_ntd)):,}元</b>"
        )

    lines = [
        "🔮 <b>【台指期 5 年實測：神奇九轉（TD Setup 9）全方位驗證】</b>",
        "（日盤＋夜盤全天候｜套用 ATR3 動態停損上限與 100萬淨值 1.5% 倉位）",
        "━━━━━━━━━━━━━━━━━━",
        "📈 <b>一、低檔九轉抄底做多（抱 3 個交易日）</b>",
        eval_rule("1. 純正規 TD 低檔九轉（td_buy == 9）", daily["td_buy_cnt"] == 9, "long", 3, False),
        eval_rule("2. TD 低檔九轉 + 跌破月線超賣（bias_ma20 < -2%）", (daily["td_buy_cnt"] == 9) & (daily["bias_ma20"] < -2.0), "long", 3, False),
        eval_rule("3. TD 低檔九轉 + 外資賣壓縮手（foreign_yi > -50億）", (daily["td_buy_cnt"] == 9) & (daily["foreign_yi"] > -50.0), "long", 3, True),
        eval_rule("4. 民間版：日K連跌 9 根抄底做多", daily["consec_down"] >= 9, "long", 3, False),
        "━━━━━━━━━━━━━━━━━━",
        "📉 <b>二、高檔九轉摸頭放空（抱 2 個交易日・防軋空加速鎖利）</b>",
        eval_rule("1. 純正規 TD 高檔九轉（td_sell == 9）", daily["td_sell_cnt"] == 9, "short", 2, True),
        eval_rule("2. TD 高檔九轉 + 外資開始轉賣（foreign_yi < 0）", (daily["td_sell_cnt"] == 9) & (daily["foreign_yi"] < 0), "short", 2, True),
        eval_rule("3. TD 高檔九轉 + 正乖離過熱（bias_ma20 > 3%）", (daily["td_sell_cnt"] == 9) & (daily["bias_ma20"] > 3.0), "short", 2, True),
        eval_rule("4. 民間版：日K連漲 9 根摸頭放空", daily["consec_up"] >= 9, "short", 2, True)
    ]

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="神奇九轉5年實測報告")


if __name__ == "__main__":
    run_td9_study()
