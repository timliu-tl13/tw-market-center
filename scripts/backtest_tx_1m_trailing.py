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


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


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

        dt_obj = datetime.strptime(d_str, "%Y-%m-%d")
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
            "night_close": n_bar["close"] if n_bar else row["open"],
            "is_settlement": is_third_wednesday(dt_obj)
        })

    daily = pd.DataFrame(full_rows)
    prev_c = daily["close"].shift(1)
    tr = pd.concat([
        daily["max"] - daily["min"],
        (daily["max"] - prev_c).abs(),
        (daily["min"] - prev_c).abs()
    ], axis=1).max(axis=1)
    daily["atr_3"] = tr.rolling(3).mean().shift(1).fillna(250.0)
    daily["ma5"] = daily["close"].rolling(5).mean()
    daily["ma20"] = daily["close"].rolling(20).mean()
    daily["bias_ma5"] = (daily["close"] - daily["ma5"]) / daily["ma5"] * 100.0
    daily["bias_ma20"] = (daily["close"] - daily["ma20"]) / daily["ma20"] * 100.0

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
    return daily


def simulate_trade(df_slice, direction, hard_stop_pts, be_trig=None, be_lock=20.0, trail_trig=None, trail_back=None, cost_pts=6.0):
    is_long = direction == "long"
    entry_price = float(df_slice.iloc[0]["open"])
    current_sl = hard_stop_pts
    best_profit = 0.0
    trail_active = False

    for idx in range(len(df_slice)):
        row = df_slice.iloc[idx]
        segments = [
            (row["night_open"], row["night_max"], row["night_min"], row["night_close"]),
            (row["day_open"], row["day_max"], row["day_min"], row["close"])
        ]
        for s_open, s_hi, s_lo, _ in segments:
            open_pnl = (s_open - entry_price) if is_long else (entry_price - s_open)
            if open_pnl <= -current_sl:
                return round(open_pnl - cost_pts, 1)

            worst_pnl = (s_lo - entry_price) if is_long else (entry_price - s_hi)
            best_pnl = (s_hi - entry_price) if is_long else (entry_price - s_lo)

            if worst_pnl <= -current_sl:
                return round(-current_sl - cost_pts, 1)

            if best_pnl > best_profit:
                best_profit = best_pnl

            if be_trig is not None and best_profit >= be_trig:
                current_sl = min(current_sl, -be_lock)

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


def run_comparison():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    daily = load_full_session_tx(start_str, end_str)
    all_dates = daily["date"].tolist()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT  # 15,000 元

    def run_cfg(trades_meta, direction, cfg):
        pts_list, ntd_list, dates_used = [], [], []
        for meta in trades_meta:
            atr3 = meta["atr_3"]
            if cfg["mode"] == "fixed":
                sl = float(cfg["sl_pts"])
                be_t = cfg.get("be_pts")
                tr_t = cfg.get("trig_pts")
                tr_b = cfg.get("back_pts")
            else:
                sl = float(np.clip(min(atr3 * cfg["sl_mult"], cfg["sl_cap"]), 80.0, cfg["sl_cap"]))
                be_t = atr3 * cfg["be_mult"] if cfg.get("be_mult") else None
                tr_t = atr3 * cfg["trig_mult"] if cfg.get("trig_mult") else None
                tr_b = atr3 * cfg["back_mult"] if cfg.get("back_mult") else None

            pts = simulate_trade(
                meta["slice"], direction, sl,
                be_trig=be_t, be_lock=20.0,
                trail_trig=tr_t, trail_back=tr_b, cost_pts=6.0
            )
            tmf_lots = max(1, int(risk_budget_ntd // (sl * TMF_POINT_VALUE)))
            pts_list.append(pts)
            ntd_list.append(pts * TMF_POINT_VALUE * tmf_lots)
            dates_used.append(meta["date"])

        s_pts = pd.Series(pts_list, index=dates_used)
        s_ntd = pd.Series(ntd_list, index=dates_used)
        mdd_pts, _, pf, sharpe, payoff = calc_risk_metrics(s_pts, all_dates)
        mdd_ntd, _, _, _, _ = calc_risk_metrics(s_ntd, all_dates)
        return (
            f"• <b>{cfg['label']}</b>\n"
            f"   勝率 <b>{round(float((s_pts > 0).mean() * 100), 1)}%</b>｜賺賠比 {payoff}:1｜均 <b>{round(float(s_pts.mean()), 1):+.1f}點</b>｜夏普 <b>{sharpe}</b>\n"
            f"   💰 100萬淨值動態微台：累計 <b>{int(round(s_ntd.sum())):+,}元</b>｜MDD <b>-{int(round(mdd_ntd)):,}元</b>"
        )

    # 策略 ⑦（1日全天候空）
    s7_meta = [
        {"date": daily.iloc[i + 1]["date"], "atr_3": daily.iloc[i]["atr_3"], "slice": daily.iloc[i + 1:i + 2]}
        for i in range(5, len(daily) - 1)
        if daily.iloc[i]["inst_total_yi"] < -100.0 and daily.iloc[i]["basis_pct"] > 0.15
    ]
    s7_cfgs = [
        {"label": "1. 固定停損 150點（無移動）", "mode": "fixed", "sl_pts": 150},
        {"label": "2. 固定停損 300點＋賺250回吐120", "mode": "fixed", "sl_pts": 300, "trig_pts": 250, "back_pts": 120},
        {"label": "3. 動態 min(0.6*ATR3, 500) 無移動", "mode": "atr", "sl_mult": 0.6, "sl_cap": 500},
        {"label": "4. 動態 ATR3＋保本0.45x＋移動0.9x/0.45x", "mode": "atr", "sl_mult": 0.6, "sl_cap": 500, "be_mult": 0.45, "trig_mult": 0.9, "back_mult": 0.45}
    ]

    # 策略 ⑥（3日全天候空）
    s6_meta = [
        {"date": daily.iloc[i + 1]["date"], "atr_3": daily.iloc[i]["atr_3"], "slice": daily.iloc[i + 1:i + 4]}
        for i in range(20, len(daily) - 3)
        if daily.iloc[i]["bias_ma20"] < 0 and daily.iloc[i]["foreign_3d_yi"] < 0 and daily.iloc[i]["foreign_yi"] < 0 and daily.iloc[i]["bias_ma5"] < 0.8
    ]
    s6_cfgs = [
        {"label": "1. 固定停損 200點（無移動）", "mode": "fixed", "sl_pts": 200},
        {"label": "2. 固定停損 500點（無移動）", "mode": "fixed", "sl_pts": 500},
        {"label": "3. 動態 min(0.8*ATR3, 600) 無移動", "mode": "atr", "sl_mult": 0.8, "sl_cap": 600},
        {"label": "4. 動態 ATR3＋超寬鬆移動(賺1.8x回吐0.9x/無保本)", "mode": "atr", "sl_mult": 0.8, "sl_cap": 600, "trig_mult": 1.8, "back_mult": 0.9}
    ]

    lines = [
        "⚔️ <b>【固定點數停損 vs 近3日ATR動態風控 正面對決】</b>",
        "（日盤＋夜盤全天候 5 年實測｜100萬淨值 1.5% 風險動態微台口數）",
        "━━━━━━━━━━━━━━━━━━",
        f"⚡ <b>策略⑦：法人賣超100億＋正價差空（1日・{len(s7_meta)}次）</b>",
        *[run_cfg(s7_meta, "short", c) for c in s7_cfgs],
        "━━━━━━━━━━━━━━━━━━",
        f"🌊 <b>策略⑥：外資誘多波段空（3日・{len(s6_meta)}次）</b>",
        *[run_cfg(s6_meta, "short", c) for c in s6_cfgs]
    ]

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="固定vs動態ATR對決報告")


if __name__ == "__main__":
    run_comparison()
