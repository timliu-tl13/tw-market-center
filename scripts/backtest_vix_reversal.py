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


def load_vix_tx_data(start_date, end_date):
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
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
            "date": d_str, "open": sess_open, "max": sess_high, "min": sess_low, "close": row["close"],
            "day_open": row["open"], "day_max": row["max"], "day_min": row["min"],
            "night_open": n_bar["open"] if n_bar else row["open"],
            "night_max": n_bar["max"] if n_bar else row["max"],
            "night_min": n_bar["min"] if n_bar else row["min"]
        })

    daily = pd.DataFrame(full_rows)
    prev_c = daily["close"].shift(1)
    tr = pd.concat([daily["max"] - daily["min"], (daily["max"] - prev_c).abs(), (daily["min"] - prev_c).abs()], axis=1).max(axis=1)
    daily["atr_3"] = tr.rolling(3).mean().shift(1).fillna(250.0)
    daily["atr_20"] = tr.rolling(20).mean().shift(1).fillna(220.0)
    daily["vol_panic"] = daily["atr_3"] / daily["atr_20"].replace(0, np.nan)
    daily["ret_3d"] = (daily["close"] - daily["close"].shift(3)) / daily["close"].shift(3) * 100.0
    daily["is_red_k"] = daily["close"] > daily["day_open"]
    daily["no_new_low"] = daily["day_min"] > daily["day_min"].shift(1)

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        daily = daily.merge(f_s, on="date", how="left")
    else:
        daily["foreign_yi"] = 0.0
    daily["foreign_yi"] = daily["foreign_yi"].fillna(0.0)
    return daily


def run_vix_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    daily = load_vix_tx_data(start_str, end_str)
    all_dates = daily["date"].tolist()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT

    # 前一日處於恐慌高波動狀態，今日出現右側止跌確認
    panic_yesterday = (daily["vol_panic"].shift(1) >= 1.50) & (daily["ret_3d"].shift(1) <= -2.5)

    variants = [
        ("1. 恐慌次日不再破前低（右側止跌做多抱3日）", panic_yesterday & daily["no_new_low"]),
        ("2. 恐慌次日日盤收紅K反攻（做多抱3日）", panic_yesterday & daily["is_red_k"]),
        ("3. 恐慌次日外資賣壓縮手（foreign_yi > -50億）", panic_yesterday & (daily["foreign_yi"] > -50.0)),
        ("4. 雙重確認：不破前低 ＋ 收紅K（做多抱3日）", panic_yesterday & daily["no_new_low"] & daily["is_red_k"])
    ]

    lines = [
        "😱 <b>【VIX 波動率恐慌極限・右側止跌抄底 5 年全天候實測】</b>",
        "（解決左側接飛刀問題，確認止跌後夜盤進場抱 3 日・100萬動態微台）",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for label, mask in variants:
        pts_list, ntd_list, d_used = [], [], []
        for i in daily.index[mask].tolist():
            if i + 3 >= len(daily):
                continue
            atr3 = float(daily.iloc[i]["atr_3"])
            dyn_sl = float(np.clip(min(atr3 * 0.8, 600.0), 80.0, 600.0))
            entry_p = float(daily.iloc[i + 1]["open"])
            sl_p = dyn_sl
            best_p = 0.0
            exit_raw = None

            for step in range(1, 4):
                row = daily.iloc[i + step]
                for s_o, s_hi, s_lo in [(row["night_open"], row["night_max"], row["night_min"]), (row["day_open"], row["day_max"], row["day_min"])]:
                    if (s_o - entry_p) <= -sl_p:
                        exit_raw = s_o - entry_p
                        break
                    if (s_lo - entry_p) <= -sl_p:
                        exit_raw = -sl_p
                        break
                    best_p = max(best_p, s_hi - entry_p)
                    if best_p >= atr3 * 1.4:
                        sl_p = min(sl_p, -(best_p - atr3 * 0.7))
                if exit_raw is not None:
                    break
            if exit_raw is None:
                exit_raw = float(daily.iloc[i + 3]["close"]) - entry_p

            net_pts = round(exit_raw - 6.0, 1)
            lots = max(1, int(risk_budget_ntd // (dyn_sl * TMF_POINT_VALUE)))
            pts_list.append(net_pts)
            ntd_list.append(net_pts * TMF_POINT_VALUE * lots)
            d_used.append(daily.iloc[i + 1]["date"])

        if not pts_list:
            lines.append(f"• <b>{label}</b>：樣本不足")
            continue
        s_pts = pd.Series(pts_list, index=d_used)
        s_ntd = pd.Series(ntd_list, index=d_used)
        _, _, pf, sharpe, payoff = calc_risk_metrics(s_pts, all_dates)
        mdd_ntd, _, _, _, _ = calc_risk_metrics(s_ntd, all_dates)
        lines.append(
            f"• <b>{label}</b>（{len(s_pts)}次）\n"
            f"   勝率 <b>{round(float((s_pts > 0).mean() * 100), 1)}%</b>｜賺賠比 {payoff}:1｜均 <b>{round(float(s_pts.mean()), 1):+.1f}點</b>｜夏普 <b>{sharpe}</b>\n"
            f"   💰 100萬淨值微台：累計 <b>{int(round(s_ntd.sum())):+,}元</b>｜MDD <b>-{int(round(mdd_ntd)):,}元</b>"
        )

    msg = "\n".join(lines)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="VIX恐慌右側止跌抄底實測")


if __name__ == "__main__":
    run_vix_study()
