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

ACCOUNT_EQUITY = 1_000_000  # 淨值 100 萬台幣
RISK_PER_TRADE_PCT = 0.015  # 單筆最大風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10        # 微台指每點 10 元


def is_third_wednesday(dt_obj):
    """判斷是否為台指期月結算日（每月第三個星期三）"""
    if dt_obj.weekday() != 2:
        return False
    return 15 <= dt_obj.day <= 21


def load_full_session_tx(start_date, end_date):
    """整合台指期日盤+夜盤（15:00~隔日13:45）完整交易日結構"""
    print("📥 正在載入台指期日盤+夜盤歷史資料、VIX恐慌指標與三大法人數據...")

    # 1. 抓取 FinMind 台指期日盤與夜盤（after_market）完整數據作為基準骨幹
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty:
        raise RuntimeError("無法從 FinMind 取得台指期資料")

    for col in ["open", "max", "min", "close", "volume"]:
        if col in tx_raw.columns:
            tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0].copy()

    # 分離日盤 (position) 與夜盤 (after_market)
    if "trading_session" in tx_raw.columns:
        day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
    else:
        day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        night_df = pd.DataFrame()

    day_df = day_df.sort_values("date").reset_index(drop=True)
    if not night_df.empty:
        night_map = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index")
    else:
        night_map = {}

    # 2. 讀取本地 1 分 K 快取（若包含夜盤則自動融合，並印出實際欄位確認）
    bars_by_session = {}
    if os.path.exists(TX_1M_CACHE_PATH):
        m_df = pd.read_parquet(TX_1M_CACHE_PATH)
        if isinstance(m_df.index, pd.DatetimeIndex) or m_df.index.name in ["date", "datetime", "time"]:
            m_df = m_df.reset_index()
        print(f"📂 本地 1 分 K 欄位：{list(m_df.columns)}，總筆數：{len(m_df):,}")

        cols_lower = {c.lower(): c for c in m_df.columns}
        dt_col = next((cols_lower[k] for k in ["datetime", "date", "timestamp", "ts"] if k in cols_lower), m_df.columns[0])
        if "time" in cols_lower and "date" in cols_lower:
            dt_series = pd.to_datetime(m_df[cols_lower["date"]].astype(str) + " " + m_df[cols_lower["time"]].astype(str), errors="coerce")
        else:
            dt_series = pd.to_datetime(m_df[dt_col], errors="coerce")

        m_df["dt"] = dt_series
        m_df = m_df.dropna(subset=["dt"]).sort_values("dt").reset_index(drop=True)
        for col in ["open", "max", "min", "close"]:
            c_act = cols_lower.get(col, cols_lower.get("high" if col == "max" else "low" if col == "min" else col, col))
            if c_act in m_df.columns:
                m_df[col] = m_df[c_act].apply(sfloat)

        # 將 15:00 以後的夜盤歸屬到「下一個交易日」的完整 Session
        # 簡化對齊：依日期分組並保留日盤+夜盤高低點
        m_df["d_str"] = m_df["dt"].dt.strftime("%Y-%m-%d")
        m_df["h_int"] = m_df["dt"].dt.hour
        for d_str, grp in m_df.groupby("d_str"):
            bars_by_session[d_str] = grp[["open", "max", "min", "close", "h_int"]].to_dict("records")

    # 3. 合成「日盤 + 前一晚夜盤」全天候交易日高低點（確保睡覺時的夜盤波動 100% 計入）
    full_rows = []
    dates_list = day_df["date"].tolist()
    for idx, row in day_df.iterrows():
        d_str = str(row["date"])
        prev_d_str = str(dates_list[idx - 1]) if idx > 0 else ""
        # 前一個交易日傍晚 15:00 開盤的夜盤，屬於今日完整交易日的前半段
        n_bar = night_map.get(prev_d_str)

        sess_open = n_bar["open"] if n_bar and n_bar["open"] > 0 else row["open"]
        sess_high = max(row["max"], n_bar["max"]) if n_bar and n_bar["max"] > 0 else row["max"]
        sess_low = min(row["min"], n_bar["min"]) if n_bar and n_bar["min"] > 0 else row["min"]
        sess_close = row["close"]

        dt_obj = datetime.strptime(d_str, "%Y-%m-%d")
        full_rows.append({
            "date": d_str,
            "open": sess_open,
            "max": sess_high,
            "min": sess_low,
            "close": sess_close,
            "day_open": row["open"],
            "day_max": row["max"],
            "day_min": row["min"],
            "night_open": n_bar["open"] if n_bar else row["open"],
            "night_max": n_bar["max"] if n_bar else row["max"],
            "night_min": n_bar["min"] if n_bar else row["min"],
            "night_close": n_bar["close"] if n_bar else row["open"],
            "is_settlement": is_third_wednesday(dt_obj),
            "is_wednesday": dt_obj.weekday() == 2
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
    # 波動率恐慌倍數（近3日波動 / 近20日均波動，類 VIX 恐慌指標）
    daily["vol_panic_ratio"] = daily["atr_3"] / daily["atr_20"].replace(0, np.nan)
    daily["ret_1d"] = (daily["close"] - prev_c) / prev_c * 100.0
    daily["ret_3d"] = (daily["close"] - daily["close"].shift(3)) / daily["close"].shift(3) * 100.0
    daily["ma5"] = daily["close"].rolling(5).mean()
    daily["ma20"] = daily["close"].rolling(20).mean()
    daily["bias_ma5"] = (daily["close"] - daily["ma5"]) / daily["ma5"] * 100.0
    daily["bias_ma20"] = (daily["close"] - daily["ma20"]) / daily["ma20"] * 100.0

    # 4. 抓加權指數與三大法人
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


def simulate_full_session_trade(
    df_slice,
    direction,
    hard_stop_pts,
    be_trigger_pts=None,
    be_lock_pts=20.0,
    trail_trigger_pts=None,
    trail_giveback_pts=None,
    cost_pts=6.0
):
    """模擬包含「夜盤 + 日盤」全時段的動態停損與移動停利"""
    is_long = direction == "long"
    entry_price = float(df_slice.iloc[0]["open"])  # 夜盤 15:00 開盤進場（全天候自動化）
    current_sl = hard_stop_pts
    best_profit = 0.0
    trail_active = False

    for idx in range(len(df_slice)):
        row = df_slice.iloc[idx]
        # 將單一全天候交易日拆為「夜盤段」與「日盤段」兩段精細路徑檢查
        segments = [
            (row["night_open"], row["night_max"], row["night_min"], row["night_close"]),
            (row["day_open"], row["day_max"], row["day_min"], row["close"])
        ]

        for s_open, s_hi, s_lo, s_cl in segments:
            # 1. 檢查開盤跳空是否直接穿過停損線
            open_pnl = (s_open - entry_price) if is_long else (entry_price - s_open)
            if open_pnl <= -current_sl:
                return round(open_pnl - cost_pts, 1)

            # 2. 檢查該時段極端高低點是否觸發停損或移動停利
            worst_pnl = (s_lo - entry_price) if is_long else (entry_price - s_hi)
            best_pnl = (s_hi - entry_price) if is_long else (entry_price - s_lo)

            if worst_pnl <= -current_sl:
                return round(-current_sl - cost_pts, 1)

            if best_pnl > best_profit:
                best_profit = best_pnl

            if be_trigger_pts is not None and best_profit >= be_trigger_pts:
                current_sl = min(current_sl, -be_lock_pts)

            if trail_trigger_pts is not None and trail_giveback_pts is not None:
                if best_profit >= trail_trigger_pts:
                    trail_active = True
                if trail_active:
                    locked = best_profit - trail_giveback_pts
                    current_sl = min(current_sl, -locked)

        # 最後一日日盤收盤平倉
        if idx == len(df_slice) - 1:
            final_cl = float(row["close"])
            raw_pnl = (final_cl - entry_price) if is_long else (entry_price - final_cl)
            return round(raw_pnl - cost_pts, 1)

    return 0.0


def run_all_session_study():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    daily = load_full_session_tx(start_str, end_str)
    all_dates = daily["date"].tolist()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT  # 15,000 元

    def eval_strategy(trades_meta, direction, sl_mult, sl_cap, trig_mult, back_mult, be_mult=None):
        pts_list = []
        ntd_list = []
        dates_used = []
        for meta in trades_meta:
            atr3 = meta["atr_3"]
            # 核心公式：min(ATR_3 * 倍率, 上限點數)，並設最低 80 點防雜訊
            dyn_sl = float(np.clip(min(atr3 * sl_mult, sl_cap), 80.0, sl_cap))
            trig_p = atr3 * trig_mult if trig_mult else None
            back_p = atr3 * back_mult if back_mult else None
            be_p = atr3 * be_mult if be_mult else None

            pts = simulate_full_session_trade(
                meta["slice"],
                direction=direction,
                hard_stop_pts=dyn_sl,
                be_trigger_pts=be_p,
                be_lock_pts=20.0,
                trail_trigger_pts=trig_p,
                trail_giveback_pts=back_p,
                cost_pts=6.0
            )
            # 100萬淨值波動度等風險口數換算（微台指 TMF 10元/點）
            tmf_lots = max(1, int(risk_budget_ntd // (dyn_sl * TMF_POINT_VALUE)))
            pts_list.append(pts)
            ntd_list.append(pts * TMF_POINT_VALUE * tmf_lots)
            dates_used.append(meta["date"])

        if not pts_list:
            return None
        s_pts = pd.Series(pts_list, index=dates_used)
        s_ntd = pd.Series(ntd_list, index=dates_used)
        mdd_pts, worst_pts, pf, sharpe, payoff = calc_risk_metrics(s_pts, all_dates)
        mdd_ntd, _, _, _, _ = calc_risk_metrics(s_ntd, all_dates)
        wr = round(float((s_pts > 0).mean() * 100), 1)
        avg_pts = round(float(s_pts.mean()), 1)
        tot_ntd = int(round(float(s_ntd.sum()), 0))
        return {
            "cnt": len(s_pts), "wr": wr, "payoff": payoff, "avg_pts": avg_pts,
            "pf": pf, "sharpe": sharpe, "mdd_pts": int(round(mdd_pts)),
            "tot_ntd": tot_ntd, "mdd_ntd": int(round(mdd_ntd))
        }

    # 1. 策略⑦：法人賣超>100億＋正價差（含夜盤+日盤全時段空，1日）
    s7_meta = []
    for i in range(5, len(daily) - 1):
        r = daily.iloc[i]
        if r["inst_total_yi"] < -100.0 and r["basis_pct"] > 0.15:
            s7_meta.append({"date": daily.iloc[i + 1]["date"], "atr_3": r["atr_3"], "slice": daily.iloc[i + 1:i + 2]})

    # 2. 策略⑥：外資誘多波段空（含夜盤+日盤全時段，抱3日）
    s6_meta = []
    for i in range(20, len(daily) - 3):
        r = daily.iloc[i]
        if r["bias_ma20"] < 0 and r["foreign_3d_yi"] < 0 and r["foreign_yi"] < 0 and r["bias_ma5"] < 0.8:
            s6_meta.append({"date": daily.iloc[i + 1]["date"], "atr_3": r["atr_3"], "slice": daily.iloc[i + 1:i + 4]})

    # 3. 新策略⑧：【VIX 恐慌極限反轉做多】（波動率暴增 > 1.65倍20日均波動 且 近3日大跌 > 3.5%，夜盤進場抱3日多）
    s8_vix_meta = []
    for i in range(20, len(daily) - 3):
        r = daily.iloc[i]
        if r["vol_panic_ratio"] >= 1.65 and r["ret_3d"] <= -3.5:
            s8_vix_meta.append({"date": daily.iloc[i + 1]["date"], "atr_3": r["atr_3"], "slice": daily.iloc[i + 1:i + 4]})

    # 4. 新策略⑨：【台指期結算日 Gamma 動能策略】（月結算日當天，順著前一日法人與均線趨勢全天候操作）
    s9_settle_long = []
    s9_settle_short = []
    for i in range(20, len(daily) - 1):
        nxt = daily.iloc[i + 1]
        r = daily.iloc[i]
        if nxt["is_settlement"]:
            if r["bias_ma20"] > 0 and r["foreign_yi"] > 0:
                s9_settle_long.append({"date": nxt["date"], "atr_3": r["atr_3"], "slice": daily.iloc[i + 1:i + 2]})
            elif r["bias_ma20"] < 0 and r["foreign_yi"] < 0:
                s9_settle_short.append({"date": nxt["date"], "atr_3": r["atr_3"], "slice": daily.iloc[i + 1:i + 2]})

    r7_base = eval_strategy(s7_meta, "short", sl_mult=0.6, sl_cap=500, trig_mult=None, back_mult=None)
    r7_atr = eval_strategy(s7_meta, "short", sl_mult=0.6, sl_cap=500, trig_mult=0.9, back_mult=0.45, be_mult=0.45)

    r6_base = eval_strategy(s6_meta, "short", sl_mult=0.8, sl_cap=600, trig_mult=None, back_mult=None)
    r6_atr = eval_strategy(s6_meta, "short", sl_mult=0.8, sl_cap=600, trig_mult=1.3, back_mult=0.65, be_mult=0.6)

    r8_vix = eval_strategy(s8_vix_meta, "long", sl_mult=0.8, sl_cap=600, trig_mult=1.4, back_mult=0.7, be_mult=0.6)
    r9_long = eval_strategy(s9_settle_long, "long", sl_mult=0.6, sl_cap=500, trig_mult=0.9, back_mult=0.45)
    r9_short = eval_strategy(s9_settle_short, "short", sl_mult=0.6, sl_cap=500, trig_mult=0.9, back_mult=0.45)

    def fmt_line(title, r):
        if not r:
            return f"• <b>{title}</b>：樣本不足"
        return (
            f"• <b>{title}</b>（{r['cnt']}次）\n"
            f"   勝率 <b>{r['wr']}%</b>｜賺賠比 {r['payoff']}:1｜均 <b>{r['avg_pts']:+.1f}點</b>｜夏普 <b>{r['sharpe']}</b>\n"
            f"   💰 100萬淨值微台動態倉位：累計 <b>{r['tot_ntd']:+,}元</b>｜最大回撤 <b>-{r['mdd_ntd']:,}元</b>"
        )

    report = [
        "🌙☀️ <b>【台指期日盤＋夜盤全天候 5 年實測報告】</b>",
        "（含睡覺時夜盤跳空與掃停損・100萬淨值 1.5% 動態微台口數）",
        "━━━━━━━━━━━━━━━━━━",
        "⚡ <b>一、策略⑦：法人賣超100億＋正價差空（夜盤+日盤1日）</b>",
        fmt_line("無移動停利（僅 min(0.6*ATR3, 500) 硬停損）", r7_base),
        fmt_line("啟用保本＋ATR3 動態移動停利", r7_atr),
        "━━━━━━━━━━━━━━━━━━",
        "🌊 <b>二、策略⑥：外資誘多波段空（夜盤+日盤3日）</b>",
        fmt_line("無移動停利（僅 min(0.8*ATR3, 600) 硬停損）", r6_base),
        fmt_line("啟用保本＋ATR3 動態移動停利", r6_atr),
        "━━━━━━━━━━━━━━━━━━",
        "😱 <b>三、新因子驗證：VIX 波動率恐慌極限反轉做多（抱3日）</b>",
        fmt_line("恐慌波動 ≥1.65倍＋3日急跌>3.5% 夜盤抄底多", r8_vix),
        "━━━━━━━━━━━━━━━━━━",
        "📅 <b>四、新因子驗證：台指期月結算日（第三個週三）順勢策略</b>",
        fmt_line("結算日偏多順勢（夜盤+日盤）", r9_long),
        fmt_line("結算日偏空順勢（夜盤+日盤）", r9_short)
    ]

    msg = "\n".join(report)
    print(msg.replace("<b>", "").replace("</b>", ""))
    send_telegram_text(msg, label="台指期日夜盤全天候實測")


if __name__ == "__main__":
    run_all_session_study()
