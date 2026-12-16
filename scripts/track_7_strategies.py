import os
import sys
import json
import time
from datetime import datetime, timedelta
import requests
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    get_stock_universe,
    compute_stock_features_for_code,
    send_telegram_text,
    DASHBOARD_DATA_PATH
)

LEDGER_PATH = "data/live_7_strategies_ledger.json"
REGIME_PATH = "public/market_regime_backtest.json"


def load_ledger():
    if os.path.exists(LEDGER_PATH):
        try:
            with open(LEDGER_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    data.setdefault("open_positions", [])
                    data.setdefault("closed_trades", [])
                    data.setdefault("pending_signals", [])
                    return data
        except Exception:
            pass
    return {
        "updated_at": "",
        "pending_signals": [],   # 今日盤後選出、預計明日(T+1)開盤進場之訊號
        "open_positions": [],    # 已進場持有中之模擬部位
        "closed_trades": []      # 已出場結算之歷史模擬交易
    }


def save_ledger(ledger):
    os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)


def get_stock_name_map():
    name_map = {}
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
                for k, v in d.get("all_quotes", {}).items():
                    name_map[str(k)] = str(v.get("n", ""))
                for s in d.get("v7_stocks", []):
                    name_map[str(s.get("c", ""))] = str(s.get("n", ""))
        except Exception:
            pass
    return name_map


def get_today_regime():
    if os.path.exists(REGIME_PATH):
        try:
            with open(REGIME_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
                t = d.get("today", {})
                return int(t.get("score", 4)), bool(t.get("tpex_below_ma20", True))
        except Exception:
            pass
    return 4, True


def fetch_recent_stock_df(codes, days=120):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
    frames = []
    for code in codes:
        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=start_str, end_date=end_str)
        if p_df.empty:
            continue
        inst_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=start_str, end_date=end_str)
        if not inst_df.empty:
            inst_df["net_lots"] = (inst_df["buy"].apply(sfloat) - inst_df["sell"].apply(sfloat)) / 1000.0
            f_d = inst_df[inst_df["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["net_lots"].sum()
            t_d = inst_df[inst_df["name"] == "Investment_Trust"].groupby("date")["net_lots"].sum()
            p_df["foreign_lots"] = p_df["date"].map(f_d).fillna(0.0)
            p_df["trust_lots"] = p_df["date"].map(t_d).fillna(0.0)
        else:
            p_df["foreign_lots"] = 0.0
            p_df["trust_lots"] = 0.0

        # 保留最後一列（最新交易日，即使尚無 next_open 也要保留）
        p_df = p_df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        for col in ["open", "max", "min", "close", "Trading_Volume", "Trading_money"]:
            p_df[col] = p_df[col].apply(sfloat)
        p_df = p_df[p_df["close"] > 0].copy()
        if len(p_df) < 65:
            continue

        p_df["code"] = code
        p_df["vol_lots"] = p_df["Trading_Volume"] / 1000.0
        p_df["prev_close"] = p_df["close"].shift(1)
        p_df["ret_1d"] = (p_df["close"] - p_df["prev_close"]) / p_df["prev_close"] * 100.0
        p_df["range_pct"] = (p_df["max"] - p_df["min"]) / p_df["prev_close"] * 100.0
        p_df["upper_shadow_pct"] = (p_df["max"] - p_df[["open", "close"]].max(axis=1)) / p_df["prev_close"] * 100.0
        p_df["ma20"] = p_df["close"].rolling(20).mean()
        p_df["ma60"] = p_df["close"].rolling(60).mean()
        p_df["bias_ma20"] = (p_df["close"] - p_df["ma20"]) / p_df["ma20"] * 100.0
        p_df["bias_ma60"] = (p_df["close"] - p_df["ma60"]) / p_df["ma60"] * 100.0
        p_df["vol_ma5"] = p_df["vol_lots"].rolling(5).mean()
        p_df["vol_ma20"] = p_df["vol_lots"].rolling(20).mean()
        p_df["vr1"] = p_df["vol_lots"] / p_df["vol_lots"].shift(1).replace(0, np.nan)
        p_df["vr5"] = p_df["vol_lots"] / p_df["vol_ma5"].replace(0, np.nan)
        p_df["trust_3d_lots"] = p_df["trust_lots"].rolling(3).sum()
        p_df["foreign_3d_lots"] = p_df["foreign_lots"].rolling(3).sum()
        p_df["is_limit_up"] = (p_df["ret_1d"] >= 9.5).astype(int)
        p_df["prev_limit_up"] = p_df["is_limit_up"].shift(1).fillna(0).astype(int)
        p_df["upper_shadow_ratio"] = np.where(p_df["range_pct"] > 0, p_df["upper_shadow_pct"] / p_df["range_pct"], 0.0)
        p_df["vol_contraction_3d"] = p_df["vol_lots"].rolling(3).mean() / p_df["vol_ma20"].replace(0, np.nan)
        p_df["atr10_pct"] = p_df["range_pct"].rolling(10).mean().fillna(3.0)
        frames.append(p_df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_recent_tx_df(days=120):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
    tx = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx.empty:
        return pd.DataFrame()
    if "trading_session" in tx.columns:
        tx = tx[tx["trading_session"] == "position"]
    tx["vol_n"] = tx["volume"].apply(sfloat)
    tx = tx.sort_values("vol_n", ascending=False).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    for col in ["open", "max", "min", "close"]:
        tx[col] = tx[col].apply(sfloat)

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        taiex = taiex.sort_values("date").drop_duplicates("date")
        tx = tx.merge(taiex[["date", "idx_c"]], on="date", how="left")
        tx["basis_pct"] = (tx["close"] - tx["idx_c"]) / tx["idx_c"] * 100.0
    else:
        tx["basis_pct"] = 0.0

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tot_s = inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi")
        f_s = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi")
        tx = tx.merge(tot_s, on="date", how="left").merge(f_s, on="date", how="left")
    else:
        tx["inst_total_yi"] = 0.0
        tx["foreign_yi"] = 0.0

    tx["inst_total_yi"] = tx["inst_total_yi"].fillna(0.0)
    tx["foreign_yi"] = tx["foreign_yi"].fillna(0.0)
    tx["foreign_3d_yi"] = tx["foreign_yi"].rolling(3).sum()
    tx["ma5"] = tx["close"].rolling(5).mean()
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["bias_ma5"] = (tx["close"] - tx["ma5"]) / tx["ma5"] * 100.0
    return tx


def run_daily_7_tracker():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"📡 啟動【7 大主力策略每日進出場與虛擬帳本追蹤引擎】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    name_map = get_stock_name_map()
    regime_score, tpex_below_ma20 = get_today_regime()

    universe = get_stock_universe()
    sdf = fetch_recent_stock_df(universe, days=120)
    tx = fetch_recent_tx_df(days=120)

    if sdf.empty and tx.empty:
        print("⚠️ 無法取得今日行情資料，結束追蹤。")
        return

    latest_date = str(sdf["date"].max()) if not sdf.empty else str(tx["date"].max())
    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")

    # 建立今日報價查詢字典
    stock_today = {}
    if not sdf.empty:
        for _, r in sdf[sdf["date"] == latest_date].iterrows():
            stock_today[str(r["code"])] = r.to_dict()

    tx_today = None
    if not tx.empty and latest_date in tx["date"].values:
        tx_today = tx[tx["date"] == latest_date].iloc[-1].to_dict()

    entered_today_msgs = []
    exited_today_msgs = []
    holding_msgs = []

    # =========================================================================
    # 步驟 1：處理昨日盤後產生的 pending_signals -> 確認今日(T+1)開盤是否進場
    # =========================================================================
    remaining_pending = []
    for sig in ledger["pending_signals"]:
        if sig.get("signal_date") == latest_date:
            remaining_pending.append(sig)
            continue

        code = sig["code"]
        is_fut = sig["asset"] == "futures"
        if is_fut and tx_today:
            prev_c = sig["signal_close"]
            open_p = tx_today["open"]
            gap_pct = (open_p - prev_c) / prev_c * 100.0

            # ⑥ 外資誘多波段空需滿足今日開高 0% ~ +1.5% 才觸發進場
            if sig["strat_id"] == "S6" and not (0.0 <= gap_pct <= 1.5):
                continue

            pos = {
                "id": f"{sig['strat_id']}_{latest_date}_{code}",
                "strat_id": sig["strat_id"],
                "strat_name": sig["strat_name"],
                "asset": "futures",
                "code": "TX",
                "name": "台指期",
                "direction": sig["direction"],
                "entry_date": latest_date,
                "entry_price": open_p,
                "hold_days": sig["hold_days"],
                "days_held": 0,
                "stop_pts": sig.get("stop_pts", 150.0)
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> 台指期 ({sig['direction']})｜開盤進場 <b>{open_p:,.0f}</b>（預計抱 {sig['hold_days']} 日）"
            )
        elif (not is_fut) and code in stock_today:
            q = stock_today[code]
            open_p = q["open"]
            prev_c = sig["signal_close"]
            gap_pct = (open_p - prev_c) / prev_c * 100.0

            # ① 打黑K v5.0 需開高 1%~4.5% 且量縮才進場
            if sig["strat_id"] == "S1":
                if not (0.5 <= gap_pct <= 5.5 and q["vr1"] <= 0.85):
                    continue

            pos = {
                "id": f"{sig['strat_id']}_{latest_date}_{code}",
                "strat_id": sig["strat_id"],
                "strat_name": sig["strat_name"],
                "asset": "stock",
                "code": code,
                "name": sig.get("name") or name_map.get(code, code),
                "direction": sig["direction"],
                "entry_date": latest_date,
                "entry_price": open_p,
                "hold_days": sig["hold_days"],
                "days_held": 0,
                "stop_pct": sig.get("stop_pct", -4.5)
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> {code} {pos['name']} ({sig['direction']})｜開盤進場 <b>{open_p:.2f}</b>（抱 {sig['hold_days']} 日）"
            )

    ledger["pending_signals"] = remaining_pending

    # =========================================================================
    # 步驟 2：檢查所有 open_positions 今日收盤是否「觸發停損」或「抱滿 N 日到期出場」
    # =========================================================================
    still_open = []
    for pos in ledger["open_positions"]:
        # 若今日剛進場且持有期為 1 日（當沖/隔日沖），今日收盤即算第 1 日到期出場
        if pos["entry_date"] == latest_date:
            pos["days_held"] = 1
        else:
            pos["days_held"] = int(pos.get("days_held", 0)) + 1

        is_fut = pos["asset"] == "futures"
        is_long = pos["direction"] == "做多"

        if is_fut and tx_today:
            close_p = tx_today["close"]
            worst_p = tx_today["min"] if is_long else tx_today["max"]
            intra_dd = (worst_p - pos["entry_price"]) if is_long else (pos["entry_price"] - worst_p)
            stop_pts = float(pos.get("stop_pts", 150.0))

            hit_stop = intra_dd <= -stop_pts
            hit_time = pos["days_held"] >= pos["hold_days"]

            if hit_stop or hit_time:
                raw_pts = -stop_pts if hit_stop else ((close_p - pos["entry_price"]) if is_long else (pos["entry_price"] - close_p))
                net_pts = round(raw_pts - 6.0, 1)
                reason = "觸發硬停損" if hit_stop else f"抱滿{pos['hold_days']}日到期平倉"
                record = {
                    **pos,
                    "exit_date": latest_date,
                    "exit_price": close_p,
                    "net_pnl": net_pts,
                    "unit": "點",
                    "exit_reason": reason
                }
                ledger["closed_trades"].append(record)
                exited_today_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> 台指期 ({reason})：進 {pos['entry_price']:,.0f} ➔ 出 {close_p:,.0f}｜<b>{net_pts:+.1f} 點</b>"
                )
            else:
                unreal_pts = round(((close_p - pos["entry_price"]) if is_long else (pos["entry_price"] - close_p)) - 6.0, 1)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> 台指期（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:,.0f}｜現價 {close_p:,.0f}（浮動 <b>{unreal_pts:+.1f} 點</b>）"
                )

        elif (not is_fut) and pos["code"] in stock_today:
            q = stock_today[pos["code"]]
            close_p = q["close"]
            worst_p = q["min"] if is_long else q["max"]
            intra_ret = ((worst_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - worst_p) / pos["entry_price"] * 100.0)
            stop_pct = float(pos.get("stop_pct", -4.5))

            hit_stop = intra_ret <= stop_pct
            hit_time = pos["days_held"] >= pos["hold_days"]

            if hit_stop or hit_time:
                raw_pct = stop_pct if hit_stop else (((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0))
                net_pct = round(raw_pct - 0.25, 2)
                reason = "觸發停損" if hit_stop else f"抱滿{pos['hold_days']}日到期出場"
                record = {
                    **pos,
                    "exit_date": latest_date,
                    "exit_price": close_p,
                    "net_pnl": net_pct,
                    "unit": "%",
                    "exit_reason": reason
                }
                ledger["closed_trades"].append(record)
                exited_today_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({reason})：進 {pos['entry_price']:.2f} ➔ 出 {close_p:.2f}｜<b>{net_pct:+.2f}%</b>"
                )
            else:
                unreal_pct = round((((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0)) - 0.25, 2)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']}（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:.2f}｜現價 {close_p:.2f}（浮動 <b>{unreal_pct:+.2f}%</b>）"
                )
        else:
            still_open.append(pos)

    ledger["open_positions"] = still_open

    # =========================================================================
    # 步驟 3：掃描今日盤後最新數據 -> 產生明日(T+1)開盤進場訊號清單
    # =========================================================================
    new_signals = []
    month_num = dt_latest.month
    day_num = dt_latest.day

    # 3A. 從 dashboard_data 抓取 ① 打黑K v5.0 候選股
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
                for s in dash.get("v7_stocks", []):
                    c = str(s.get("c", ""))
                    if s.get("isBlackKPrime") and not s.get("news_risk"):
                        new_signals.append({
                            "strat_id": "S1", "strat_name": "① 隔日打黑K v5.0",
                            "asset": "stock", "code": c, "name": s.get("n", c),
                            "direction": "放空", "hold_days": 1, "stop_pct": -4.0,
                            "signal_date": latest_date, "signal_close": float(s.get("p", 0)),
                            "note": "明早09:15量縮≤0.85x且開高才空"
                        })
        except Exception:
            pass

    # 3B. 掃描 ② Wave_Long v1.0、③ Wave_Long v3.0、④ 除權息雙買、⑤ 營收前潛伏
    for code, r in stock_today.items():
        nm = name_map.get(code, code)
        c_px = float(r["close"])

        # ② Wave_Long v1.0
        if r["bias_ma20"] > 0 and r["bias_ma60"] > 0 and r["ret_1d"] > 2.0 and r["vr5"] >= 1.5:
            new_signals.append({
                "strat_id": "S2", "strat_name": "② Wave_Long v1.0",
                "asset": "stock", "code": code, "name": nm,
                "direction": "做多", "hold_days": 5, "stop_pct": -4.5,
                "signal_date": latest_date, "signal_close": c_px,
                "note": "雙均線帶量突破，明日開盤買進抱5日"
            })

        # ③ Wave_Long v3.0
        cond_v3_a = (r["vol_contraction_3d"] <= 0.85) and (r["vr1"] >= 1.6) and (1.5 <= r["ret_1d"] <= 7.5)
        cond_v3_b = (r["prev_limit_up"] == 1) and (r["upper_shadow_ratio"] <= 0.25) and (0 < r["ret_1d"] <= 6.5)
        if r["trust_3d_lots"] > 50 and (0 <= r["bias_ma20"] <= 15.0) and r["atr10_pct"] <= 6.0 and (cond_v3_a or cond_v3_b):
            new_signals.append({
                "strat_id": "S3", "strat_name": "③ Wave_Long v3.0",
                "asset": "stock", "code": code, "name": nm,
                "direction": "做多", "hold_days": 5, "stop_pct": -4.5,
                "signal_date": latest_date, "signal_close": c_px,
                "note": "投信認養＋量縮點火/漲停基因，明日開盤買進抱5日"
            })

        # ④ 除權息前土洋雙買（3~6月）
        if month_num in [3, 4, 5, 6]:
            if r["foreign_3d_lots"] > 100 and r["trust_3d_lots"] > 50 and r["vol_contraction_3d"] <= 0.90 and r["bias_ma20"] > 0 and r["bias_ma60"] > 0:
                new_signals.append({
                    "strat_id": "S4", "strat_name": "④ 除權息土洋雙買",
                    "asset": "stock", "code": code, "name": nm,
                    "direction": "做多", "hold_days": 5, "stop_pct": -4.5,
                    "signal_date": latest_date, "signal_close": c_px,
                    "note": "旺季土洋雙買量縮，明日開盤買進抱5日"
                })

        # ⑤ 營收公布前法人潛伏（每月1~8日）
        if 1 <= day_num <= 8:
            if r["foreign_3d_lots"] > 100 and r["trust_3d_lots"] > 30 and r["vol_contraction_3d"] <= 0.85 and r["bias_ma60"] > 0:
                new_signals.append({
                    "strat_id": "S5", "strat_name": "⑤ 營收前法人潛伏",
                    "asset": "stock", "code": code, "name": nm,
                    "direction": "做多", "hold_days": 5, "stop_pct": -4.5,
                    "signal_date": latest_date, "signal_close": c_px,
                    "note": "營收公布前法人量縮卡位，明日開盤買進抱5日"
                })

    # 3C. 掃描 ⑥ 台指期外資誘多波段空（體制 <= 8 分） & ⑦ 三大法人賣超>100億＋正價差隔日空
    if tx_today:
        c_tx = float(tx_today["close"])
        if regime_score <= 8 and tx_today["foreign_3d_yi"] < 0 and tx_today["foreign_yi"] < 0 and tx_today["bias_ma5"] < 0.8:
            sub_note = "櫃買破月線(100%滿額口數)" if tpex_below_ma20 else "櫃買月線上(50%輕倉口數)"
            new_signals.append({
                "strat_id": "S6", "strat_name": "⑥ 外資誘多波段空",
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 3, "stop_pts": 200.0,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"體制{regime_score}/16分＋{sub_note}，明早開高0%~1.5%放空抱3日"
            })

        if tx_today["inst_total_yi"] < -100.0 and tx_today["basis_pct"] > 0.15:
            new_signals.append({
                "strat_id": "S7", "strat_name": "⑦ 法人賣超正價差空",
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 1, "stop_pts": 150.0,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"三大法人賣超{tx_today['inst_total_yi']:.1f}億＋正價差{tx_today['basis_pct']:.2f}%，明日開盤放空當沖"
            })

    # 避免重複寫入同一天訊號
    existing_keys = {(x["strat_id"], x["signal_date"], x["code"]) for x in ledger["pending_signals"]}
    for s in new_signals:
        if (s["strat_id"], s["signal_date"], s["code"]) not in existing_keys:
            ledger["pending_signals"].append(s)

    ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    save_ledger(ledger)

    # =========================================================================
    # 步驟 4：組裝 7 策略累計績效統計並發送 Telegram 每日戰報
    # =========================================================================
    strat_catalog = [
        ("S1", "① 個股隔日打黑K v5.0", "%"),
        ("S2", "② Wave_Long v1.0", "%"),
        ("S3", "③ Wave_Long v3.0", "%"),
        ("S4", "④ 除權息土洋雙買", "%"),
        ("S5", "⑤ 營收前法人潛伏", "%"),
        ("S6", "⑥ 外資誘多波段空", "點"),
        ("S7", "⑦ 法人賣超正價差空", "點")
    ]
    summary_lines = []
    for sid, sname, unit in strat_catalog:
        trs = [t for t in ledger["closed_trades"] if t["strat_id"] == sid]
        if not trs:
            summary_lines.append(f"• {sname}：尚無已平倉紀錄（持續監控中）")
        else:
            cnt = len(trs)
            wins = sum(1 for t in trs if t["net_pnl"] > 0)
            wr = wins / cnt * 100.0
            tot = sum(t["net_pnl"] for t in trs)
            fmt_tot = f"{tot:+.1f} 點" if unit == "點" else f"{tot:+.2f}%"
            summary_lines.append(f"• <b>{sname}</b>：{cnt}筆｜勝率 <b>{wr:.0f}%</b>｜累計 <b>{fmt_tot}</b>")

    next_sig_lines = []
    for s in [x for x in ledger["pending_signals"] if x["signal_date"] == latest_date][:12]:
        label_target = "台指期 TX" if s["asset"] == "futures" else f"{s['code']} {s['name']}"
        next_sig_lines.append(f"• <b>[{s['strat_name']}]</b> {label_target}（{s['direction']}）➔ {s['note']}")

    report = [
        f"📡 <b>【7 大主力策略每日進出場＆模擬損益戰報】</b>（{latest_date}）",
        f"🧭 大盤體制：<b>{regime_score} / 16 分</b>",
        "━━━━━━━━━━━━━━━━━━",
        "<b>💰 一、今日到期／觸發出場結算（已實現損益）</b>",
        *(exited_today_msgs or ["• 今日無到期或觸發停損之出場部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>🚀 二、今日開盤新進場部位（T+1 執行）</b>",
        *(entered_today_msgs or ["• 今日開盤無新成交進場部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>📦 三、目前持有中部位（盤後浮動損益）</b>",
        *(holding_msgs or ["• 目前無持有中部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>🎯 四、明日開盤準備進場訊號（新觸發）</b>",
        *(next_sig_lines or ["• 今日盤後無符合條件之新觸發訊號"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>📊 五、7 大策略上線累計虛擬實盤總表</b>",
        *summary_lines
    ]

    send_telegram_text("\n".join(report), label="7大策略每日進出場戰報")
    print("🎉 7 大策略每日進出場追蹤完成！")


if __name__ == "__main__":
    run_daily_7_tracker()
