import os
import sys
import json
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    get_stock_universe,
    send_telegram_text,
    DASHBOARD_DATA_PATH
)

LEDGER_PATH = "data/live_7_strategies_ledger.json"
REGIME_PATH = "public/market_regime_backtest.json"

ACCOUNT_EQUITY = 1_000_000   # 淨值 100 萬台幣
RISK_PER_TRADE_PCT = 0.015   # 單筆最大風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10         # 微台指每點 10 元
MAX_CONCURRENT_STOCKS = 5    # 全帳戶同時最多持有 5 檔個股（防系統性崩盤過度集中）

# 9 大主力策略夏普值優先權排序（數字越大優先權越高）
STRATEGY_PRIORITY = {
    "S7": 1.31,  # ⑦ 法人賣超100億＋正價差全天候空（拋物線加速鎖利）
    "S3": 1.28,  # ③ Wave_Long v3.0（投信認養＋量縮/漲停基因）
    "S6": 1.17,  # ⑥ 外資誘多全天候波段空（3日）
    "S9": 1.15,  # ⑨ VIX 恐慌極限右側止跌反轉多（3日・弱勢盤獨立開關）
    "S2": 1.12,  # ② Wave_Long v1.0（雙均線帶量突破）
    "S5": 1.05,  # ⑤ 營收公布前法人潛伏量縮多
    "S8": 0.99,  # ⑧ 台指期月結算日偏多順勢策略（1日）
    "S4": 0.98,  # ④ 除權息前土洋雙買量縮多
    "S1": 0.95   # ① 個股隔日打黑K v5.0（急跌加速回補）
}


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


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
        "pending_signals": [],
        "open_positions": [],
        "closed_trades": []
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
        p_df["atr3_pct"] = p_df["range_pct"].rolling(3).mean().fillna(3.0)
        p_df["atr10_pct"] = p_df["range_pct"].rolling(10).mean().fillna(3.0)
        frames.append(p_df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_recent_full_session_tx(days=120):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_str, end_date=end_str)
    if tx_raw.empty:
        return pd.DataFrame()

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

    tx = pd.DataFrame(full_rows)
    prev_c = tx["close"].shift(1)
    tr = pd.concat([
        tx["max"] - tx["min"],
        (tx["max"] - prev_c).abs(),
        (tx["min"] - prev_c).abs()
    ], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3).mean().fillna(250.0)
    tx["atr_20"] = tr.rolling(20).mean().fillna(220.0)
    tx["vol_panic_ratio"] = tx["atr_3"] / tx["atr_20"].replace(0, np.nan)
    tx["ret_3d"] = (tx["close"] - tx["close"].shift(3)) / tx["close"].shift(3) * 100.0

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
    tx["bias_ma20"] = (tx["close"] - tx["ma20"]) / tx["ma20"] * 100.0
    return tx


def get_next_trading_day_approx(dt_obj):
    nxt = dt_obj + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def run_daily_7_tracker():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    print(f"📡 啟動【9 大主力策略全天候進出場＆多空不對稱風控引擎】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    name_map = get_stock_name_map()
    regime_score, tpex_below_ma20 = get_today_regime()
    risk_budget_ntd = ACCOUNT_EQUITY * RISK_PER_TRADE_PCT  # 15,000 元

    universe = get_stock_universe()
    sdf = fetch_recent_stock_df(universe, days=120)
    tx = fetch_recent_full_session_tx(days=120)

    if sdf.empty and tx.empty:
        print("⚠️ 無法取得今日行情資料，結束追蹤。")
        return

    latest_date = str(sdf["date"].max()) if not sdf.empty else str(tx["date"].max())
    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")
    dt_next_trade = get_next_trading_day_approx(dt_latest)

    stock_today = {}
    if not sdf.empty:
        for _, r in sdf[sdf["date"] == latest_date].iterrows():
            stock_today[str(r["code"])] = r.to_dict()

    tx_today = None
    tx_prev = None
    if not tx.empty and latest_date in tx["date"].values:
        idx_t = tx.index[tx["date"] == latest_date][-1]
        tx_today = tx.iloc[idx_t].to_dict()
        if idx_t >= 1:
            tx_prev = tx.iloc[idx_t - 1].to_dict()

    entered_today_msgs = []
    exited_today_msgs = []
    holding_msgs = []

    # =========================================================================
    # 步驟 1：處理昨日盤後產生的 pending_signals -> 確認今日(T+1)全天候開盤進場
    # =========================================================================
    remaining_pending = []
    active_stock_codes = {p["code"] for p in ledger["open_positions"] if p["asset"] == "stock"}

    for sig in ledger["pending_signals"]:
        if sig.get("signal_date") == latest_date:
            remaining_pending.append(sig)
            continue

        code = sig["code"]
        is_fut = sig["asset"] == "futures"
        if is_fut and tx_today:
            open_p = float(tx_today["open"])
            tmf_lots = int(sig.get("tmf_lots", 1))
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
                "atr3_ref": float(sig.get("atr3_ref", 250.0)),
                "stop_pts": float(sig.get("stop_pts", 250.0)),
                "be_trig_pts": sig.get("be_trig_pts"),
                "trail_trig_pts": sig.get("trail_trig_pts"),
                "trail_back_pts": sig.get("trail_back_pts"),
                "parabolic_short": bool(sig.get("parabolic_short", False)),
                "best_profit_pts": 0.0,
                "tmf_lots": tmf_lots
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> 台指期 ({sig['direction']}・<b>{tmf_lots}口微台</b>)｜夜盤開盤進場 <b>{open_p:,.0f}</b>（停損 {pos['stop_pts']:.0f}點）"
            )
        elif (not is_fut) and code in stock_today:
            if len(active_stock_codes) >= MAX_CONCURRENT_STOCKS or code in active_stock_codes:
                continue

            q = stock_today[code]
            open_p = float(q["open"])
            prev_c = float(sig["signal_close"])
            gap_pct = (open_p - prev_c) / prev_c * 100.0

            if sig["strat_id"] == "S1":
                if not (0.5 <= gap_pct <= 5.5 and q["vr1"] <= 0.85):
                    continue

            active_stock_codes.add(code)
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
                "stop_pct": float(sig.get("stop_pct", -4.5)),
                "best_profit_pct": 0.0
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> {code} {pos['name']} ({sig['direction']})｜開盤進場 <b>{open_p:.2f}</b>（抱 {sig['hold_days']} 日）"
            )

    ledger["pending_signals"] = remaining_pending

    # =========================================================================
    # 步驟 2：檢查所有 open_positions（套用多空不對稱移動停利引擎）
    # =========================================================================
    still_open = []
    for pos in ledger["open_positions"]:
        if pos["entry_date"] == latest_date:
            pos["days_held"] = 1
        else:
            pos["days_held"] = int(pos.get("days_held", 0)) + 1

        is_fut = pos["asset"] == "futures"
        is_long = pos["direction"] == "做多"

        if is_fut and tx_today:
            entry_p = float(pos["entry_price"])
            close_p = float(tx_today["close"])
            atr3_ref = float(pos.get("atr3_ref", 250.0))
            current_sl = float(pos.get("stop_pts", 250.0))
            best_prof = float(pos.get("best_profit_pts", 0.0))
            be_trig = pos.get("be_trig_pts")
            tr_trig = pos.get("trail_trig_pts")
            tr_back = pos.get("trail_back_pts")
            parabolic = bool(pos.get("parabolic_short", False))
            tmf_lots = int(pos.get("tmf_lots", 1))

            segments = [
                ("夜盤", float(tx_today["night_open"]), float(tx_today["night_max"]), float(tx_today["night_min"])),
                ("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))
            ]

            exited = False
            exit_raw_pts = 0.0
            exit_reason = ""

            for seg_name, s_open, s_hi, s_lo in segments:
                open_pnl = (s_open - entry_p) if is_long else (entry_p - s_open)
                if open_pnl <= -current_sl:
                    exited = True
                    exit_raw_pts = open_pnl
                    exit_reason = f"{seg_name}跳空觸價停損"
                    break

                worst_pnl = (s_lo - entry_p) if is_long else (entry_p - s_hi)
                best_pnl = (s_hi - entry_p) if is_long else (entry_p - s_lo)

                if worst_pnl <= -current_sl:
                    exited = True
                    exit_raw_pts = -current_sl
                    exit_reason = f"{seg_name}觸及{'移動停利' if current_sl < 0 else 'ATR動態停損'}"
                    break

                if best_pnl > best_prof:
                    best_prof = best_pnl

                if be_trig is not None and best_prof >= float(be_trig):
                    current_sl = min(current_sl, -20.0)

                if tr_trig is not None and tr_back is not None and best_prof >= float(tr_trig):
                    # 急跌拋物線加速收緊：空方獲利突破 1.5x ATR3 後，回吐容忍度自動收緊至 0.25x ATR3
                    eff_back = (atr3_ref * 0.25) if (not is_long and parabolic and best_prof >= atr3_ref * 1.5) else float(tr_back)
                    locked = best_prof - eff_back
                    current_sl = min(current_sl, -locked)

            pos["stop_pts"] = round(current_sl, 1)
            pos["best_profit_pts"] = round(best_prof, 1)

            if not exited and pos["days_held"] >= pos["hold_days"]:
                exited = True
                exit_raw_pts = (close_p - entry_p) if is_long else (entry_p - close_p)
                exit_reason = f"抱滿{pos['hold_days']}日日盤收盤平倉"

            if exited:
                net_pts = round(exit_raw_pts - 6.0, 1)
                net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
                record = {
                    **pos,
                    "exit_date": latest_date,
                    "exit_price": close_p,
                    "net_pnl": net_pts,
                    "net_ntd": net_ntd,
                    "unit": "點",
                    "exit_reason": exit_reason
                }
                ledger["closed_trades"].append(record)
                exited_today_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> 台指期 {tmf_lots}口微台 ({exit_reason})：<b>{net_pts:+.1f} 點（{net_ntd:+,}元）</b>"
                )
            else:
                unreal_pts = round(((close_p - entry_p) if is_long else (entry_p - close_p)) - 6.0, 1)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> 台指期 {tmf_lots}口微台（第 {pos['days_held']}/{pos['hold_days']} 日）：進 {entry_p:,.0f}｜現 {close_p:,.0f}｜浮動 <b>{unreal_pts:+.1f} 點</b>"
                )

        elif (not is_fut) and pos["code"] in stock_today:
            q = stock_today[pos["code"]]
            close_p = float(q["close"])
            worst_p = float(q["min"]) if is_long else float(q["max"])
            best_p = float(q["max"]) if is_long else float(q["min"])

            worst_pct = ((worst_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - worst_p) / pos["entry_price"] * 100.0)
            best_pct = ((best_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - best_p) / pos["entry_price"] * 100.0)
            stop_pct = float(pos.get("stop_pct", -4.5))
            best_prof_pct = max(float(pos.get("best_profit_pct", 0.0)), best_pct)

            # 多空不對稱移動停利更新
            if is_long:
                # 緩漲波段多單：賺達 +5% 上移至成本 +0.5% 保本；賺達 +10% 啟動寬鬆回吐 3.5% 移動停利
                if best_prof_pct >= 5.0:
                    stop_pct = max(stop_pct, 0.5)
                if best_prof_pct >= 10.0:
                    stop_pct = max(stop_pct, round(best_prof_pct - 3.5, 2))
            else:
                # 急跌當沖空單（打黑K）：盤中獲利達 +3.5% 啟動加速鎖利（回吐 1.2% 即回補）
                if best_prof_pct >= 3.5:
                    stop_pct = max(stop_pct, round(best_prof_pct - 1.2, 2))

            pos["stop_pct"] = stop_pct
            pos["best_profit_pct"] = round(best_prof_pct, 2)

            hit_stop = worst_pct <= stop_pct
            hit_time = pos["days_held"] >= pos["hold_days"]

            if hit_stop or hit_time:
                raw_pct = stop_pct if hit_stop else (((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0))
                net_pct = round(raw_pct - 0.25, 2)
                reason = ("觸發保本/移動停利" if stop_pct > 0 else "觸發ATR動態停損") if hit_stop else f"抱滿{pos['hold_days']}日到期出場"
                record = {
                    **pos,
                    "exit_date": latest_date
