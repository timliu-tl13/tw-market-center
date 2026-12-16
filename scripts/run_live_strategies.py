import os
import sys
import json
import base64
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    get_stock_universe,
    send_telegram_text,
    DASHBOARD_DATA_PATH,
    ALPHA_LAB_PASSWORD
)

LEDGER_PATH = "data/live_strategies_ledger.json"
LEGACY_LEDGER_PATH = "data/live_7_strategies_ledger.json"
ENCRYPTED_LEDGER_VAULT_PATH = "public/live_strategies_vault.json"
REGIME_PATH = "public/market_regime_backtest.json"

ACCOUNT_EQUITY = 1_000_000   # 淨值 100 萬台幣
BASE_RISK_PCT = 0.015        # 基準單筆風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10         # 微台指每點 10 元
MAX_CONCURRENT_STOCKS = 3    # 收緊全帳戶同時最多持有 3 檔個股，降低多頭回檔疊加MDD

# 正式上線 8 大精銳策略庫（依五關極端壓力認證分級配置動態風險權重，已淘汰噪音過高的 Wave_Long v1.0）
STRATEGY_CONFIG = {
    "S7": {"name": "⑦ 法人賣超正價差空", "priority": 1.31, "tier": "AA", "risk_mult": 0.67},   # 1.0% 風險
    "S3": {"name": "③ Wave_Long v3.0",   "priority": 1.28, "tier": "B",  "risk_mult": 0.35},   # 0.5% 輕倉
    "S6": {"name": "⑥ 外資誘多波段空",   "priority": 1.17, "tier": "B",  "risk_mult": 0.35},   # 0.5% 輕倉
    "S5": {"name": "⑤ 營收前法人潛伏",   "priority": 1.05, "tier": "B",  "risk_mult": 0.35},   # 0.5% 輕倉
    "S8": {"name": "⑧ 月結算日偏多順勢", "priority": 0.99, "tier": "AAA","risk_mult": 1.00},   # 1.5% 滿倉
    "S4": {"name": "④ 除權息土洋雙買",   "priority": 0.98, "tier": "B",  "risk_mult": 0.35},   # 0.5% 輕倉
    "S1": {"name": "① 隔日打黑K v5.0",   "priority": 0.95, "tier": "AAA","risk_mult": 1.00},   # 1.5% 滿倉
    "S9": {"name": "⑨ VIX恐慌止跌抄底多","priority": 0.90, "tier": "AA", "risk_mult": 0.67}    # 1.0% 風險
}


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def get_next_trading_day_approx(dt_obj):
    nxt = dt_obj + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def load_ledger():
    for path in [LEDGER_PATH, LEGACY_LEDGER_PATH]:
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as f:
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


def save_encrypted_ledger_vault(ledger_data):
    """使用 AES-256-GCM 加密正式策略帳本與訊號，確保公開網頁零明文洩漏"""
    if not ALPHA_LAB_PASSWORD:
        print("⚠️ 未設定 ALPHA_LAB_PASSWORD，跳過加密策略金庫輸出。")
        return

    raw_bytes = json.dumps(ledger_data, ensure_ascii=False).encode("utf-8")
    salt = os.urandom(16)
    iv = os.urandom(12)
    iterations = 150000

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=32,
        salt=salt,
        iterations=iterations,
    )
    key = kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))
    aesgcm = AESGCM(key)
    ciphertext = aesgcm.encrypt(iv, raw_bytes, None)

    vault_payload = {
        "v": 1,
        "alg": "AES-256-GCM",
        "kdf": "PBKDF2-SHA256",
        "iter": iterations,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "ct": base64.b64encode(ciphertext).decode("ascii"),
        "updated_at": ledger_data.get("updated_at", "")
    }

    os.makedirs(os.path.dirname(ENCRYPTED_LEDGER_VAULT_PATH), exist_ok=True)
    with open(ENCRYPTED_LEDGER_VAULT_PATH, "w", encoding="utf-8") as f:
        json.dump(vault_payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"🔐 正式上線策略加密金庫已更新：{ENCRYPTED_LEDGER_VAULT_PATH}")


def save_ledger(ledger):
    os.makedirs(os.path.dirname(LEDGER_PATH), exist_ok=True)
    with open(LEDGER_PATH, "w", encoding="utf-8") as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)
    save_encrypted_ledger_vault(ledger)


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
    tx["vol_panic"] = tx["atr_3"] / tx["atr_20"].replace(0, np.nan)
    tx["ret_3d"] = (tx["close"] - tx["close"].shift(3)) / tx["close"].shift(3) * 100.0
    tx["no_new_low"] = tx["day_min"] > tx["day_min"].shift(1)
    tx["vix_right_side_buy"] = (tx["vol_panic"].shift(1) >= 1.50) & (tx["ret_3d"].shift(1) <= -2.5) & tx["no_new_low"]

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


def get_strat_risk_budget(strat_id, regime_score, is_long):
    """根據五關壓力認證等級（AAA=1.5%, AA=1.0%, B=0.5%）與大盤體制連續縮放計算單筆風險預算"""
    cfg = STRATEGY_CONFIG[strat_id]
    base_ntd = ACCOUNT_EQUITY * BASE_RISK_PCT * cfg["risk_mult"]
    # 大盤體制 <= 8 分時，一般多頭策略採「控倉 0.5x」而非完全歸零，保留高勝率反彈捕捉能力
    if is_long and regime_score <= 8 and strat_id not in ("S8", "S9"):
        base_ntd *= 0.5
    return max(3000.0, base_ntd)


def run_live_strategies():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    active_count = len(STRATEGY_CONFIG)
    print(f"📡 啟動【正式上線策略庫（{active_count} 大精銳・五關認證加權版）】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    name_map = get_stock_name_map()
    regime_score, tpex_below_ma20 = get_today_regime()

    universe = get_stock_universe()
    sdf = fetch_recent_stock_df(universe, days=120)
    tx = fetch_recent_full_session_tx(days=120)

    if sdf.empty and tx.empty:
        print("⚠️ 無法取得今日行情資料，結束追蹤。")
        return

    latest_date = str(sdf["date"].max()) if not sdf.empty else str(tx["date"].max())
    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")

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

    # 步驟 1：處理昨日盤後產生的 pending_signals -> 確認今日(T+1)全天候開盤進場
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
                "alloc_ntd": int(sig.get("alloc_ntd", 100_000)),
                "stop_pct": float(sig.get("stop_pct", -4.5)),
                "best_profit_pct": 0.0
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> {code} {pos['name']} ({sig['direction']}・配置{pos['alloc_ntd']//10000}萬)｜開盤進場 <b>{open_p:.2f}</b>"
            )

    ledger["pending_signals"] = remaining_pending

    # 步驟 2：檢查所有 open_positions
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
                    eff_back = float(tr_back)
                    if (not is_long) and best_prof >= atr3_ref * 1.5:
                        eff_back = min(eff_back, atr3_ref * 0.35)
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

            worst_ret = ((worst_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - worst_p) / pos["entry_price"] * 100.0)
            best_ret = ((best_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - best_p) / pos["entry_price"] * 100.0)

            stop_pct = float(pos.get("stop_pct", -4.5))
            best_prof_pct = float(pos.get("best_profit_pct", 0.0))

            hit_stop = worst_ret <= stop_pct
            hit_time = pos["days_held"] >= pos["hold_days"]

            if hit_stop or hit_time:
                raw_pct = stop_pct if hit_stop else (((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0))
                net_pct = round(raw_pct - 0.25, 2)
                reason = ("觸發移動停利鎖利" if stop_pct > 0 else "觸發ATR動態停損") if hit_stop else f"抱滿{pos['hold_days']}日到期出場"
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
                if best_ret > best_prof_pct:
                    best_prof_pct = best_ret
                if is_long:
                    if best_prof_pct >= 5.0:
                        stop_pct = max(stop_pct, 0.5)
                    if best_prof_pct >= 10.0:
                        stop_pct = max(stop_pct, round(best_prof_pct - 4.5, 2))
                else:
                    if best_prof_pct >= 2.5:
                        stop_pct = max(stop_pct, 0.3)

                pos["best_profit_pct"] = round(best_prof_pct, 2)
                pos["stop_pct"] = stop_pct
                unreal_pct = round((((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0)) - 0.25, 2)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']}（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:.2f}｜現價 {close_p:.2f}（浮動 <b>{unreal_pct:+.2f}%</b>｜保護線 {stop_pct:+.1f}%）"
                )
        else:
            still_open.append(pos)

    ledger["open_positions"] = still_open

    # 步驟 3：掃描今日盤後最新數據 -> 套用五關認證分級倉位權重與偏空控倉（不歸零）
    raw_candidates = []
    month_num = dt_latest.month
    day_num = dt_latest.day
    is_bear_regime = regime_score <= 8

    # 3A. ① 打黑K v5.0（AAA 級滿額 1.5% 風險）
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                dash = json.load(f)
                for s in dash.get("v7_stocks", []):
                    c = str(s.get("c", ""))
                    if s.get("isBlackKPrime") and not s.get("news_risk"):
                        raw_candidates.append({
                            "strat_id": "S1", "strat_name": "① 隔日打黑K v5.0 [AAA]",
                            "priority": STRATEGY_CONFIG["S1"]["priority"],
                            "asset": "stock", "code": c, "name": s.get("n", c),
                            "direction": "放空", "hold_days": 1, "stop_pct": -4.0,
                            "alloc_ntd": 200_000,
                            "signal_date": latest_date, "signal_close": float(s.get("p", 0)),
                            "note": "AAA滿倉(20萬)｜明早09:15量縮≤0.85x且開高才空"
                        })
        except Exception:
            pass

    # 3B. ③、④、⑤ 個股多頭（B 級 0.5% 輕倉；偏空體制時再縮為 0.5x 控倉而非完全禁止）
    for code, r in stock_today.items():
        nm = name_map.get(code, code)
        c_px = float(r["close"])
        dyn_stock_sl = -round(float(np.clip(r["atr3_pct"] * 1.5, 3.5, 6.5)), 2)
        alloc_b = 50_000 if is_bear_regime else 100_000
        regime_tag = "偏空控倉5萬" if is_bear_regime else "B級輕倉10萬"

        cond_v3_a = (r["vol_contraction_3d"] <= 0.85) and (r["vr1"] >= 1.6) and (1.5 <= r["ret_1d"] <= 7.5)
        cond_v3_b = (r["prev_limit_up"] == 1) and (r["upper_shadow_ratio"] <= 0.25) and (0 < r["ret_1d"] <= 6.5)
        if r["trust_3d_lots"] > 50 and (0 <= r["bias_ma20"] <= 15.0) and r["atr10_pct"] <= 6.0 and (cond_v3_a or cond_v3_b):
            raw_candidates.append({
                "strat_id": "S3", "strat_name": "③ Wave_Long v3.0 [B]",
                "priority": STRATEGY_CONFIG["S3"]["priority"],
                "asset": "stock", "code": code, "name": nm,
                "direction": "做多", "hold_days": 5, "stop_pct": dyn_stock_sl,
                "alloc_ntd": alloc_b,
                "signal_date": latest_date, "signal_close": c_px,
                "note": f"{regime_tag}｜投信認養動能（停損 {dyn_stock_sl}%，賺5%保本）"
            })

        if month_num in [3, 4, 5, 6]:
            if r["foreign_3d_lots"] > 100 and r["trust_3d_lots"] > 50 and r["vol_contraction_3d"] <= 0.90 and r["bias_ma20"] > 0 and r["bias_ma60"] > 0:
                raw_candidates.append({
                    "strat_id": "S4", "strat_name": "④ 除權息土洋雙買 [B]",
                    "priority": STRATEGY_CONFIG["S4"]["priority"],
                    "asset": "stock", "code": code, "name": nm,
                    "direction": "做多", "hold_days": 5, "stop_pct": dyn_stock_sl,
                    "alloc_ntd": alloc_b,
                    "signal_date": latest_date, "signal_close": c_px,
                    "note": f"{regime_tag}｜旺季土洋雙買量縮（停損 {dyn_stock_sl}%）"
                })

        if 1 <= day_num <= 8:
            if r["foreign_3d_lots"] > 100 and r["trust_3d_lots"] > 30 and r["vol_contraction_3d"] <= 0.85 and r["bias_ma60"] > 0:
                raw_candidates.append({
                    "strat_id": "S5", "strat_name": "⑤ 營收前法人潛伏 [B]",
                    "priority": STRATEGY_CONFIG["S5"]["priority"],
                    "asset": "stock", "code": code, "name": nm,
                    "direction": "做多", "hold_days": 5, "stop_pct": dyn_stock_sl,
                    "alloc_ntd": alloc_b,
                    "signal_date": latest_date, "signal_close": c_px,
                    "note": f"{regime_tag}｜營收公布前法人量縮卡位（停損 {dyn_stock_sl}%）"
                })

    # 3C. ⑥、⑦、⑧、⑨ 台指期全天候策略（依 AAA / AA / B 認證等級動態計算微台口數）
    if tx_today:
        c_tx = float(tx_today["close"])
        atr3 = float(tx_today["atr_3"])
        nxt_td = get_next_trading_day_approx(dt_latest)

        if is_bear_regime and tx_today["foreign_3d_yi"] < 0 and tx_today["foreign_yi"] < 0 and tx_today["bias_ma5"] < 0.8:
            sl_s6 = round(float(np.clip(min(atr3 * 0.8, 600.0), 80.0, 600.0)), 0)
            bud_s6 = get_strat_risk_budget("S6", regime_score, is_long=False)
            lots_s6 = max(1, int(bud_s6 // (sl_s6 * TMF_POINT_VALUE)))
            raw_candidates.append({
                "strat_id": "S6", "strat_name": "⑥ 外資誘多波段空 [B]",
                "priority": STRATEGY_CONFIG["S6"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 3, "atr3_ref": atr3,
                "stop_pts": sl_s6, "be_trig_pts": None, "trail_trig_pts": None, "trail_back_pts": None,
                "tmf_lots": lots_s6,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"B級輕倉建議 {lots_s6}口微台｜硬停損 {sl_s6:.0f}點（ATR3={atr3:.0f}，抱3日）"
            })

        if tx_today["inst_total_yi"] < -100.0 and tx_today["basis_pct"] > 0.15:
            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            be_s7 = round(atr3 * 0.45, 0)
            tr_t7 = round(atr3 * 0.90, 0)
            tr_b7 = round(atr3 * 0.45, 0)
            bud_s7 = get_strat_risk_budget("S7", regime_score, is_long=False)
            lots_s7 = max(1, int(bud_s7 // (sl_s7 * TMF_POINT_VALUE)))
            raw_candidates.append({
                "strat_id": "S7", "strat_name": "⑦ 法人賣超正價差空 [AA]",
                "priority": STRATEGY_CONFIG["S7"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 1, "atr3_ref": atr3,
                "stop_pts": sl_s7, "be_trig_pts": be_s7, "trail_trig_pts": tr_t7, "trail_back_pts": tr_b7,
                "tmf_lots": lots_s7,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AA級1.0%風險建議 {lots_s7}口微台｜停損 {sl_s7:.0f}點｜賺{be_s7:.0f}保本｜賺{tr_t7:.0f}回吐{tr_b7:.0f}停利"
            })

        if is_third_wednesday(nxt_td) and tx_today["bias_ma20"] > 0 and tx_today["foreign_yi"] > 0:
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            tr_t8 = round(atr3 * 0.90, 0)
            tr_b8 = round(atr3 * 0.45, 0)
            bud_s8 = get_strat_risk_budget("S8", regime_score, is_long=True)
            lots_s8 = max(1, int(bud_s8 // (sl_s8 * TMF_POINT_VALUE)))
            raw_candidates.append({
                "strat_id": "S8", "strat_name": "⑧ 月結算日偏多順勢 [AAA]",
                "priority": STRATEGY_CONFIG["S8"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "做多", "hold_days": 1, "atr3_ref": atr3,
                "stop_pts": sl_s8, "be_trig_pts": None, "trail_trig_pts": tr_t8, "trail_back_pts": tr_b8,
                "tmf_lots": lots_s8,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AAA滿倉建議 {lots_s8}口微台｜停損 {sl_s8:.0f}點｜賺{tr_t8:.0f}回吐{tr_b8:.0f}停利"
            })

        if bool(tx_today.get("vix_right_side_buy", False)):
            sl_s9 = round(float(np.clip(min(atr3 * 0.8, 600.0), 80.0, 600.0)), 0)
            tr_t9 = round(atr3 * 1.40, 0)
            tr_b9 = round(atr3 * 0.70, 0)
            bud_s9 = get_strat_risk_budget("S9", regime_score, is_long=True)
            lots_s9 = max(1, int(bud_s9 // (sl_s9 * TMF_POINT_VALUE)))
            raw_candidates.append({
                "strat_id": "S9", "strat_name": "⑨ VIX恐慌止跌抄底多 [AA]",
                "priority": STRATEGY_CONFIG["S9"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "做多", "hold_days": 3, "atr3_ref": atr3,
                "stop_pts": sl_s9, "be_trig_pts": None, "trail_trig_pts": tr_t9, "trail_back_pts": tr_b9,
                "tmf_lots": lots_s9,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AA級1.0%風險建議 {lots_s9}口微台｜停損 {sl_s9:.0f}點｜賺{tr_t9:.0f}回吐{tr_b9:.0f}抱3日"
            })

    # 依夏普值優先權排序並去重
    raw_candidates.sort(key=lambda x: x["priority"], reverse=True)
    avail_slots = max(0, MAX_CONCURRENT_STOCKS - len(still_open))
    seen_codes = {p["code"] for p in still_open}
    selected_signals = []
    stock_added = 0

    for cand in raw_candidates:
        if cand["asset"] == "futures":
            selected_signals.append(cand)
        else:
            if cand["code"] in seen_codes:
                continue
            if cand["direction"] == "做多" and stock_added >= avail_slots:
                continue
            seen_codes.add(cand["code"])
            if cand["direction"] == "做多":
                stock_added += 1
            selected_signals.append(cand)

    existing_keys = {(x["strat_id"], x["signal_date"], x["code"]) for x in ledger["pending_signals"]}
    for s in selected_signals:
        if (s["strat_id"], s["signal_date"], s["code"]) not in existing_keys:
            ledger["pending_signals"].append(s)

    ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    save_ledger(ledger)

    # 步驟 4：組裝正式策略庫累計績效統計並發送 Telegram 每日戰報
    strat_catalog = [
        ("S1", "① 個股隔日打黑K v5.0 [AAA]", "%"),
        ("S3", "③ Wave_Long v3.0 [B]", "%"),
        ("S4", "④ 除權息土洋雙買 [B]", "%"),
        ("S5", "⑤ 營收前法人潛伏 [B]", "%"),
        ("S6", "⑥ 外資誘多波段空 [B]", "點"),
        ("S7", "⑦ 法人賣超正價差空 [AA]", "點"),
        ("S8", "⑧ 月結算日偏多順勢 [AAA]", "點"),
        ("S9", "⑨ VIX恐慌止跌抄底多 [AA]", "點")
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
    for s in [x for x in ledger["pending_signals"] if x["signal_date"] == latest_date]:
        label_target = "台指期 TX (日夜盤)" if s["asset"] == "futures" else f"{s['code']} {s['name']}"
        next_sig_lines.append(f"• <b>[{s['strat_name']}]</b> {label_target}（{s['direction']}）➔ {s['note']}")

    regime_status_txt = f"<b>{regime_score} / 16 分</b>（{'🟢 多頭滿水位開啟' if not is_bear_regime else '🟡 偏空控倉模式（多頭降為0.5x輕倉・不歸零）'}）"
    atr_txt = f"｜近3日ATR：<b>{tx_today['atr_3']:.0f} 點</b>" if tx_today else ""

    report = [
        f"📡 <b>【正式上線策略庫（{active_count} 大精銳・五關認證加權）每日戰報】</b>（{latest_date}）",
        f"🧭 大盤體制：{regime_status_txt}{atr_txt}",
        "━━━━━━━━━━━━━━━━━━",
        "<b>💰 一、今日到期／觸發出場結算（已實現損益）</b>",
        *(exited_today_msgs or ["• 今日無到期或觸發停損之出場部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>🚀 二、今日新進場部位（T+1 全天候執行）</b>",
        *(entered_today_msgs or ["• 今日無新成交進場部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>📦 三、目前持有中部位（浮動損益）</b>",
        *(holding_msgs or ["• 目前無持有中部位"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>🎯 四、下一交易日準備進場訊號（依夏普優先權排隊）</b>",
        *(next_sig_lines or ["• 今日盤後無符合條件之新觸發訊號"]),
        "━━━━━━━━━━━━━━━━━━",
        "<b>📊 五、正式上線策略庫累計虛擬實盤總表</b>",
        *summary_lines
    ]

    send_telegram_text("\n".join(report), label="正式上線策略每日戰報")
    print("🎉 正式上線策略庫每日進出場追蹤與加密輸出完成！")


if __name__ == "__main__":
    run_live_strategies()
