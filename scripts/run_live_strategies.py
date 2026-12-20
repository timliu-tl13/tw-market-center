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
    ALPHA_LAB_PASSWORD,
    TX_1M_CACHE_PATH
)

LEDGER_PATH = "data/live_strategies_ledger.json"
LEGACY_LEDGER_PATH = "data/live_7_strategies_ledger.json"
ENCRYPTED_LEDGER_VAULT_PATH = "public/live_strategies_vault.json"
REGIME_PATH = "public/market_regime_backtest.json"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"

ACCOUNT_EQUITY = 1_000_000   # 淨值 100 萬台幣
BASE_RISK_PCT = 0.015        # 基準單筆風險 1.5% = 15,000 元
TMF_POINT_VALUE = 10         # 微台指每點 10 元
MAX_TMF_LOTS = 15            # 單筆微台口數安全上限
MAX_CONCURRENT_STOCKS = 3    # 全帳戶同時最多持有 3 檔個股
MAX_DAILY_SHORTS = 2         # 單日 S1 放空訊號上限 2 檔，避免系統性軋空日集中踩雷

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}

# 正式上線 8 大精銳策略庫（2 日內當沖 ＋ 6 日線波段／事件）
STRATEGY_CONFIG = {
    "I2b": {"name": "⚡ 09:15 開高台積翻黑空 [AA]", "priority": 1.40, "tier": "AA", "risk_mult": 0.67},
    "I5":  {"name": "⚡ 09:30 開低電金翻紅多 [B]",  "priority": 1.15, "tier": "B",  "risk_mult": 0.34},
    "S7":  {"name": "⑦ 法人賣超正價差空",           "priority": 1.31, "tier": "AA", "risk_mult": 0.67},
    "S8":  {"name": "⑧ 月結算日偏多順勢",           "priority": 0.99, "tier": "AA", "risk_mult": 0.67},
    "S1":  {"name": "① 隔日打黑K v5.0",             "priority": 0.95, "tier": "B",  "risk_mult": 0.35},
    "S3":  {"name": "③ Wave_Long v3.0",             "priority": 1.28, "tier": "B",  "risk_mult": 0.35},
    "S5":  {"name": "⑤ 營收前法人潛伏",             "priority": 1.05, "tier": "B",  "risk_mult": 0.35},
    "S4":  {"name": "④ 除權息土洋雙買",             "priority": 0.98, "tier": "B",  "risk_mult": 0.35},
}


def _json_default(obj):
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def is_excluded_black_k(code):
    c = str(code).strip()
    return (
        len(c) != 4
        or c.startswith(("28", "58", "60", "00"))
        or (c in HEAVY_EXCLUDE)
    )


def has_single_stock_chip_data(s):
    return (
        abs(float(s.get("d1", 0) or 0)) > 0.001
        or abs(float(s.get("mf1", 0) or 0)) > 0.001
        or abs(float(s.get("mf5", 0) or 0)) > 0.001
    )


def extract_s1_candidates_from_dashboard():
    if not os.path.exists(DASHBOARD_DATA_PATH):
        return "", []
    try:
        with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
            dash = json.load(f)
    except Exception as e:
        print(f"⚠️ 讀取 {DASHBOARD_DATA_PATH} 失敗：{e}")
        return "", []

    chip_date = str(dash.get("v7_trade_date") or dash.get("trade_date") or "").strip()
    v7 = dash.get("v7_stocks", [])
    candidates = []

    for s in v7:
        c = str(s.get("c", "")).strip()
        if is_excluded_black_k(c) or s.get("news_risk"):
            continue
        if not has_single_stock_chip_data(s):
            continue

        bs = int(s.get("bs", 0) or 0)
        chg = float(s.get("chg", 0) or 0)
        dt1 = float(s.get("dt1", 0) or 0)
        d1 = float(s.get("d1", 0) or 0)
        vol_ratio = float(s.get("vr1") if s.get("vr1") is not None else (s.get("vr5", 1.0) or 1.0))

        is_concentrated = d1 <= -15.0
        is_surge_weak = (not is_concentrated) and chg >= -2.0 and bs in (1, 2) and vol_ratio >= 1.5
        is_early_crack = (not is_concentrated) and chg >= -2.0 and bs == 1 and (chg >= 1.0 or dt1 >= 18.0)
        is_prime = bool(s.get("isBlackKPrime")) or (
            (not is_concentrated) and chg >= -2.0 and (1 <= bs <= 3) and (
                is_surge_weak or bs in (2, 3) or is_early_crack
            )
        )

        if is_prime:
            if s.get("bk_priority") is not None and float(s.get("bk_priority", 0)) > 0:
                priority = float(s["bk_priority"])
            elif is_surge_weak:
                priority = 100.0 + vol_ratio * 10.0
            elif bs in (2, 3):
                priority = 60.0 + (4 - bs) * 5.0 + (10.0 if chg >= 1.0 else 0.0)
            else:
                priority = 40.0 + chg
            s_copy = dict(s)
            s_copy["_s1_priority"] = priority
            candidates.append(s_copy)

    candidates.sort(key=lambda x: (-x.get("_s1_priority", 0), float(x.get("sc", 0) or 0)))
    return chip_date, candidates[:30]


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def get_next_trading_day_approx(dt_obj):
    nxt = dt_obj + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def get_today_temperature():
    if not os.path.exists(REGIME_PATH):
        print(f"⚠️ 找不到 {REGIME_PATH}")
        return None, None, "讀取失敗（保守控倉）"
    try:
        with open(REGIME_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        t = d.get("latest") or {}
        if "temperature" not in t:
            return None, None, "讀取失敗（缺少 temperature 欄位，保守控倉）"
        temp = int(round(float(t["temperature"])))
        exp_pct = int(round(float(t["target_exposure_pct"]))) if "target_exposure_pct" in t else None
        cmd = t.get("action_cmd") or "未提供作戰指令"
        print(
            f"🌡️ 已載入市場溫度：{temp}/100（目標曝險 {exp_pct:+}%｜{t.get('date', 'unknown')}）"
            if exp_pct is not None else
            f"🌡️ 已載入市場溫度：{temp}/100"
        )
        return temp, exp_pct, cmd
    except Exception as e:
        print(f"⚠️ 讀取 {REGIME_PATH} 失敗：{e}")
        return None, None, "讀取失敗（保守控倉）"


def evaluate_stock_risk_tags(row_dict, base_alloc_ntd):
    tags = []
    alloc = int(base_alloc_ntd)

    atr10 = float(row_dict.get("atr10_pct", 0.0) or 0.0)
    bias20 = float(row_dict.get("bias_ma20", 0.0) or 0.0)
    vr1 = float(row_dict.get("vr1", 0.0) or 0.0)

    if atr10 > 4.5:
        alloc = max(25_000, int(round(alloc * 0.5, -3)))
        tags.append(f"⚠️ATR10={atr10:.1f}%高波動(部位縮半)")
    if bias20 >= 12.0:
        tags.append(f"⚠️月線乖離+{bias20:.1f}%過熱")
    if vr1 >= 2.5:
        tags.append(f"⚠️量比{vr1:.1f}x爆量")

    tag_str = "｜".join(tags) if tags else "風險正常"
    return alloc, tag_str


def load_latest_txo_features(txo_cache_path=TXO_CACHE_PATH):
    if not os.path.exists(txo_cache_path):
        print(f"⚠️ 找不到 {txo_cache_path}，S7 將無法進行 TXO 濾網確認。")
        return None
    try:
        txo_df = pd.read_parquet(txo_cache_path)
        if txo_df.empty:
            return None
        txo_df = txo_df.sort_values("date")
        last_row = txo_df.iloc[-1]
        return {
            "date": str(last_row["date"]),
            "txo_pc_bias20": float(last_row["txo_pc_bias20"]) if pd.notna(last_row.get("txo_pc_bias20")) else None,
            "txo_vix_chg": float(last_row["txo_vix_chg"]) if pd.notna(last_row.get("txo_vix_chg")) else None,
        }
    except Exception as e:
        print(f"⚠️ 讀取 TXO 選擇權特徵失敗：{e}")
        return None


def _simulate_1m_bar_trade(day_tx_1m, entry_time_str, direction, sl_pts, tp_pts=None, exit_time_str="13:30", cost_pts=6.0):
    """與回測引擎完全同源之台指期 1 分 K 逐棒保守撮合（單棒先判停損後判停利）"""
    sub = day_tx_1m[(day_tx_1m["t5"] >= entry_time_str) & (day_tx_1m["t5"] <= exit_time_str)]
    if len(sub) < 10:
        return None

    is_long = (direction == "long")
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["max"].to_numpy(dtype=float)
    lows = sub["min"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)
    times = sub["t5"].to_numpy(dtype=str)

    entry_p = float(opens[0])
    if entry_p <= 0:
        return None

    cur_sl = float(sl_pts)
    exit_raw = None
    exit_t = str(times[-1])
    exit_reason = f"收盤{exit_time_str}平倉"

    for idx in range(len(opens)):
        op_pnl = (opens[idx] - entry_p) if is_long else (entry_p - opens[idx])
        if idx > 0 and op_pnl <= -cur_sl:
            exit_raw = op_pnl
            exit_t = str(times[idx])
            exit_reason = "跳空觸停損"
            break
        if idx > 0 and tp_pts is not None and op_pnl >= tp_pts:
            exit_raw = op_pnl
            exit_t = str(times[idx])
            exit_reason = "跳空觸停利"
            break

        worst_pnl = (lows[idx] - entry_p) if is_long else (entry_p - highs[idx])
        if worst_pnl <= -cur_sl:
            exit_raw = -cur_sl
            exit_t = str(times[idx])
            exit_reason = "盤中觸停損"
            break

        best_pnl = (highs[idx] - entry_p) if is_long else (entry_p - lows[idx])
        if tp_pts is not None and best_pnl >= tp_pts:
            exit_raw = float(tp_pts)
            exit_t = str(times[idx])
            exit_reason = "觸及1.5R停利"
            break

    if exit_raw is None:
        exit_raw = (closes[-1] - entry_p) if is_long else (entry_p - closes[-1])

    net_pts = round(float(exit_raw - cost_pts), 1)
    exit_p = round(entry_p + exit_raw, 1) if is_long else round(entry_p - exit_raw, 1)
    return {
        "entry_time": str(times[0]),
        "exit_time": exit_t,
        "entry_price": round(entry_p, 1),
        "exit_price": exit_p,
        "net_pts": net_pts,
        "exit_reason": exit_reason
    }


def get_day_session_atr3_and_settle_intraday(ledger, latest_date):
    """
    1. 計算最新日盤近 3 日平均振幅 (day_atr3)，與 09:15/09:30 盤中雷達 100% 同步；
    2. 若 latest_date 已完成 1m/5m 同步，自動檢核並以真實 1 分 K 結算當日 I2b-B / I5-C 當沖紀錄寫入帳本。
    """
    day_atr3 = 350.0
    intraday_settled_msgs = []

    if not os.path.exists(TX_1M_CACHE_PATH):
        return day_atr3, intraday_settled_msgs

    try:
        m_df = pd.read_parquet(TX_1M_CACHE_PATH)
        if m_df.empty or not {"date", "time", "open", "max", "min", "close"}.issubset(set(m_df.columns)):
            return day_atr3, intraday_settled_msgs

        m_df["date"] = m_df["date"].astype(str).str.slice(0, 10)
        m_df["t5"] = m_df["time"].astype(str).str.slice(0, 5)
        day_m = m_df[(m_df["date"] <= latest_date) & (m_df["t5"] >= "08:45") & (m_df["t5"] <= "13:45")].sort_values(["date", "t5"])
        if not day_m.empty:
            daily_rng = day_m.groupby("date").apply(lambda g: float(g["max"].max()) - float(g["min"].min())).sort_index()
            if len(daily_rng) >= 1:
                day_atr3 = round(float(daily_rng.tail(3).mean()), 1)

        if not os.path.exists(INTRADAY_FEAT_PATH):
            return day_atr3, intraday_settled_msgs

        fdf = pd.read_parquet(INTRADAY_FEAT_PATH)
        fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
        row_sub = fdf[fdf["date"] == latest_date]
        if row_sub.empty:
            return day_atr3, intraday_settled_msgs

        tx_latest_1m = day_m[day_m["date"] == latest_date]
        if len(tx_latest_1m) < 30:
            return day_atr3, intraday_settled_msgs

        r = row_sub.iloc[-1].to_dict()
        atr3_ref = float(r.get("prev_atr3_pts", day_atr3) or day_atr3)
        existing_ids = {t.get("id") for t in ledger.get("closed_trades", [])}

        intraday_rules = [
            {
                "strat_id": "I2b",
                "strat_name": "⚡ 09:15 開高台積翻黑空 [AA]",
                "direction": "放空",
                "dir_code": "short",
                "hit": (float(r["tx_gap_pct"]) >= 0.15) and (float(r["s15_tsmc_ret"]) <= 0.0) and (float(r["s15_tech_bk"]) >= 0.65),
                "entry_time": "09:16",
                "exit_time": "13:30",
                "sl_mult": 0.55,
                "tp_r": 1.5,
                "risk_pct": 0.010,
            },
            {
                "strat_id": "I5",
                "strat_name": "⚡ 09:30 開低電金翻紅多 [B]",
                "direction": "做多",
                "dir_code": "long",
                "hit": (float(r["tx_gap_pct"]) <= -0.25) and (float(r["s30_core_bk"]) <= 0.30) and (float(r["s30_tech_ret"]) >= 0.30),
                "entry_time": "09:31",
                "exit_time": "11:30",
                "sl_mult": 0.60,
                "tp_r": None,
                "risk_pct": 0.005,
            }
        ]

        for rule in intraday_rules:
            if not rule["hit"]:
                continue
            tid = f"{rule['strat_id']}_{latest_date}_TX"
            if tid in existing_ids:
                continue

            sl_pts = round(float(np.clip(atr3_ref * rule["sl_mult"], 70.0, 900.0)), 0)
            tp_pts = round(sl_pts * rule["tp_r"], 0) if rule["tp_r"] is not None else None
            tmf_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * rule["risk_pct"]) // (sl_pts * TMF_POINT_VALUE))))

            sim = _simulate_1m_bar_trade(
                tx_latest_1m, rule["entry_time"], rule["dir_code"],
                sl_pts=sl_pts, tp_pts=tp_pts, exit_time_str=rule["exit_time"], cost_pts=6.0
            )
            if sim is None:
                continue

            net_ntd = int(round(sim["net_pts"] * TMF_POINT_VALUE * tmf_lots, 0))
            rec = {
                "id": tid,
                "strat_id": rule["strat_id"],
                "strat_name": rule["strat_name"],
                "asset": "futures",
                "code": "TX",
                "name": "台指期(當沖)",
                "direction": rule["direction"],
                "entry_date": latest_date,
                "exit_date": latest_date,
                "entry_time": sim["entry_time"],
                "exit_time": sim["exit_time"],
                "entry_price": sim["entry_price"],
                "exit_price": sim["exit_price"],
                "hold_days": 0,
                "days_held": 0,
                "atr3_ref": round(atr3_ref, 1),
                "stop_pts": sl_pts,
                "tmf_lots": tmf_lots,
                "net_pnl": sim["net_pts"],
                "net_ntd": net_ntd,
                "unit": "點",
                "exit_reason": f"{sim['exit_reason']}({sim['exit_time']})"
            }
            ledger["closed_trades"].append(rec)
            intraday_settled_msgs.append(
                f"• <b>[{rule['strat_name']}]</b> {tmf_lots}口微台 ({sim['entry_time']}進 {sim['entry_price']:,.0f} ➔ {sim['exit_time']}{sim['exit_reason']})：<b>{sim['net_pts']:+.1f} 點（{net_ntd:+,}元）</b>"
            )
            print(f"✅ 日內當沖自動結算入帳：{tid} -> {sim['net_pts']:+.1f} 點 ({net_ntd:+,}元)")
    except Exception as e:
        print(f"⚠️ 日內 1 分 K 結算與 ATR3 計算警告：{e}")

    return day_atr3, intraday_settled_msgs


def decrypt_ledger_vault():
    if not os.path.exists(ENCRYPTED_LEDGER_VAULT_PATH) or not ALPHA_LAB_PASSWORD:
        return None
    try:
        with open(ENCRYPTED_LEDGER_VAULT_PATH, "r", encoding="utf-8") as f:
            v = json.load(f)
        salt = base64.b64decode(v["salt"])
        iv = base64.b64decode(v["iv"])
        ct = base64.b64decode(v["ct"])
        iterations = int(v.get("iter", 150000))

        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=iterations,
        )
        key = kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))
        aesgcm = AESGCM(key)
        raw_bytes = aesgcm.decrypt(iv, ct, None)
        data = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(data, dict):
            data.setdefault("open_positions", [])
            data.setdefault("closed_trades", [])
            data.setdefault("pending_signals", [])
            print(
                f"🔓 已從加密金庫還原正式策略帳本："
                f"待進場 {len(data['pending_signals'])} 筆｜"
                f"持有中 {len(data['open_positions'])} 筆｜"
                f"已平倉 {len(data['closed_trades'])} 筆"
            )
            return data
    except Exception as e:
        print(f"⚠️ 解密 {ENCRYPTED_LEDGER_VAULT_PATH} 失敗：{e}")
    return None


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

    vault_data = decrypt_ledger_vault()
    if vault_data is not None:
        return vault_data

    return {
        "updated_at": "",
        "pending_signals": [],
        "open_positions": [],
        "closed_trades": []
    }


def save_encrypted_ledger_vault(ledger_data):
    if not ALPHA_LAB_PASSWORD:
        print("⚠️ 未設定 ALPHA_LAB_PASSWORD，跳過加密策略金庫輸出。")
        return

    raw_bytes = json.dumps(ledger_data, ensure_ascii=False, default=_json_default).encode("utf-8")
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
        json.dump(ledger, f, ensure_ascii=False, indent=2, default=_json_default)
