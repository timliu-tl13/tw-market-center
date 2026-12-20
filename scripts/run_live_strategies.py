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

    if "contract_date" in tx_raw.columns:
        c_ser = tx_raw["contract_date"].astype(str).str.strip()
        tx_raw = tx_raw[~c_ser.str.contains("/") & (c_ser.str.len() <= 6)].copy()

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
    for _, row in day_df.iterrows():
        d_str = str(row["date"])
        n_bar = night_map.get(d_str)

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
    tx["ma5"] = tx["close"].rolling(5).mean()
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["bias_ma5"] = (tx["close"] - tx["ma5"]) / tx["ma5"] * 100.0
    tx["bias_ma20"] = (tx["close"] - tx["ma20"]) / tx["ma20"] * 100.0
    return tx


def get_strat_risk_budget(strat_id, market_temp, is_long):
    cfg = STRATEGY_CONFIG[strat_id]
    base_ntd = ACCOUNT_EQUITY * BASE_RISK_PCT * cfg["risk_mult"]
    if is_long and (market_temp is None or market_temp <= 45) and strat_id != "S8":
        base_ntd *= 0.5
    return max(3000.0, base_ntd)


def run_live_strategies():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    active_count = len(STRATEGY_CONFIG)
    print(f"📡 啟動【正式上線策略庫（{active_count} 大精銳：2日內當沖＋6日線）】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    name_map = get_stock_name_map()
    market_temp, target_exp_pct, temp_cmd_txt = get_today_temperature()

    dash_chip_date, s1_dash_candidates = extract_s1_candidates_from_dashboard()
    base_universe = get_stock_universe()
    extra_codes = []
    for p in ledger["open_positions"]:
        if p.get("asset") == "stock" and p.get("code"):
            extra_codes.append(str(p["code"]).strip())
    for s in ledger["pending_signals"]:
        if s.get("asset") == "stock" and s.get("code"):
            extra_codes.append(str(s["code"]).strip())
    for s in s1_dash_candidates[:15]:
        c_str = str(s.get("c", "")).strip()
        if len(c_str) == 4:
            extra_codes.append(c_str)

    full_universe = list(dict.fromkeys(list(base_universe) + extra_codes))
    sdf = fetch_recent_stock_df(full_universe, days=120)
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
    skipped_s1_msgs = []

    # 步驟 0：以真實 1 分 K 結算最新交易日之日內當沖（I2b-B / I5-C），並取得今日盤中日盤 ATR3
    day_atr3, intraday_settled_msgs = get_day_session_atr3_and_settle_intraday(ledger, latest_date)
    exited_today_msgs.extend(intraday_settled_msgs)

    # 步驟 1：處理前一交易日盤後產生的 pending_signals -> 確認今日(T+1)開盤進場
    remaining_pending = []
    active_stock_codes = {p["code"] for p in ledger["open_positions"] if p["asset"] == "stock"}
    already_entered_ids = {p["id"] for p in ledger["open_positions"]} | {t["id"] for t in ledger["closed_trades"] if "id" in t}

    for sig in ledger["pending_signals"]:
        if sig.get("strat_id") not in STRATEGY_CONFIG:
            continue

        if str(sig.get("signal_date", "")) >= latest_date:
            remaining_pending.append(sig)
            continue

        code = sig["code"]
        pos_id = f"{sig['strat_id']}_{latest_date}_{code}"
        if pos_id in already_entered_ids:
            continue

        is_fut = sig["asset"] == "futures"
        if is_fut and tx_today:
            entry_sess = sig.get("entry_session", "day_open")
            open_p = float(tx_today["day_open"]) if entry_sess == "day_open" else float(tx_today["open"])
            sess_lbl = "日盤08:45開盤" if entry_sess == "day_open" else "夜盤15:00開盤"
            tmf_lots = int(sig.get("tmf_lots", 1))
            pos = {
                "id": pos_id,
                "strat_id": sig["strat_id"],
                "strat_name": sig["strat_name"],
                "asset": "futures",
                "code": "TX",
                "name": "台指期",
                "direction": sig["direction"],
                "entry_date": latest_date,
                "entry_session": entry_sess,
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
                f"• <b>[{sig['strat_name']}]</b> 台指期 ({sig['direction']}・<b>{tmf_lots}口微台</b>)｜{sess_lbl}進場 <b>{open_p:,.0f}</b>（15分K收盤停損 {pos['stop_pts']:.0f}點）"
            )
        elif (not is_fut) and code in stock_today:
            if len(active_stock_codes) >= MAX_CONCURRENT_STOCKS or code in active_stock_codes:
                continue

            q = stock_today[code]
            open_p = float(q["open"])
            prev_c = float(sig["signal_close"]) if float(sig.get("signal_close", 0) or 0) > 0 else float(q["prev_close"])
            gap_pct = (open_p - prev_c) / prev_c * 100.0 if prev_c > 0 else 0.0

            if sig["strat_id"] == "S1":
                if not (0.5 <= gap_pct <= 3.0 and q["vr1"] <= 0.85 and q["atr10_pct"] <= 6.0):
                    nm_s1 = sig.get("name") or name_map.get(code, code)
                    skip_txt = (
                        f"• [S1紀律略過] {code} {nm_s1}：開盤 {gap_pct:+.2f}%｜量比 {q['vr1']:.2f}x｜ATR10 {q['atr10_pct']:.1f}%"
                        f"（未同時滿足跳空+0.5~+3.0%與量縮≤0.85x）"
                    )
                    print(f"⏭️ {skip_txt}")
                    skipped_s1_msgs.append(skip_txt)
                    continue

            active_stock_codes.add(code)
            pos = {
                "id": pos_id,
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
                f"• <b>[{sig['strat_name']}]</b> {code} {pos['name']} ({sig['direction']}・配置{pos['alloc_ntd']/10000:.1f}萬)｜開盤進場 <b>{open_p:.2f}</b>"
            )

    ledger["pending_signals"] = remaining_pending

    # 步驟 2：檢查所有 open_positions（含同日重複執行防呆 last_eval_date）
    still_open = []
    for pos in ledger["open_positions"]:
        is_fut = pos["asset"] == "futures"
        is_long = pos["direction"] == "做多"
        already_evaluated_today = (pos.get("last_eval_date") == latest_date)

        if not already_evaluated_today:
            if pos["entry_date"] == latest_date:
                pos["days_held"] = 1
            else:
                pos["days_held"] = int(pos.get("days_held", 0)) + 1
            pos["last_eval_date"] = latest_date

        if is_fut and tx_today:
            entry_p = float(pos["entry_price"])
            close_p = float(tx_today["close"])
            tmf_lots = int(pos.get("tmf_lots", 1))

            if already_evaluated_today:
                unreal_pts = round(((close_p - entry_p) if is_long else (entry_p - close_p)) - 6.0, 1)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> 台指期 {tmf_lots}口微台（第 {pos['days_held']}/{pos['hold_days']} 日）：進 {entry_p:,.0f}｜現 {close_p:,.0f}｜浮動 <b>{unreal_pts:+.1f} 點</b>"
                )
                continue

            atr3_ref = float(pos.get("atr3_ref", 250.0))
            current_sl = float(pos.get("stop_pts", 250.0))
            best_prof = float(pos.get("best_profit_pts", 0.0))
            be_trig = pos.get("be_trig_pts")
            tr_trig = pos.get("trail_trig_pts")
            tr_back = pos.get("trail_back_pts")

            is_day1_dayopen = (pos["entry_date"] == latest_date) and (pos.get("entry_session", "day_open") == "day_open")
            if is_day1_dayopen:
                segments = [
                    ("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))
                ]
            else:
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
            stop_pct = float(pos.get("stop_pct", -4.5))

            if already_evaluated_today:
                unreal_pct = round((((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0)) - 0.25, 2)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']}（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:.2f}｜現價 {close_p:.2f}（浮動 <b>{unreal_pct:+.2f}%</b>｜保護線 {stop_pct:+.1f}%）"
                )
                continue

            worst_p = float(q["min"]) if is_long else float(q["max"])
            best_p = float(q["max"]) if is_long else float(q["min"])

            worst_ret = ((worst_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - worst_p) / pos["entry_price"] * 100.0)
            best_ret = ((best_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - best_p) / pos["entry_price"] * 100.0)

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

    # 步驟 3：掃描今日盤後最新數據 -> 產生下一交易日日線準備訊號
    raw_candidates = []
    month_num = dt_latest.month
    day_num = dt_latest.day
    is_bear_regime = (market_temp is None) or (market_temp <= 45)

    # 3A. ① 打黑K v5.0
    if s1_dash_candidates and (not dash_chip_date or dash_chip_date == latest_date):
        for idx_s1, s in enumerate(s1_dash_candidates):
            c = str(s.get("c", "")).strip()
            base_s1_alloc = 100_000
            r_row = stock_today.get(c, {})
            if r_row and float(r_row.get("atr10_pct", 0.0) or 0.0) > 6.0:
                continue
            eff_s1_alloc, risk_tags = evaluate_stock_risk_tags(r_row, base_s1_alloc)
            bs_val = int(s.get("bs", 1) or 1)
            vr_val = float(s.get("vr1") if s.get("vr1") is not None else (s.get("vr5", 1.0) or 1.0))
            s1_prio = STRATEGY_CONFIG["S1"]["priority"] - idx_s1 * 0.0001
            raw_candidates.append({
                "strat_id": "S1", "strat_name": "① 隔日打黑K v5.0 [B降級]",
                "priority": s1_prio,
                "asset": "stock", "code": c, "name": s.get("n", c),
                "direction": "放空", "hold_days": 1, "stop_pct": -4.0,
                "alloc_ntd": eff_s1_alloc,
                "signal_date": latest_date, "signal_close": float(s.get("p", 0) or (r_row.get("close", 0) if r_row else 0)),
                "note": f"B級降倉({eff_s1_alloc/10000:.1f}萬｜惡化{bs_val}分/量比{vr_val:.2f}x)｜明早跳空0.5~3.0%、ATR10≤6.0%且量縮≤0.85x才空｜{risk_tags}"
            })
    elif dash_chip_date and dash_chip_date != latest_date:
        print(f"⚠️ Dashboard 籌碼日期 ({dash_chip_date}) 與最新日K日期 ({latest_date}) 不同步，暫不產生過期 S1 訊號。")

    # 3B. ③、④、⑤ 個股多頭
    base_universe_set = set(base_universe)
    for code, r in stock_today.items():
        if code not in base_universe_set:
            continue
        nm = name_map.get(code, code)
        c_px = float(r["close"])
        dyn_stock_sl = -round(float(np.clip(r["atr3_pct"] * 1.5, 3.5, 6.5)), 2)
        base_alloc_b = 50_000 if is_bear_regime else 100_000
        alloc_b, risk_tags = evaluate_stock_risk_tags(r, base_alloc_b)
        regime_tag = f"{'低溫控倉' if is_bear_regime else 'B級輕倉'}{alloc_b/10000:.1f}萬"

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
                "note": f"{regime_tag}｜投信認養動能（停損 {dyn_stock_sl}%，賺5%保本）｜{risk_tags}"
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
                    "note": f"{regime_tag}｜旺季土洋雙買量縮（停損 {dyn_stock_sl}%）｜{risk_tags}"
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
                    "note": f"{regime_tag}｜營收公布前法人量縮卡位（停損 {dyn_stock_sl}%）｜{risk_tags}"
                })

    # 3C. ⑦、⑧ 台指期日線策略（皆對齊隔日 08:45 日盤開盤進場）
    if tx_today:
        c_tx = float(tx_today["close"])
        atr3 = float(tx_today["atr_3"])
        nxt_td = get_next_trading_day_approx(dt_latest)
        txo_latest = load_latest_txo_features()
        txo_is_fresh = bool(txo_latest and txo_latest.get("date") == latest_date)
        if txo_latest and not txo_is_fresh:
            print(f"⚠️ TXO 快取日期 ({txo_latest.get('date')}) 尚未更新至 {latest_date}，S7 暫不觸發以免引用舊值。")

        pc_bias20 = txo_latest["txo_pc_bias20"] if txo_is_fresh else None
        vix_chg = txo_latest["txo_vix_chg"] if txo_is_fresh else None

        s7_base_hit = (tx_today["inst_total_yi"] < -100.0) and (tx_today["basis_pct"] > 0.25)
        s7_pc_ok = (pc_bias20 is not None) and (pc_bias20 < 0.0)
        if s7_base_hit and s7_pc_ok:
            is_high_conv = (vix_chg is not None) and (vix_chg > 0.0)
            s7_risk_pct = BASE_RISK_PCT if is_high_conv else (BASE_RISK_PCT * STRATEGY_CONFIG["S7"]["risk_mult"])
            bud_s7 = max(3000.0, ACCOUNT_EQUITY * s7_risk_pct)
            s7_strat_name = "⑦ 法人賣超正價差空 [AAA]" if is_high_conv else "⑦ 法人賣超正價差空 [AA]"
            s7_tier_tag = (
                f"🏆 AAA高確信加碼(1.5%風險｜VIX同步上升 {vix_chg:+.2f})"
                if is_high_conv else
                f"✅ AA常態進場(1.0%風險｜P/C乖離 {pc_bias20:+.2f})"
            )

            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            be_s7 = round(atr3 * 0.45, 0)
            tr_t7 = round(atr3 * 0.90, 0)
            tr_b7 = round(atr3 * 0.45, 0)
            lots_s7 = max(1, min(MAX_TMF_LOTS, int(bud_s7 // (sl_s7 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S7", "strat_name": s7_strat_name,
                "priority": STRATEGY_CONFIG["S7"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3,
                "stop_pts": sl_s7, "be_trig_pts": be_s7, "trail_trig_pts": tr_t7, "trail_back_pts": tr_b7,
                "tmf_lots": lots_s7,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"{s7_tier_tag}｜明早08:45日盤進 {lots_s7}口微台｜停損 {sl_s7:.0f}點｜賺{be_s7:.0f}保本｜賺{tr_t7:.0f}回吐{tr_b7:.0f}停利"
            })

        if is_third_wednesday(nxt_td) and tx_today["bias_ma20"] > 0 and tx_today["foreign_yi"] > 0:
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            tr_t8 = round(atr3 * 0.90, 0)
            tr_b8 = round(atr3 * 0.45, 0)
            bud_s8 = get_strat_risk_budget("S8", market_temp, is_long=True)
            lots_s8 = max(1, min(MAX_TMF_LOTS, int(bud_s8 // (sl_s8 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S8", "strat_name": "⑧ 月結算日偏多順勢 [AA]",
                "priority": STRATEGY_CONFIG["S8"]["priority"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "做多", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3,
                "stop_pts": sl_s8, "be_trig_pts": None, "trail_trig_pts": tr_t8, "trail_back_pts": tr_b8,
                "tmf_lots": lots_s8,
                "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AA級1.0%風險｜明早08:45日盤進 {lots_s8}口微台｜停損 {sl_s8:.0f}點｜賺{tr_t8:.0f}回吐{tr_b8:.0f}停利"
            })

    raw_candidates.sort(key=lambda x: x["priority"], reverse=True)
    open_stock_cnt = sum(1 for p in still_open if p["asset"] == "stock")
    avail_slots = max(0, MAX_CONCURRENT_STOCKS - open_stock_cnt)
    seen_codes = {p["code"] for p in still_open if p["asset"] == "stock"}
    selected_signals = []
    stock_added = 0
    short_added = 0

    for cand in raw_candidates:
        if cand["asset"] == "futures":
            selected_signals.append(cand)
        else:
            if cand["code"] in seen_codes:
                continue
            if cand["direction"] == "做多" and stock_added >= avail_slots:
                continue
            if cand["direction"] == "放空":
                if short_added >= MAX_DAILY_SHORTS:
                    continue
                short_added += 1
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

    # 步驟 4：組裝 8 大精銳累計績效與今日日內當沖戰備參數，發送 Telegram 晨報
    is_monday = now_tw.weekday() == 0

    i2b_sl = round(float(np.clip(day_atr3 * 0.55, 70.0, 900.0)), 0)
    i2b_tp = round(i2b_sl * 1.5, 0)
    i2b_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.010) // (i2b_sl * TMF_POINT_VALUE))))

    i5_sl = round(float(np.clip(day_atr3 * 0.60, 70.0, 900.0)), 0)
    i5_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.005) // (i5_sl * TMF_POINT_VALUE))))

    intraday_ready_lines = [
        f"• <b>[09:15 I2b-B 開高翻黑空｜AA 1.0%]</b> 日盤ATR3={day_atr3:.0f}點 ➔ 建議 <b>{i2b_lots}口微台</b>｜停損 <b>{i2b_sl:.0f}點</b>｜停利 <b>{i2b_tp:.0f}點</b>（13:30平）",
        f"• <b>[09:30 I5-C 開低翻紅多｜B 0.5%]</b> 日盤ATR3={day_atr3:.0f}點 ➔ 建議 <b>{i5_lots}口微台</b>｜停損 <b>{i5_sl:.0f}點</b>（<b>11:30準時平倉</b>）"
    ]

    strat_catalog = [
        ("I2b", "⚡ 09:15 開高台積翻黑空 [AA]", "點"),
        ("I5",  "⚡ 09:30 開低電金翻紅多 [B]",  "點"),
        ("S7",  "⑦ 法人賣超正價差空 [AA/AAA]",  "點"),
        ("S8",  "⑧ 月結算日偏多順勢 [AA]",      "點"),
        ("S1",  "① 個股隔日打黑K v5.0 [B降級]", "%"),
        ("S3",  "③ Wave_Long v3.0 [B]",         "%"),
        ("S4",  "④ 除權息土洋雙買 [B]",         "%"),
        ("S5",  "⑤ 營收前法人潛伏 [B]",         "%"),
    ]
    summary_lines = []
    has_closed = False
    for sid, sname, unit in strat_catalog:
        trs = [t for t in ledger["closed_trades"] if t["strat_id"] == sid]
        if not trs:
            summary_lines.append(f"• {sname}：尚無已平倉紀錄（監控中）")
        else:
            has_closed = True
            cnt = len(trs)
            wins = sum(1 for t in trs if t["net_pnl"] > 0)
            wr = wins / cnt * 100.0
            tot = sum(t["net_pnl"] for t in trs)
            fmt_tot = f"{tot:+.1f} 點" if unit == "點" else f"{tot:+.2f}%"
            ntd_sum = sum(int(t.get("net_ntd", 0) or 0) for t in trs)
            ntd_tag = f"（{ntd_sum:+,}元）" if (unit == "點" and ntd_sum != 0) else ""
            summary_lines.append(f"• <b>{sname}</b>：{cnt}筆｜勝率 <b>{wr:.0f}%</b>｜累計 <b>{fmt_tot}</b>{ntd_tag}")

    next_sig_lines = []
    for s in [x for x in ledger["pending_signals"] if x["signal_date"] == latest_date]:
        label_target = "台指期 TX (08:45日盤)" if s["asset"] == "futures" else f"{s['code']} {s['name']}"
        next_sig_lines.append(f"• <b>[{s['strat_name']}]</b> {label_target}（{s['direction']}）➔ {s['note']}")

    if market_temp is None:
        regime_status_txt = f"<b>讀取失敗</b>（🟡 {temp_cmd_txt}）"
    else:
        exp_str = f"｜目標曝險 <b>{target_exp_pct:+}%</b>" if target_exp_pct is not None else ""
        regime_status_txt = f"<b>{market_temp} / 100</b>{exp_str}｜{temp_cmd_txt}"
    atr_txt = f"｜全天候ATR3：<b>{tx_today['atr_3']:.0f}點</b>｜日盤ATR3：<b>{day_atr3:.0f}點</b>" if tx_today else f"｜日盤ATR3：<b>{day_atr3:.0f}點</b>"

    entry_display = list(entered_today_msgs)
    if skipped_s1_msgs:
        entry_display.extend(skipped_s1_msgs)

    if is_monday:
        report = [
            f"📡 <b>【正式上線策略庫（{active_count} 大精銳・週一完整戰報）】</b>（{latest_date} 基準）",
            f"🌡️ 市場溫度：{regime_status_txt}{atr_txt}",
            "━━━━━━━━━━━━━━━━━━",
            "<b>⚡ 零、今日盤中當沖戰備參數（自動推播 09:15 / 09:30）</b>",
            *intraday_ready_lines,
            "━━━━━━━━━━━━━━━━━━",
            "<b>💰 一、前日到期／當沖結算（已實現損益）</b>",
            *(exited_today_msgs or ["• 前日無到期、觸停損或當沖結算部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>🚀 二、日線新進場部位（T+1 執行）</b>",
            *(entry_display or ["• 前日無日線新成交進場部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>📦 三、目前持有中波段部位（浮動損益）</b>",
            *(holding_msgs or ["• 目前無持有中波段部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>🎯 四、今日開盤準備進場訊號（日線策略）</b>",
            *(next_sig_lines or ["• 前日盤後無符合條件之日線新觸發訊號"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>📊 五、8 大精銳累計虛擬實盤總表</b>",
            *summary_lines
        ]
        send_telegram_text("\n".join(report), label="正式上線策略週一完整戰報")
    else:
        report = [
            f"🌅 <b>【晨間戰情與 {active_count} 大精銳】</b>（{latest_date} 基準）",
            f"🌡️ 市場溫度：{regime_status_txt}{atr_txt}",
            "━━━━━━━━━━━━━━━━━━",
            "<b>⚡ 今日盤中當沖戰備（09:15 / 09:30）</b>",
            *intraday_ready_lines,
        ]
        if exited_today_msgs:
            report.extend(["━━━━━━━━━━━━━━━━━━", "<b>💰 前日結算／當沖入帳</b>", *exited_today_msgs])
        if entry_display:
            report.extend(["━━━━━━━━━━━━━━━━━━", "<b>🚀 日線新進場與檢核</b>", *entry_display])
        if holding_msgs:
            report.extend(["━━━━━━━━━━━━━━━━━━", "<b>📦 持有中部位</b>", *holding_msgs])
        if next_sig_lines:
            report.extend(["━━━━━━━━━━━━━━━━━━", "<b>🎯 今日開盤準備訊號</b>", *next_sig_lines])

        if has_closed:
            report.extend(["━━━━━━━━━━━━━━━━━━", "<b>📊 累計實盤</b>", *summary_lines])
        else:
            report.append(f"📊 累計實盤：{active_count} 策略皆尚無已平倉紀錄（持續監控中）")

        send_telegram_text("\n".join(report), label="正式上線策略晨間精簡戰報")

    print("🎉 正式上線 8 大精銳策略庫每日進出場追蹤與加密輸出完成！")


if __name__ == "__main__":
    run_live_strategies()
