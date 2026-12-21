import os
import sys
import json
import base64
from glob import glob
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
    send_telegram_text,
    DASHBOARD_DATA_PATH,
    ALPHA_LAB_PASSWORD,
    TX_1M_CACHE_PATH
)
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

try:
    from build_and_backtest_intraday_breadth import _clean_tx_1m_frame
except Exception:
    _clean_tx_1m_frame = None

REGISTRY_PATH = "public/strategy_registry.json"
LEDGER_PATH = "data/live_strategies_ledger.json"
LEGACY_LEDGER_PATH = "data/live_7_strategies_ledger.json"
ENCRYPTED_LEDGER_VAULT_PATH = "public/live_strategies_vault.json"
REGIME_PATH = "public/market_regime_backtest.json"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"

ACCOUNT_EQUITY = 1_000_000
BASE_RISK_PCT = 0.015
TMF_POINT_VALUE = 10
MAX_TMF_LOTS = 15
MAX_CONCURRENT_STOCKS = 3
MAX_DAILY_SHORTS = 2

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}

DEFAULT_STRATEGIES = [
    {"id": "I2b", "name": "⚡ 09:15 開高台積翻黑空 (Parkinson・週三休兵)", "asset_type": "futures", "tier": "AA", "risk_pct": 0.010, "risk_mult": 0.67, "priority": 1.45, "active": True},
    {"id": "I6",  "name": "⚡ 09:30 平開強電子擴散多 (Parkinson 1.5R)",    "asset_type": "futures", "tier": "B",  "risk_pct": 0.005, "risk_mult": 0.34, "priority": 1.22, "active": True},
    {"id": "I5",  "name": "⚡ 09:30 開低電金翻紅多 (11:30快閃)",           "asset_type": "futures", "tier": "B",  "risk_pct": 0.005, "risk_mult": 0.34, "priority": 1.15, "active": True},
    {"id": "S7",  "name": "⑦ 法人賣超正價差空 (TXO濾網)",                  "asset_type": "futures", "tier": "AA", "risk_pct": 0.010, "risk_mult": 0.67, "priority": 1.31, "active": True},
    {"id": "S8",  "name": "⑧ 月結算日偏多順勢",                             "asset_type": "futures", "tier": "AA", "risk_pct": 0.010, "risk_mult": 0.67, "priority": 1.25, "active": True},
    {"id": "S1",  "name": "① 隔日打黑K v5.0 (09:15無量誘多空)",            "asset_type": "stock",   "tier": "B",  "risk_pct": 0.005, "risk_mult": 0.35, "priority": 0.95, "active": True},
    {"id": "S2",  "name": "② 隔日沖爆量破VWAP空 (09:15當沖空)",            "asset_type": "stock",   "tier": "B",  "risk_pct": 0.005, "risk_mult": 0.35, "priority": 0.98, "active": True},
]


def load_active_strategy_config():
    """從單一來源 public/strategy_registry.json 載入正式上線策略清單"""
    items = DEFAULT_STRATEGIES
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f)
            raw = [x for x in reg.get("strategies", []) if x.get("active", True)]
            if raw:
                items = raw
        except Exception as e:
            print(f"⚠️ 讀取 {REGISTRY_PATH} 失敗，改用內建 7 大精銳：{e}")
    return {x["id"]: x for x in items}, items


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
    return len(c) != 4 or c.startswith(("28", "58", "60", "00")) or (c in HEAVY_EXCLUDE)


def has_single_stock_chip_data(s):
    return (
        abs(float(s.get("d1", 0) or 0)) > 0.001
        or abs(float(s.get("mf1", 0) or 0)) > 0.001
        or abs(float(s.get("mf5", 0) or 0)) > 0.001
    )


def extract_s1_and_s2_pool_from_dashboard():
    if not os.path.exists(DASHBOARD_DATA_PATH):
        return "", [], 0
    try:
        with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
            dash = json.load(f)
    except Exception as e:
        print(f"⚠️ 讀取 {DASHBOARD_DATA_PATH} 失敗：{e}")
        return "", [], 0

    chip_date = str(dash.get("v7_trade_date") or dash.get("trade_date") or "").strip()
    v7 = dash.get("v7_stocks", [])
    quotes_map = dash.get("all_quotes", {})
    v7_map = {str(s.get("c", "")).strip(): s for s in v7}

    # 統計 S2 隔日沖觀察母體檔數（昨漲 ≥ +5.5% 且成交金額 ≥ 8,000 萬普通股）
    s2_watch_cnt = 0
    for raw_c in set(list(quotes_map.keys()) + list(v7_map.keys())):
        c = str(raw_c).strip()
        if len(c) != 4 or (not c.isdigit()) or c.startswith(("00", "28", "58", "60")):
            continue
        v_it = v7_map.get(c, {})
        if v_it.get("news_risk"):
            continue
        q_it = quotes_map.get(c, {})
        p_val = float(v_it.get("p") or q_it.get("p") or 0)
        chg_val = float(v_it.get("chg") if v_it.get("chg") is not None else (q_it.get("chg") or 0))
        vol_val = float(v_it.get("v") or q_it.get("v") or 0)
        if p_val >= 15.0 and chg_val >= 5.5 and vol_val > 0 and (p_val * vol_val >= 80_000):
            s2_watch_cnt += 1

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
    return chip_date, candidates[:30], s2_watch_cnt


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def get_next_trading_day_approx(dt_obj):
    nxt = dt_obj + timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += timedelta(days=1)
    return nxt


def get_today_temperature():
    if not os.path.exists(REGIME_PATH):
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

    return alloc, ("｜".join(tags) if tags else "風險正常")


def load_latest_txo_features(txo_cache_path=TXO_CACHE_PATH):
    if not os.path.exists(txo_cache_path):
        return None
    try:
        txo_df = pd.read_parquet(txo_cache_path).sort_values("date")
        if txo_df.empty:
            return None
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
    exit_reason = "收盤平倉"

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


def _calc_vol_from_daily_ohlc(ohlc_df):
    if ohlc_df.empty:
        return 350.0, 350.0
    rng = ohlc_df["d_high"] - ohlc_df["d_low"]
    atr3 = round(float(rng.tail(3).mean()), 1)
    park5 = None
    if calc_parkinson_range_pts is not None and len(ohlc_df) >= 5:
        park5 = calc_parkinson_range_pts(
            ohlc_df["d_high"].to_numpy(dtype=float),
            ohlc_df["d_low"].to_numpy(dtype=float),
            ohlc_df["d_close"].to_numpy(dtype=float),
            window=5
        )
    if park5 is None or park5 <= 0:
        park5 = atr3
    return atr3, round(float(park5), 1)


def get_day_vol_and_settle_intraday(ledger, latest_date, strat_cfg):
    """
    1. 計算今日戰備用 day_atr3 與 day_park5；
    2. 嚴格以 < latest_date 之波動率計算停損，並以 1 分 K 結算 latest_date 之 I2b(週三休兵) / I6(強電子順勢多) / I5-C(開低翻紅多)。
    """
    today_atr3, today_park5 = 350.0, 350.0
    intraday_settled_msgs = []

    if not os.path.exists(TX_1M_CACHE_PATH):
        return today_atr3, today_park5, intraday_settled_msgs

    try:
        raw_1m = pd.read_parquet(TX_1M_CACHE_PATH)
        m_df = _clean_tx_1m_frame(raw_1m) if _clean_tx_1m_frame is not None else raw_1m
        if m_df.empty or not {"date", "time", "open", "max", "min", "close"}.issubset(set(m_df.columns)):
            return today_atr3, today_park5, intraday_settled_msgs

        m_df["date"] = m_df["date"].astype(str).str.slice(0, 10)
        m_df["t5"] = m_df["time"].astype(str).str.slice(0, 5)
        day_m = m_df[(m_df["date"] <= latest_date) & (m_df["t5"] >= "08:45") & (m_df["t5"] <= "13:45")].sort_values(["date", "t5"])
        if day_m.empty:
            return today_atr3, today_park5, intraday_settled_msgs

        daily_ohlc = day_m.groupby("date", as_index=False).agg(
            d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last")
        ).sort_values("date")
        today_atr3, today_park5 = _calc_vol_from_daily_ohlc(daily_ohlc)

        if not os.path.exists(INTRADAY_FEAT_PATH):
            return today_atr3, today_park5, intraday_settled_msgs

        fdf = pd.read_parquet(INTRADAY_FEAT_PATH)
        fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
        row_sub = fdf[fdf["date"] == latest_date]
        tx_latest_1m = day_m[day_m["date"] == latest_date]
        if row_sub.empty or len(tx_latest_1m) < 30:
            return today_atr3, today_park5, intraday_settled_msgs

        prev_ohlc = daily_ohlc[daily_ohlc["date"] < latest_date]
        settle_atr3, settle_park5 = _calc_vol_from_daily_ohlc(prev_ohlc) if not prev_ohlc.empty else (today_atr3, today_park5)

        g30 = tx_latest_1m[tx_latest_1m["t5"] <= "09:30"]
        if not g30.empty:
            p30 = float(g30.iloc[-1]["close"])
            hi30, lo30 = float(g30["max"].max()), float(g30["min"].min())
            pos30 = (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        else:
            pos30 = 0.5

        latest_wd = datetime.strptime(latest_date, "%Y-%m-%d").weekday()
        r = row_sub.iloc[-1].to_dict()
        existing_ids = {t.get("id") for t in ledger.get("closed_trades", [])}

        i2b_price_hit = (float(r["tx_gap_pct"]) >= 0.15) and (float(r["s15_tsmc_ret"]) <= 0.0) and (float(r["s15_tech_bk"]) >= 0.65)
        if i2b_price_hit and latest_wd == 2:
            intraday_settled_msgs.append(
                f"• [方案B週三避險略過] {latest_date} 雖達 I2b 價量條件，因逢週三週選結算 SKIP 休兵未進場"
            )

        intraday_rules = [
            {
                "strat_id": "I2b",
                "strat_name": strat_cfg.get("I2b", {}).get("name", "⚡ 09:15 開高台積翻黑空 (Parkinson・週三休兵)"),
                "direction": "放空", "dir_code": "short",
                "hit": (latest_wd != 2) and i2b_price_hit,
                "entry_time": "09:16", "exit_time": "13:30",
                "vol_ref": settle_park5, "sl_mult": 0.55, "tp_r": 1.5, "risk_pct": 0.010,
            },
            {
                "strat_id": "I6",
                "strat_name": strat_cfg.get("I6", {}).get("name", "⚡ 09:30 平開強電子擴散多 (Parkinson 1.5R)"),
                "direction": "做多", "dir_code": "long",
                "hit": (-0.25 < float(r["tx_gap_pct"]) <= 0.80) and (pos30 >= 0.65) and (float(r["s30_tech_ret"]) >= 0.35) and (float(r["s30_core_bk"]) <= 0.25),
                "entry_time": "09:31", "exit_time": "13:30",
                "vol_ref": settle_park5, "sl_mult": 0.55, "tp_r": 1.5, "risk_pct": 0.005,
            },
            {
                "strat_id": "I5",
                "strat_name": strat_cfg.get("I5", {}).get("name", "⚡ 09:30 開低電金翻紅多 (11:30快閃)"),
                "direction": "做多", "dir_code": "long",
                "hit": (float(r["tx_gap_pct"]) <= -0.25) and (float(r["s30_core_bk"]) <= 0.30) and (float(r["s30_tech_ret"]) >= 0.30),
                "entry_time": "09:31", "exit_time": "11:30",
                "vol_ref": settle_atr3, "sl_mult": 0.60, "tp_r": None, "risk_pct": 0.005,
            }
        ]

        for rule in intraday_rules:
            if (rule["strat_id"] not in strat_cfg) or (not rule["hit"]):
                continue
            tid = f"{rule['strat_id']}_{latest_date}_TX"
            if tid in existing_ids:
                continue

            sl_pts = round(float(np.clip(rule["vol_ref"] * rule["sl_mult"], 70.0, 900.0)), 0)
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
                "vol_ref": round(rule["vol_ref"], 1),
                "stop_pts": sl_pts,
                "tmf_lots": tmf_lots,
                "net_pnl": sim["net_pts"],
                "net_ntd": net_ntd,
                "unit": "點",
                "exit_reason": f"{sim['exit_reason']}({sim['exit_time']})"
            }
            ledger["closed_trades"].append(rec)
            intraday_settled_msgs.append(
                f"• <b>[{rule['strat_name']}]</b> {tmf_lots}口微台 ({sim['entry_time']}進 {sim['entry_price']:,.0f} ➔ {sim['exit_time']} {sim['exit_reason']})：<b>{sim['net_pts']:+.1f} 點（{net_ntd:+,}元）</b>"
            )
            print(f"✅ 日內當沖自動結算入帳：{tid} -> {sim['net_pts']:+.1f} 點 ({net_ntd:+,}元)")
    except Exception as e:
        print(f"⚠️ 日內 1 分 K 結算與波動計算警告：{e}")

    return today_atr3, today_park5, intraday_settled_msgs


def settle_s2_stock_5m_intraday(ledger, latest_date, strat_cfg, name_map):
    """以本地全市場 5 分 K 快取自動結算 latest_date 之 S2（09:15 隔日沖爆量破VWAP空 ➔ 13:20 尾盤補，扣 0.30% 稅費滑價）"""
    settled_msgs = []
    if "S2" not in strat_cfg:
        return settled_msgs

    try:
        daily_files = sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
        recent_files = [fp for fp in daily_files if os.path.basename(fp).replace(".parquet", "") <= latest_date][-5:]
        frames = [pd.read_parquet(fp) for fp in recent_files]

        if len(recent_files) < 3:
            monthly_files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet")))[-1:]
            for mfp in monthly_files:
                mdf = pd.read_parquet(mfp)
                mdf = mdf[mdf["date"].astype(str) <= latest_date]
                last_m_dates = sorted(mdf["date"].astype(str).unique().tolist())[-4:]
                frames.insert(0, mdf[mdf["date"].isin(last_m_dates)])

        if not frames:
            return settled_msgs

        df = pd.concat(frames, ignore_index=True)
        df["code"] = df["code"].astype(str).str.strip()
        df["date"] = df["date"].astype(str).str.slice(0, 10)
        df["time"] = df["time"].astype(str).str.slice(0, 5)
        df = df[
            (df["date"] <= latest_date)
            & (df["code"].str.len() == 4)
            & df["code"].str.isdigit()
            & (~df["code"].str.startswith(("00", "28", "58", "60")))
        ].copy()
        if df.empty or (latest_date not in df["date"].values):
            return settled_msgs

        df = df.drop_duplicates(["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)
        daily = df.groupby(["code", "date"], as_index=False).agg(
            d_open=("open", "first"), d_close=("close", "last"), d_vol=("volume", "sum")
        ).sort_values(["code", "date"]).reset_index(drop=True)

        if daily["date"].nunique() < 3:
            return settled_msgs

        daily["prev_c"] = daily.groupby("code")["d_close"].shift(1)
        daily["prev2_c"] = daily.groupby("code")["d_close"].shift(2)
        daily["prev_vol"] = daily.groupby("code")["d_vol"].shift(1)
        daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
        daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]

        today_base = daily[
            (daily["date"] == latest_date)
            & (daily["prev_c"] >= 15.0)
            & (daily["prev_amt"] >= 8e7)
            & (daily["prev_vol"] > 0)
            & (daily["prev_ret"] >= 5.5)
        ].copy()
        if today_base.empty:
            return settled_msgs

        df_today = df[(df["date"] == latest_date) & (df["code"].isin(today_base["code"].unique()))].copy()
        df_today["tp_v"] = ((df_today["high"].astype(float) + df_today["low"].astype(float) + df_today["close"].astype(float)) / 3.0) * df_today["volume"].astype(float)

        s15 = df_today[df_today["time"] <= "09:10"].groupby("code", as_index=False).agg(
            op0900=("open", "first"), hi_s=("high", "max"), lo_s=("low", "min"),
            cl_s=("close", "last"), vol_s=("volume", "sum"), pv_s=("tp_v", "sum")
        )
        s15["vwap_s"] = s15["pv_s"] / s15["vol_s"].replace(0, np.nan)
        m15 = today_base.merge(s15, on="code", how="inner")
        m15["gap_pct"] = (m15["op0900"] - m15["prev_c"]) / m15["prev_c"] * 100.0
        m15["vol_share"] = m15["vol_s"] / m15["prev_vol"]

        cands = m15[
            (m15["gap_pct"] >= 1.0) & (m15["gap_pct"] <= 6.5)
            & (m15["vol_share"] >= 0.20)
            & (m15["cl_s"] < m15["vwap_s"])
            & (m15["cl_s"] < m15["op0900"])
        ].sort_values("vol_share", ascending=False).head(3)

        if cands.empty:
            return settled_msgs

        existing_ids = {t.get("id") for t in ledger.get("closed_trades", [])}
        sname = strat_cfg["S2"]["name"]

        for _, r in cands.iterrows():
            code = str(r["code"])
            tid = f"S2_{latest_date}_{code}"
            if tid in existing_ids:
                continue

            bars = df_today[(df_today["code"] == code) & (df_today["time"] >= "09:15") & (df_today["time"] <= "13:20")].sort_values("time")
            if len(bars) < 3 or str(bars.iloc[0]["time"]) != "09:15":
                continue

            entry_p = float(bars.iloc[0]["open"])
            prev_c = float(r["prev_c"])
            if entry_p <= prev_c * 0.985 or entry_p >= prev_c * 1.090:
                continue

            sl_p = min(entry_p * 1.045, max(float(r["hi_s"]) * 1.008, entry_p * 1.015))
            lu_p = prev_c * 1.098
            hi_arr = bars["high"].to_numpy(dtype=float)
            cl_arr = bars["close"].to_numpy(dtype=float)

            raw_ret = None
            exit_p = float(cl_arr[-1])
            exit_reason = "13:20尾盤回補"
            for idx_b in range(len(cl_arr)):
                if hi_arr[idx_b] >= lu_p:
                    raw_ret = -((lu_p - entry_p) / entry_p * 100.0 + 0.50)
                    exit_p = round(lu_p, 2)
                    exit_reason = "觸漲停回補懲罰"
                    break
                if hi_arr[idx_b] >= sl_p:
                    raw_ret = -((sl_p - entry_p) / entry_p * 100.0)
                    exit_p = round(sl_p, 2)
                    exit_reason = "破早盤高點停損"
                    break
            if raw_ret is None:
                raw_ret = (entry_p - exit_p) / entry_p * 100.0

            net_pct = round(float(raw_ret - 0.30), 2)
            nm = name_map.get(code, code)
            rec = {
                "id": tid,
                "strat_id": "S2",
                "strat_name": sname,
                "asset": "stock",
                "code": code,
                "name": nm,
                "direction": "放空",
                "entry_date": latest_date,
                "exit_date": latest_date,
                "entry_price": round(entry_p, 2),
                "exit_price": round(exit_p, 2),
                "hold_days": 0,
                "days_held": 0,
                "alloc_ntd": 100_000,
                "net_pnl": net_pct,
                "unit": "%",
                "exit_reason": exit_reason
            }
            ledger["closed_trades"].append(rec)
            settled_msgs.append(
                f"• <b>[{sname}]</b> {code} {nm} (09:15空 {entry_p:.2f} ➔ {exit_p:.2f} {exit_reason})：<b>{net_pct:+.2f}%</b>"
            )
            print(f"✅ S2 個股 5m 當沖自動結算入帳：{tid} -> {net_pct:+.2f}%")
    except Exception as e:
        print(f"⚠️ S2 個股 5 分 K 當沖結算警告：{e}")

    return settled_msgs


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

        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
        key = kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))
        raw_bytes = AESGCM(key).decrypt(iv, ct, None)
        data = json.loads(raw_bytes.decode("utf-8"))
        if isinstance(data, dict):
            data.setdefault("open_positions", [])
            data.setdefault("closed_trades", [])
            data.setdefault("pending_signals", [])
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
    return {"updated_at": "", "pending_signals": [], "open_positions": [], "closed_trades": []}


def save_encrypted_ledger_vault(ledger_data):
    if not ALPHA_LAB_PASSWORD:
        return
    raw_bytes = json.dumps(ledger_data, ensure_ascii=False, default=_json_default).encode("utf-8")
    salt = os.urandom(16)
    iv = os.urandom(12)
    iterations = 150000
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=iterations)
    key = kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))
    ciphertext = AESGCM(key).encrypt(iv, raw_bytes, None)

    vault_payload = {
        "v": 1, "alg": "AES-256-GCM", "kdf": "PBKDF2-SHA256", "iter": iterations,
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


def fetch_recent_stock_df(codes, days=90):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
    frames = []
    for code in codes:
        p_df = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=start_str, end_date=end_str)
        if p_df.empty:
            continue
        p_df = p_df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        for col in ["open", "max", "min", "close", "Trading_Volume"]:
            p_df[col] = p_df[col].apply(sfloat)
        p_df = p_df[p_df["close"] > 0].copy()
        if len(p_df) < 25:
            continue
        p_df["code"] = code
        p_df["vol_lots"] = p_df["Trading_Volume"] / 1000.0
        p_df["prev_close"] = p_df["close"].shift(1)
        p_df["range_pct"] = (p_df["max"] - p_df["min"]) / p_df["prev_close"] * 100.0
        p_df["ma20"] = p_df["close"].rolling(20).mean()
        p_df["bias_ma20"] = (p_df["close"] - p_df["ma20"]) / p_df["ma20"] * 100.0
        p_df["vr1"] = p_df["vol_lots"] / p_df["vol_lots"].shift(1).replace(0, np.nan)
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
            "date": d_str, "open": sess_open, "max": sess_high, "min": sess_low, "close": row["close"],
            "day_open": row["open"], "day_max": row["max"], "day_min": row["min"],
            "night_open": n_bar["open"] if n_bar else row["open"],
            "night_max": n_bar["max"] if n_bar else row["max"],
            "night_min": n_bar["min"] if n_bar else row["min"],
            "night_close": n_bar["close"] if n_bar else row["open"]
        })

    tx = pd.DataFrame(full_rows)
    prev_c = tx["close"].shift(1)
    tr = pd.concat([tx["max"] - tx["min"], (tx["max"] - prev_c).abs(), (tx["min"] - prev_c).abs()], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3).mean().fillna(250.0)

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
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["bias_ma20"] = (tx["close"] - tx["ma20"]) / tx["ma20"] * 100.0
    return tx


def run_live_strategies():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    strat_cfg, strat_list = load_active_strategy_config()
    active_count = len(strat_list)
    print(f"📡 啟動【正式上線策略庫（{active_count} 大精銳：單一來源＋方案B週三避險）】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    name_map = get_stock_name_map()
    market_temp, target_exp_pct, temp_cmd_txt = get_today_temperature()

    dash_chip_date, s1_dash_candidates, s2_watch_cnt = extract_s1_and_s2_pool_from_dashboard()
    target_codes = []
    for p in ledger["open_positions"]:
        if p.get("asset") == "stock" and p.get("code"):
            target_codes.append(str(p["code"]).strip())
    for s in ledger["pending_signals"]:
        if s.get("asset") == "stock" and s.get("code") and s.get("strat_id") in strat_cfg:
            target_codes.append(str(s["code"]).strip())
    for s in s1_dash_candidates[:15]:
        c_str = str(s.get("c", "")).strip()
        if len(c_str) == 4:
            target_codes.append(c_str)
    target_codes = list(dict.fromkeys(target_codes))

    sdf = fetch_recent_stock_df(target_codes, days=90) if target_codes else pd.DataFrame()
    tx = fetch_recent_full_session_tx(days=120)

    if sdf.empty and tx.empty:
        print("⚠️ 無法取得今日行情資料，結束追蹤。")
        return

    latest_date = str(tx["date"].max()) if not tx.empty else str(sdf["date"].max())
    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")

    stock_today = {}
    if not sdf.empty:
        for _, r in sdf[sdf["date"] == latest_date].iterrows():
            stock_today[str(r["code"])] = r.to_dict()

    tx_today = tx[tx["date"] == latest_date].iloc[-1].to_dict() if (not tx.empty and latest_date in tx["date"].values) else None

    entered_today_msgs = []
    exited_today_msgs = []
    holding_msgs = []
    skipped_s1_msgs = []

    # 步驟 0：以真實 1m / 5m 結算前日台指當沖 (I2b / I6 / I5-C) 與個股當沖 (S2)
    day_atr3, day_park5, intraday_settled_msgs = get_day_vol_and_settle_intraday(ledger, latest_date, strat_cfg)
    exited_today_msgs.extend(intraday_settled_msgs)
    s2_settled_msgs = settle_s2_stock_5m_intraday(ledger, latest_date, strat_cfg, name_map)
    exited_today_msgs.extend(s2_settled_msgs)

    # 步驟 1：處理 pending_signals
    remaining_pending = []
    active_stock_codes = {p["code"] for p in ledger["open_positions"] if p["asset"] == "stock"}
    already_entered_ids = {p["id"] for p in ledger["open_positions"]} | {t["id"] for t in ledger["closed_trades"] if "id" in t}

    for sig in ledger["pending_signals"]:
        if sig.get("strat_id") not in strat_cfg:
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
            tmf_lots = int(sig.get("tmf_lots", 1))
            pos = {
                "id": pos_id, "strat_id": sig["strat_id"], "strat_name": sig["strat_name"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": sig["direction"], "entry_date": latest_date, "entry_session": entry_sess,
                "entry_price": open_p, "hold_days": sig["hold_days"], "days_held": 0,
                "atr3_ref": float(sig.get("atr3_ref", 250.0)), "stop_pts": float(sig.get("stop_pts", 250.0)),
                "be_trig_pts": sig.get("be_trig_pts"), "trail_trig_pts": sig.get("trail_trig_pts"),
                "trail_back_pts": sig.get("trail_back_pts"), "best_profit_pts": 0.0, "tmf_lots": tmf_lots
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> 台指期 ({sig['direction']}・<b>{tmf_lots}口微台</b>)｜日盤08:45進場 <b>{open_p:,.0f}</b>（停損 {pos['stop_pts']:.0f}點）"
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
                    skipped_s1_msgs.append(
                        f"• [S1紀律略過] {code} {nm_s1}：開盤 {gap_pct:+.2f}%｜量比 {q['vr1']:.2f}x｜ATR10 {q['atr10_pct']:.1f}%"
                    )
                    continue

            active_stock_codes.add(code)
            pos = {
                "id": pos_id, "strat_id": sig["strat_id"], "strat_name": sig["strat_name"],
                "asset": "stock", "code": code, "name": sig.get("name") or name_map.get(code, code),
                "direction": sig["direction"], "entry_date": latest_date, "entry_price": open_p,
                "hold_days": sig["hold_days"], "days_held": 0,
                "alloc_ntd": int(sig.get("alloc_ntd", 100_000)),
                "stop_pct": float(sig.get("stop_pct", -4.0)), "best_profit_pct": 0.0
            }
            ledger["open_positions"].append(pos)
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> {code} {pos['name']} ({sig['direction']}・配置{pos['alloc_ntd']/10000:.1f}萬)｜開盤進場 <b>{open_p:.2f}</b>"
            )

    ledger["pending_signals"] = remaining_pending

    # 步驟 2：檢查所有 open_positions
    still_open = []
    for pos in ledger["open_positions"]:
        is_fut = pos["asset"] == "futures"
        is_long = pos["direction"] == "做多"
        already_evaluated_today = (pos.get("last_eval_date") == latest_date)
        if not already_evaluated_today:
            pos["days_held"] = 1 if pos["entry_date"] == latest_date else int(pos.get("days_held", 0)) + 1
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
            segments = [("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))] if is_day1_dayopen else [
                ("夜盤", float(tx_today["night_open"]), float(tx_today["night_max"]), float(tx_today["night_min"])),
                ("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))
            ]

            exited = False
            exit_raw_pts = 0.0
            exit_reason = ""
            for seg_name, s_open, s_hi, s_lo in segments:
                open_pnl = (s_open - entry_p) if is_long else (entry_p - s_open)
                if open_pnl <= -current_sl:
                    exited, exit_raw_pts, exit_reason = True, open_pnl, f"{seg_name}跳空觸價停損"
                    break
                worst_pnl = (s_lo - entry_p) if is_long else (entry_p - s_hi)
                best_pnl = (s_hi - entry_p) if is_long else (entry_p - s_lo)
                if worst_pnl <= -current_sl:
                    exited, exit_raw_pts = True, -current_sl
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
                    current_sl = min(current_sl, -(best_prof - eff_back))

            pos["stop_pts"] = round(current_sl, 1)
            pos["best_profit_pts"] = round(best_prof, 1)

            if not exited and pos["days_held"] >= pos["hold_days"]:
                exited = True
                exit_raw_pts = (close_p - entry_p) if is_long else (entry_p - close_p)
                exit_reason = f"抱滿{pos['hold_days']}日日盤收盤平倉"

            if exited:
                net_pts = round(exit_raw_pts - 6.0, 1)
                net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
                ledger["closed_trades"].append({
                    **pos, "exit_date": latest_date, "exit_price": close_p,
                    "net_pnl": net_pts, "net_ntd": net_ntd, "unit": "點", "exit_reason": exit_reason
                })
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
            stop_pct = float(pos.get("stop_pct", -4.0))
            if already_evaluated_today:
                unreal_pct = round((((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0)) - 0.25, 2)
                still_open.append(pos)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']}（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:.2f}｜現價 {close_p:.2f}（浮動 <b>{unreal_pct:+.2f}%</b>）"
                )
                continue

            worst_p = float(q["min"]) if is_long else float(q["max"])
            worst_ret = ((worst_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - worst_p) / pos["entry_price"] * 100.0)
            hit_stop = worst_ret <= stop_pct
            hit_time = pos["days_held"] >= pos["hold_days"]

            if hit_stop or hit_time:
                raw_pct = stop_pct if hit_stop else (((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0))
                net_pct = round(raw_pct - 0.25, 2)
                reason = "觸發停損" if hit_stop else f"抱滿{pos['hold_days']}日到期出場"
                ledger["closed_trades"].append({
                    **pos, "exit_date": latest_date, "exit_price": close_p,
                    "net_pnl": net_pct, "unit": "%", "exit_reason": reason
                })
                exited_today_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({reason})：進 {pos['entry_price']:.2f} ➔ 出 {close_p:.2f}｜<b>{net_pct:+.2f}%</b>"
                )
            else:
                still_open.append(pos)
                unreal_pct = round((((close_p - pos["entry_price"]) / pos["entry_price"] * 100.0) if is_long else ((pos["entry_price"] - close_p) / pos["entry_price"] * 100.0)) - 0.25, 2)
                holding_msgs.append(
                    f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']}（第 {pos['days_held']}/{pos['hold_days']} 日）：成本 {pos['entry_price']:.2f}｜現價 {close_p:.2f}（浮動 <b>{unreal_pct:+.2f}%</b>）"
                )
        else:
            still_open.append(pos)

    ledger["open_positions"] = still_open

    # 步驟 3：掃描今日盤後最新數據（日線排隊策略 S1、S7、S8）
    raw_candidates = []

    if "S1" in strat_cfg and s1_dash_candidates and (not dash_chip_date or dash_chip_date == latest_date):
        for idx_s1, s in enumerate(s1_dash_candidates):
            c = str(s.get("c", "")).strip()
            r_row = stock_today.get(c, {})
            if r_row and float(r_row.get("atr10_pct", 0.0) or 0.0) > 6.0:
                continue
            eff_s1_alloc, risk_tags = evaluate_stock_risk_tags(r_row, 100_000)
            bs_val = int(s.get("bs", 1) or 1)
            vr_val = float(s.get("vr1") if s.get("vr1") is not None else (s.get("vr5", 1.0) or 1.0))
            raw_candidates.append({
                "strat_id": "S1", "strat_name": strat_cfg["S1"]["name"],
                "priority": float(strat_cfg["S1"].get("priority", 0.95)) - idx_s1 * 0.0001,
                "asset": "stock", "code": c, "name": s.get("n", c),
                "direction": "放空", "hold_days": 1, "stop_pct": -4.0, "alloc_ntd": eff_s1_alloc,
                "signal_date": latest_date, "signal_close": float(s.get("p", 0) or (r_row.get("close", 0) if r_row else 0)),
                "note": f"B級({eff_s1_alloc/10000:.1f}萬｜惡化{bs_val}分/量比{vr_val:.2f}x)｜明早跳空0.5~3.0%、ATR10≤6.0%且量縮≤0.85x才空｜{risk_tags}"
            })

    if tx_today:
        c_tx = float(tx_today["close"])
        atr3 = float(tx_today["atr_3"])
        nxt_td = get_next_trading_day_approx(dt_latest)
        txo_latest = load_latest_txo_features()
        txo_is_fresh = bool(txo_latest and txo_latest.get("date") == latest_date)
        pc_bias20 = txo_latest["txo_pc_bias20"] if txo_is_fresh else None
        vix_chg = txo_latest["txo_vix_chg"] if txo_is_fresh else None

        if "S7" in strat_cfg and (tx_today["inst_total_yi"] < -100.0) and (tx_today["basis_pct"] > 0.25) and (pc_bias20 is not None) and (pc_bias20 < 0.0):
            is_high_conv = (vix_chg is not None) and (vix_chg > 0.0)
            s7_risk_pct = BASE_RISK_PCT if is_high_conv else 0.010
            bud_s7 = max(3000.0, ACCOUNT_EQUITY * s7_risk_pct)
            s7_tier_tag = (
                f"🏆 AAA高確信加碼(1.5%風險｜VIX上升 {vix_chg:+.2f})"
                if is_high_conv else f"✅ AA常態進場(1.0%風險｜P/C乖離 {pc_bias20:+.2f})"
            )
            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            be_s7, tr_t7, tr_b7 = round(atr3 * 0.45, 0), round(atr3 * 0.90, 0), round(atr3 * 0.45, 0)
            lots_s7 = max(1, min(MAX_TMF_LOTS, int(bud_s7 // (sl_s7 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S7", "strat_name": strat_cfg["S7"]["name"],
                "priority": float(strat_cfg["S7"].get("priority", 1.31)),
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "放空", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3, "stop_pts": sl_s7, "be_trig_pts": be_s7, "trail_trig_pts": tr_t7, "trail_back_pts": tr_b7,
                "tmf_lots": lots_s7, "signal_date": latest_date, "signal_close": c_tx,
                "note": f"{s7_tier_tag}｜明早08:45日盤進 {lots_s7}口微台｜停損 {sl_s7:.0f}點｜賺{be_s7:.0f}保本｜賺{tr_t7:.0f}回吐{tr_b7:.0f}停利"
            })

        if "S8" in strat_cfg and is_third_wednesday(nxt_td) and tx_today["bias_ma20"] > 0 and tx_today["foreign_yi"] > 0:
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            tr_t8, tr_b8 = round(atr3 * 0.90, 0), round(atr3 * 0.45, 0)
            bud_s8 = ACCOUNT_EQUITY * 0.010
            lots_s8 = max(1, min(MAX_TMF_LOTS, int(bud_s8 // (sl_s8 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S8", "strat_name": strat_cfg["S8"]["name"],
                "priority": float(strat_cfg["S8"].get("priority", 1.25)),
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": "做多", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3, "stop_pts": sl_s8, "be_trig_pts": None, "trail_trig_pts": tr_t8, "trail_back_pts": tr_b8,
                "tmf_lots": lots_s8, "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AA級1.0%風險｜明早08:45日盤進 {lots_s8}口微台｜停損 {sl_s8:.0f}點｜賺{tr_t8:.0f}回吐{tr_b8:.0f}停利"
            })

    raw_candidates.sort(key=lambda x: x["priority"], reverse=True)
    seen_codes = {p["code"] for p in still_open if p["asset"] == "stock"}
    selected_signals = []
    short_added = 0
    for cand in raw_candidates:
        if cand["asset"] == "futures":
            selected_signals.append(cand)
        else:
            if cand["code"] in seen_codes or short_added >= MAX_DAILY_SHORTS:
                continue
            seen_codes.add(cand["code"])
            short_added += 1
            selected_signals.append(cand)

    existing_keys = {(x["strat_id"], x["signal_date"], x["code"]) for x in ledger["pending_signals"]}
    for s in selected_signals:
        if (s["strat_id"], s["signal_date"], s["code"]) not in existing_keys:
            ledger["pending_signals"].append(s)

    ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    save_ledger(ledger)

    # 步驟 4：組裝 7 大精銳晨間戰報
    is_monday = now_tw.weekday() == 0
    today_tw_str = now_tw.strftime("%Y-%m-%d")
    prep_dt = now_tw if (today_tw_str > latest_date and now_tw.weekday() < 5) else get_next_trading_day_approx(dt_latest)
    prep_wd = prep_dt.weekday()

    i2b_sl = round(float(np.clip(day_park5 * 0.55, 70.0, 900.0)), 0)
    i2b_tp = round(i2b_sl * 1.5, 0)
    i2b_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.010) // (i2b_sl * TMF_POINT_VALUE))))

    i6_sl = round(float(np.clip(day_park5 * 0.55, 70.0, 900.0)), 0)
    i6_tp = round(i6_sl * 1.5, 0)
    i6_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.005) // (i6_sl * TMF_POINT_VALUE))))

    i5_sl = round(float(np.clip(day_atr3 * 0.60, 70.0, 900.0)), 0)
    i5_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.005) // (i5_sl * TMF_POINT_VALUE))))

    if prep_wd == 2:
        i2b_ready_line = f"• <b>[09:15 I2b 開高翻黑空｜週三結算避險]</b> 🛑 <b>今日方案B例行 SKIP 休兵 (0口)</b>｜避開週選結算 Gamma 釘住逆風（Parkinson5={day_park5:.0f}點）"
    elif prep_wd == 1:
        i2b_ready_line = f"• <b>[09:15 I2b 開高翻黑空｜🖤週二順風 AA 1.0%]</b> Parkinson5={day_park5:.0f}點 ➔ 建議 <b>{i2b_lots}口微台</b>｜停損 <b>{i2b_sl:.0f}點</b>｜停利 <b>{i2b_tp:.0f}點</b>（13:30平）"
    else:
        i2b_ready_line = f"• <b>[09:15 I2b 開高翻黑空｜AA 1.0%]</b> Parkinson5={day_park5:.0f}點 ➔ 建議 <b>{i2b_lots}口微台</b>｜停損 <b>{i2b_sl:.0f}點</b>｜停利 <b>{i2b_tp:.0f}點</b>（13:30平）"

    intraday_ready_lines = [
        i2b_ready_line,
        f"• <b>[09:15 S1無量空 ＋ S2隔日沖爆量空｜B級]</b> S1惡化候選 <b>{len(s1_dash_candidates)}檔</b>｜S2昨強勢母體 <b>{s2_watch_cnt}檔</b>（09:15即時掃描）",
        f"• <b>[09:30 I6 平開強電子多｜B 0.5%]</b> Parkinson5={day_park5:.0f}點 ➔ 建議 <b>{i6_lots}口微台</b>｜停損 <b>{i6_sl:.0f}點</b>｜停利 <b>{i6_tp:.0f}點</b>（13:30平）",
        f"• <b>[09:30 I5-C 開低翻紅多｜B 0.5%]</b> 日盤ATR3={day_atr3:.0f}點 ➔ 建議 <b>{i5_lots}口微台</b>｜停損 <b>{i5_sl:.0f}點</b>（<b>11:30準時平倉</b>）"
    ]

    summary_lines = []
    has_closed = False
    for s_item in strat_list:
        sid = s_item["id"]
        sname = s_item["name"]
        unit = "點" if s_item.get("asset_type") == "futures" else "%"
        trs = [t for t in ledger["closed_trades"] if t["strat_id"] == sid]
        if not trs:
            summary_lines.append(f"• {sname}：尚無已平倉紀錄（監控中）")
        else:
            has_closed = True
            cnt = len(trs)
            wr = sum(1 for t in trs if t["net_pnl"] > 0) / cnt * 100.0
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
    vol_txt = f"｜Parkinson5：<b>{day_park5:.0f}點</b>｜日盤ATR3：<b>{day_atr3:.0f}點</b>"

    entry_display = list(entered_today_msgs) + list(skipped_s1_msgs)

    if is_monday:
        report = [
            f"📡 <b>【正式上線策略庫（{active_count} 大精銳・週一完整戰報）】</b>（{latest_date} 基準）",
            f"🌡️ 市場溫度：{regime_status_txt}{vol_txt}",
            "━━━━━━━━━━━━━━━━━━",
            "<b>⚡ 零、今日盤中當沖戰備參數（09:15 / 09:30 自動推播）</b>",
            *intraday_ready_lines,
            "━━━━━━━━━━━━━━━━━━",
            "<b>💰 一、前日到期／當沖結算（已實現損益）</b>",
            *(exited_today_msgs or ["• 前日無到期、觸停損或當沖結算部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>🚀 二、日線新進場與檢核</b>",
            *(entry_display or ["• 前日無日線新成交進場部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>📦 三、目前持有中波段部位</b>",
            *(holding_msgs or ["• 目前無持有中波段部位"]),
            "━━━━━━━━━━━━━━━━━━",
            "<b>🎯 四、今日開盤準備進場訊號</b>",
            *(next_sig_lines or ["• 前日盤後無符合條件之日線新觸發訊號"]),
            "━━━━━━━━━━━━━━━━━━",
            f"<b>📊 五、{active_count} 大精銳累計虛擬實盤總表</b>",
            *summary_lines
        ]
        send_telegram_text("\n".join(report), label="正式上線策略週一完整戰報")
    else:
        report = [
            f"🌅 <b>【晨間戰情與 {active_count} 大精銳】</b>（{latest_date} 基準）",
            f"🌡️ 市場溫度：{regime_status_txt}{vol_txt}",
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
            report.append(f"📊 累計實盤：{active_count} 策略持續監控中")

        send_telegram_text("\n".join(report), label="正式上線策略晨間精簡戰報")

    print(f"🎉 正式上線 {active_count} 大精銳策略庫追蹤與加密輸出完成！")


if __name__ == "__main__":
    run_live_strategies()
