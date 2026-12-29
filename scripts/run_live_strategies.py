import os
import re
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
    TX_1M_CACHE_PATH,
)
try:
    from daily_alpha_lab import BREADTH_FEAT_CACHE
except Exception:
    BREADTH_FEAT_CACHE = "data/weight_breadth_5y.parquet"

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
T20_FORWARD_PATH = "public/t20_forward_latest.json"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"

ACCOUNT_EQUITY = 1_000_000
TMF_POINT_VALUE = 10
MAX_TMF_LOTS = 15
MAX_CONCURRENT_STOCKS = 3
MAX_DAILY_SHORTS = 2
M1_MAX_SLOTS = 5
M1_SLOT_ALLOC_NTD = 100_000
M1_MAX_NEW_PER_DAY = 2
M1_STOP_COOLDOWN_DAYS = 3

# v3.3/v3.4 全天候不對稱順勢三核 (A2 / A1 / A3L) 實盤對帳起算日與同向雙槽鎖
CONVEX_GROUP_IDS = ("A2", "A1", "A3L")
CONVEX_MAX_SAME_DIR_SLOTS = 2
CONVEX_LIVE_START_DATE = "2026-12-23"

# v3.4 I2b v2.0 雙軌聯防參數（軌一 AA 1.0% / 軌二跨日電子失血共振 A 0.75%）
I2B_T1_RISK_PCT = 0.0100
I2B_T2_RISK_PCT = 0.0075
I2B_T2_DRAIN_MIN = 0.25
I2B_T2_ELEC_FIN_YI_MAX = -15.0
I2B_T2_BIAS20_MAX = 2.5

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}

# 臺灣證券交易所官方公告休市與春節無交易交割日（涵蓋 2026 年底與 2027 全年行事曆）
TWSE_NON_TRADING_DATES = {
    "2026-12-25",
    "2027-01-01",
    "2027-02-02", "2027-02-03", "2027-02-04", "2027-02-05",
    "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-03-01",
    "2027-04-05", "2027-04-06",
    "2027-04-30",
    "2027-06-09",
    "2027-09-15", "2027-09-28",
    "2027-10-11", "2027-10-25",
    "2027-12-24", "2027-12-31",
}


def is_manual_dispatch():
    return (os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch") or ("--force" in sys.argv)


def _fetch_twse_dynamic_holidays(year_int):
    """輕量查詢證交所官方開休市查詢 API（跨年度自動擴充備援，失敗時安全退回內建表）"""
    out = set()
    try:
        import requests
        url = f"https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?date={year_int}0101&response=json"
        r = requests.get(url, timeout=4)
        if r.status_code == 200:
            js = r.json()
            for row in (js.get("data") or []):
                raw_d = str(row[0] if len(row) > 0 else "").strip()
                desc = " ".join(str(x) for x in row)
                if any(k in desc for k in ("開始交易", "最後交易")):
                    continue
                m = re.search(r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})", raw_d)
                if m:
                    out.add(f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}")
                else:
                    m2 = re.search(r"(\d{2,3})[-/年](\d{1,2})[-/月](\d{1,2})", raw_d)
                    if m2:
                        y_ad = int(m2.group(1)) + (1911 if int(m2.group(1)) < 1911 else 0)
                        out.add(f"{y_ad:04d}-{int(m2.group(2)):02d}-{int(m2.group(3)):02d}")
    except Exception:
        pass
    return out


_DYNAMIC_HOLIDAY_CACHE = {}


def is_twse_trading_day(d_str):
    s = str(d_str or "").strip()[:10]
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        if dt.weekday() >= 5 or (s in TWSE_NON_TRADING_DATES):
            return False
        if dt.year >= 2028:
            if dt.year not in _DYNAMIC_HOLIDAY_CACHE:
                _DYNAMIC_HOLIDAY_CACHE[dt.year] = _fetch_twse_dynamic_holidays(dt.year)
            if s in _DYNAMIC_HOLIDAY_CACHE[dt.year]:
                return False
        return True
    except Exception:
        return True

DEFAULT_STRATEGIES = [
    {"id": "I2b", "name": "⚡ 09:15 I2b v2.0 雙軌空 (台積翻黑/跨日電子失血・週三休)", "asset_type": "futures", "tier": "AA", "risk_pct": 0.010, "alt_track_risk_pct": 0.0075, "risk_mult": 0.67, "priority": 1.45, "active": True},
    {"id": "I6",  "name": "⚡ 09:30 平開強電子擴散多 (Parkinson 1.5R)",              "asset_type": "futures", "tier": "A",  "risk_pct": 0.0075, "risk_mult": 0.50, "priority": 1.35, "active": True},
    {"id": "N1",  "name": "🌙 15:15 外資大買夜盤順勢多 (隔早08:45平)",                "asset_type": "futures", "tier": "A",  "risk_pct": 0.0075, "risk_mult": 0.50, "priority": 1.30, "active": True},
    {"id": "S8",  "name": "⑧ 月結算日偏多順勢",                                       "asset_type": "futures", "tier": "AA", "risk_pct": 0.010,  "risk_mult": 0.67, "priority": 1.28, "active": True},
    {"id": "A2",  "name": "🌪️ 30m 壓縮甦醒全天候突破 (多36h/空8h)",                   "asset_type": "futures", "tier": "A",  "risk_pct": 0.0030, "risk_mult": 0.20, "priority": 1.25, "active": True},
    {"id": "H1",  "name": "🛡️ 空頭季線雙均底倉護盾 (破季線+外資5日賣・站回月線解)",   "asset_type": "futures", "tier": "A",  "risk_pct": 0.0050, "spot_hedge_ratio": 0.50, "risk_mult": 0.34, "priority": 1.24, "active": True},
    {"id": "A1",  "name": "⚡ 15m 衝擊波肯特納順勢 (多16h/閃崩空4.5h)",               "asset_type": "futures", "tier": "A",  "risk_pct": 0.0035, "risk_mult": 0.23, "priority": 1.22, "active": True},
    {"id": "A3L", "name": "🚀 15m 急跌深V絕地大軋空 (純多16h)",                       "asset_type": "futures", "tier": "A",  "risk_pct": 0.0030, "risk_mult": 0.20, "priority": 1.20, "active": True},
    {"id": "S7",  "name": "⑦ 法人賣超正價差空 (TXO濾網)",                            "asset_type": "futures", "tier": "B",  "risk_pct": 0.005,  "risk_mult": 0.34, "priority": 1.18, "active": True},
    {"id": "M1",  "name": "🤖 AI自動選股波段多單 (T+20吊燈防禦)",                    "asset_type": "stock",   "tier": "A",  "risk_pct": 0.005,  "risk_mult": 0.35, "priority": 1.12, "active": True},
    {"id": "S2",  "name": "② 隔日沖爆量破VWAP空 (09:15當沖空)",                      "asset_type": "stock",   "tier": "B",  "risk_pct": 0.005,  "risk_mult": 0.35, "priority": 1.02, "active": True},
    {"id": "S1",  "name": "① 隔日打黑K v5.0 (09:15無量誘多空)",                      "asset_type": "stock",   "tier": "B",  "risk_pct": 0.005,  "risk_mult": 0.35, "priority": 0.95, "active": True},
]


def _park5_fallback_arr(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


# ==============================================================================
# v3.4 新增：I2b v2.0 雙軌聯防共用核心（供每日 06:00 對帳/戰備 與 09:15 早盤雷達共用）
# ==============================================================================
def _scaled_yi(base_yi: float, ma20_val) -> float:
    try:
        m = float(ma20_val)
        if np.isfinite(m) and m > 0:
            return round(base_yi * (m / 20000.0), 1)
    except Exception:
        pass
    return float(base_yi)


def get_i2b_v2_track2_chip_status(ref_chip_date, prev_tx_bias20=None, breadth_cache_path=BREADTH_FEAT_CACHE):
    """
    查詢指定前一交易日 (ref_chip_date) 盤後是否已滿足 I2b v2.0 軌二『跨日電子失血乾柴』條件：
      1. tech_drain_spread = tech_bk_ratio - tech_up_ratio >= 0.25
      2. elec_fin_foreign_yi <= -15.0 (億)
      3. prev_tx_bias20 < 2.5 (%)
    """
    res = {
        "ref_date": str(ref_chip_date or ""),
        "data_ready": False,
        "armed": False,
        "tech_drain_spread": None,
        "elec_fin_foreign_yi": None,
        "bias_ma20": round(float(prev_tx_bias20), 2) if prev_tx_bias20 is not None and pd.notna(prev_tx_bias20) else None,
        "summary": "跨日廣度快取未就緒",
    }
    if not ref_chip_date or not os.path.exists(breadth_cache_path):
        return res
    try:
        bdf = pd.read_parquet(breadth_cache_path)
        if bdf.empty or "date" not in bdf.columns:
            return res
        bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
        sub = bdf[bdf["date"] == str(ref_chip_date)]
        if sub.empty:
            res["summary"] = f"廣度快取尚未更新至 {ref_chip_date}"
            return res
        row = sub.iloc[-1]
        if pd.isna(row.get("tech_bk_ratio")) or pd.isna(row.get("tech_up_ratio")) or pd.isna(row.get("elec_fin_foreign_yi")):
            return res

        drain = round(float(row["tech_bk_ratio"]) - float(row["tech_up_ratio"]), 3)
        ef_yi = round(float(row["elec_fin_foreign_yi"]), 1)
        bias_v = res["bias_ma20"]
        bias_ok = True if bias_v is None else (bias_v < I2B_T2_BIAS20_MAX)

        res["data_ready"] = True
        res["tech_drain_spread"] = drain
        res["elec_fin_foreign_yi"] = ef_yi
        res["armed"] = bool((drain >= I2B_T2_DRAIN_MIN) and (ef_yi <= I2B_T2_ELEC_FIN_YI_MAX) and bias_ok)
        bias_txt = f"/乖離{bias_v:+.1f}%" if bias_v is not None else ""
        if res["armed"]:
            res["summary"] = f"🔥軌二已上膛(昨破位差{drain:+.2f}/外資電金{ef_yi:+.0f}億{bias_txt})"
        else:
            res["summary"] = f"⚪軌二未上膛(昨破位差{drain:+.2f}/外資電金{ef_yi:+.0f}億{bias_txt})"
        return res
    except Exception as e:
        res["summary"] = f"廣度讀取異常({e})"
        return res


def evaluate_i2b_v2_dual_track(tx_gap_pct, s15_tsmc_ret, s15_tech_bk, weekday_int, track2_armed, t1_risk=I2B_T1_RISK_PCT, t2_risk=I2B_T2_RISK_PCT):
    """
    統一判定 09:15 I2b v2.0 雙軌訊號（嚴格零重疊下單：雙軌同時觸發時合併為單筆 AA 級 1.0% 雙軌共振單）：
      - 軌一 (原版盤中背離・AA 1.0%)：tx_gap_pct >= +0.15% & s15_tsmc_ret <= 0.0% & s15_tech_bk >= 65%
      - 軌二 (F4跨日失血共振・A 0.75%)：track2_armed & tx_gap_pct > -0.35% & s15_tech_bk >= 50%
    """
    hit_t1 = (float(tx_gap_pct) >= 0.15) and (float(s15_tsmc_ret) <= 0.0) and (float(s15_tech_bk) >= 0.65)
    hit_t2 = bool(track2_armed) and (float(tx_gap_pct) > -0.35) and (float(s15_tech_bk) >= 0.50)
    raw_any = hit_t1 or hit_t2

    if int(weekday_int) == 2:
        return {
            "hit": False, "wed_skipped": raw_any, "hit_t1": hit_t1, "hit_t2": hit_t2,
            "risk_pct": 0.0, "track_tag": "週三結算休兵SKIP" if raw_any else "未觸發",
        }
    if hit_t1 and hit_t2:
        return {
            "hit": True, "wed_skipped": False, "hit_t1": True, "hit_t2": True,
            "risk_pct": float(t1_risk), "track_tag": "🔥雙軌共振(AA 1.0%)",
        }
    if hit_t1:
        return {
            "hit": True, "wed_skipped": False, "hit_t1": True, "hit_t2": False,
            "risk_pct": float(t1_risk), "track_tag": "軌一:開高台積翻黑(AA 1.0%)",
        }
    if hit_t2:
        return {
            "hit": True, "wed_skipped": False, "hit_t1": False, "hit_t2": True,
            "risk_pct": float(t2_risk), "track_tag": "軌二:跨日電子失血(A 0.75%)",
        }
    return {
        "hit": False, "wed_skipped": False, "hit_t1": False, "hit_t2": False,
        "risk_pct": 0.0, "track_tag": "未觸發",
    }


def load_hot_sectors_map(top_n=10, min_ret_pct=4.0):
    """回傳強勢細產業名稱集合，供 S1/S2 防軋空警示使用"""
    if not os.path.exists(DASHBOARD_DATA_PATH):
        return set()
    try:
        with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
            sectors = json.load(f).get("sectors", [])
        ranked = sorted(
            [s for s in sectors if s.get("n") and s.get("d") is not None],
            key=lambda x: float(x.get("d", 0.0)),
            reverse=True,
        )
        hot = {str(s["n"]).strip() for s in ranked[:top_n] if float(s.get("d", 0.0)) >= 1.5}
        for s in ranked:
            if float(s.get("d", 0.0)) >= min_ret_pct:
                hot.add(str(s["n"]).strip())
        return hot
    except Exception:
        return set()


def load_active_strategy_config():
    global ACCOUNT_EQUITY
    items = DEFAULT_STRATEGIES
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f)
            if reg.get("account_equity_ntd"):
                ACCOUNT_EQUITY = int(reg["account_equity_ntd"])
            raw = [x for x in reg.get("strategies", []) if x.get("active", True)]
            if raw:
                items = raw
        except Exception as e:
            print(f"⚠️ 讀取 {REGISTRY_PATH} 失敗，改用內建 12 大認證精銳：{e}")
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


def load_dashboard_v7_bs_map():
    if not os.path.exists(DASHBOARD_DATA_PATH):
        return {}
    try:
        with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
            dash = json.load(f)
        return {str(s.get("c", "")).strip(): int(s.get("bs", 0) or 0) for s in dash.get("v7_stocks", [])}
    except Exception as e:
        print(f"⚠️ 讀取 {DASHBOARD_DATA_PATH} 籌碼分數失敗：{e}")
        return {}


def load_t20_forward_payload():
    if not os.path.exists(T20_FORWARD_PATH):
        return None
    try:
        with open(T20_FORWARD_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"⚠️ 讀取 {T20_FORWARD_PATH} 失敗：{e}")
        return None


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def get_next_trading_day_approx(dt_obj):
    nxt = dt_obj + timedelta(days=1)
    while not is_twse_trading_day(nxt.strftime("%Y-%m-%d")):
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
    opens, highs, lows, closes = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)
    times = sub["t5"].to_numpy(str)
    entry_p = float(opens[0])
    if entry_p <= 0:
        return None
    cur_sl = float(sl_pts)
    exit_raw, exit_t, exit_reason = None, str(times[-1]), "收盤平倉"
    for idx in range(len(opens)):
        op_pnl = (opens[idx] - entry_p) if is_long else (entry_p - opens[idx])
        if idx > 0 and op_pnl <= -cur_sl:
            exit_raw, exit_t, exit_reason = op_pnl, str(times[idx]), "跳空觸停損"
            break
        if idx > 0 and tp_pts is not None and op_pnl >= tp_pts:
            exit_raw, exit_t, exit_reason = op_pnl, str(times[idx]), "跳空觸停利"
            break
        worst_pnl = (lows[idx] - entry_p) if is_long else (entry_p - highs[idx])
        if worst_pnl <= -cur_sl:
            exit_raw, exit_t, exit_reason = -cur_sl, str(times[idx]), "盤中觸停損"
            break
        best_pnl = (highs[idx] - entry_p) if is_long else (entry_p - lows[idx])
        if tp_pts is not None and best_pnl >= tp_pts:
            exit_raw, exit_t, exit_reason = float(tp_pts), str(times[idx]), "觸及1.5R停利"
            break
    if exit_raw is None:
        exit_raw = (closes[-1] - entry_p) if is_long else (entry_p - closes[-1])
    net_pts = round(float(exit_raw - cost_pts), 1)
    exit_p = round(entry_p + exit_raw, 1) if is_long else round(entry_p - exit_raw, 1)
    return {"entry_time": str(times[0]), "exit_time": exit_t, "entry_price": round(entry_p, 1), "exit_price": exit_p, "net_pts": net_pts, "exit_reason": exit_reason}


def _calc_vol_from_daily_ohlc(ohlc_df):
    if ohlc_df.empty:
        return 350.0, 350.0
    rng = ohlc_df["d_high"] - ohlc_df["d_low"]
    atr3 = round(float(rng.tail(3).mean()), 1)
    park5 = None
    if calc_parkinson_range_pts is not None and len(ohlc_df) >= 5:
        park5 = calc_parkinson_range_pts(ohlc_df["d_high"].to_numpy(float), ohlc_df["d_low"].to_numpy(float), ohlc_df["d_close"].to_numpy(float), window=5)
    if park5 is None or park5 <= 0:
        park5 = atr3
    return atr3, round(float(park5), 1)


def get_day_vol_and_settle_intraday(ledger, latest_date, strat_cfg):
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
        daily_ohlc = day_m.groupby("date", as_index=False).agg(d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last")).sort_values("date").reset_index(drop=True)
        daily_ohlc["ma20"] = daily_ohlc["d_close"].rolling(20, min_periods=10).mean()
        daily_ohlc["bias_ma20"] = (daily_ohlc["d_close"] - daily_ohlc["ma20"]) / daily_ohlc["ma20"].replace(0, np.nan) * 100.0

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
        _, settle_park5 = _calc_vol_from_daily_ohlc(prev_ohlc) if not prev_ohlc.empty else (today_atr3, today_park5)

        # 嚴格零偷看：結算 latest_date 當日 09:16 交易時，僅引用前一交易日 (prev_chip_date) 盤後已知之電子失血與月乖離
        prev_chip_date = str(prev_ohlc.iloc[-1]["date"]) if not prev_ohlc.empty else ""
        prev_bias20 = float(prev_ohlc.iloc[-1]["bias_ma20"]) if (not prev_ohlc.empty and pd.notna(prev_ohlc.iloc[-1].get("bias_ma20"))) else 0.0
        t2_settle_chip = get_i2b_v2_track2_chip_status(prev_chip_date, prev_tx_bias20=prev_bias20)

        g30 = tx_latest_1m[tx_latest_1m["t5"] <= "09:30"]
        if not g30.empty:
            p30, hi30, lo30 = float(g30.iloc[-1]["close"]), float(g30["max"].max()), float(g30["min"].min())
            pos30 = (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        else:
            pos30 = 0.5

        latest_wd = datetime.strptime(latest_date, "%Y-%m-%d").weekday()
        r = row_sub.iloc[-1].to_dict()
        existing_ids = {t.get("id") for t in ledger.get("closed_trades", [])}

        i2b_cfg = strat_cfg.get("I2b", {})
        t1_r = float(i2b_cfg.get("risk_pct", I2B_T1_RISK_PCT))
        t2_r = float(i2b_cfg.get("alt_track_risk_pct", I2B_T2_RISK_PCT))
        i2b_eval = evaluate_i2b_v2_dual_track(
            tx_gap_pct=float(r["tx_gap_pct"]),
            s15_tsmc_ret=float(r["s15_tsmc_ret"]),
            s15_tech_bk=float(r["s15_tech_bk"]),
            weekday_int=latest_wd,
            track2_armed=t2_settle_chip["armed"],
            t1_risk=t1_r,
            t2_risk=t2_r,
        )
        if i2b_eval["wed_skipped"]:
            intraday_settled_msgs.append(f"• [I2b v2.0 週三避險略過] {latest_date} 達雙軌空方條件，因逢週三週選結算 SKIP 休兵未進場")

        intraday_rules = [
            {
                "strat_id": "I2b",
                "strat_name": i2b_cfg.get("name", "I2b"),
                "direction": "放空",
                "dir_code": "short",
                "hit": i2b_eval["hit"],
                "track_tag": i2b_eval["track_tag"],
                "entry_time": "09:16",
                "exit_time": "13:30",
                "vol_ref": settle_park5,
                "sl_mult": 0.55,
                "tp_r": 1.5,
                "risk_pct": i2b_eval["risk_pct"] if i2b_eval["risk_pct"] > 0 else t1_r,
            },
            {
                "strat_id": "I6",
                "strat_name": strat_cfg.get("I6", {}).get("name", "I6"),
                "direction": "做多",
                "dir_code": "long",
                "hit": (-0.25 < float(r["tx_gap_pct"]) <= 0.80) and (pos30 >= 0.65) and (float(r["s30_tech_ret"]) >= 0.35) and (float(r["s30_core_bk"]) <= 0.25),
                "track_tag": "",
                "entry_time": "09:31",
                "exit_time": "13:30",
                "vol_ref": settle_park5,
                "sl_mult": 0.55,
                "tp_r": 1.5,
                "risk_pct": float(strat_cfg.get("I6", {}).get("risk_pct", 0.0075)),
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
            sim = _simulate_1m_bar_trade(tx_latest_1m, rule["entry_time"], rule["dir_code"], sl_pts=sl_pts, tp_pts=tp_pts, exit_time_str=rule["exit_time"], cost_pts=6.0)
            if sim is None:
                continue
            net_ntd = int(round(sim["net_pts"] * TMF_POINT_VALUE * tmf_lots, 0))
            t_prefix = f"[{rule['track_tag']}] " if rule.get("track_tag") else ""
            ledger["closed_trades"].append({
                "id": tid, "strat_id": rule["strat_id"], "strat_name": rule["strat_name"],
                "asset": "futures", "code": "TX", "name": "台指期(當沖)", "direction": rule["direction"],
                "entry_date": latest_date, "exit_date": latest_date, "entry_time": sim["entry_time"], "exit_time": sim["exit_time"],
                "entry_price": sim["entry_price"], "exit_price": sim["exit_price"], "hold_days": 0, "days_held": 0,
                "vol_ref": round(rule["vol_ref"], 1), "stop_pts": sl_pts, "tmf_lots": tmf_lots,
                "track_tag": rule.get("track_tag", ""),
                "net_pnl": sim["net_pts"], "net_ntd": net_ntd, "unit": "點",
                "exit_reason": f"{t_prefix}{sim['exit_reason']}({sim['exit_time']})"
            })
            intraday_settled_msgs.append(
                f"• <b>[{rule['strat_name']}]</b> {t_prefix}{tmf_lots}口微台：<b>{sim['net_pts']:+.1f} 點（{net_ntd:+,}元）</b>"
            )
    except Exception as e:
        print(f"⚠️ 日內 1 分 K 結算警告：{e}")
    return today_atr3, today_park5, intraday_settled_msgs


def settle_n1_night_session(ledger, tx, latest_date, strat_cfg):
    """結算前一交易日 (d_prev) 15:15 觸發、於 latest_date 08:45 日盤開盤平倉之 N1 夜盤順勢多單"""
    settled_msgs = []
    if "N1" not in strat_cfg or tx.empty or len(tx) < 6:
        return settled_msgs

    tx_sub = tx[tx["date"] <= latest_date].sort_values("date").reset_index(drop=True)
    if len(tx_sub) < 6 or str(tx_sub.iloc[-1]["date"]) != latest_date:
        return settled_msgs

    prev_row = tx_sub.iloc[-2]
    cur_row = tx_sub.iloc[-1]
    d_prev = str(prev_row["date"])
    tid = f"N1_{d_prev}_TX"
    existing_ids = {t.get("id") for t in ledger.get("closed_trades", [])}
    if tid in existing_ids:
        return settled_msgs

    is_hit = (
        float(prev_row.get("foreign_yi", 0.0)) >= _scaled_yi(150.0, prev_row.get("ma20"))
        and float(prev_row.get("bias_ma20", 0.0)) > 0.0
        and float(prev_row.get("day_ret_1d", 0.0)) > 0.0
    )
    if not is_hit:
        return settled_msgs

    hist_to_prev = tx_sub.iloc[:-1]
    park5 = None
    if calc_parkinson_range_pts is not None and len(hist_to_prev) >= 5:
        park5 = calc_parkinson_range_pts(
            hist_to_prev["day_max"].to_numpy(float)[-5:],
            hist_to_prev["day_min"].to_numpy(float)[-5:],
            hist_to_prev["close"].to_numpy(float)[-5:],
            window=5,
        )
    if not park5 or park5 <= 0:
        park5 = float(prev_row.get("atr_3", 250.0))

    sl_pts = round(float(np.clip(park5 * 0.60, 90.0, 500.0)), 0)
    risk_pct = float(strat_cfg["N1"].get("risk_pct", 0.0075))
    tmf_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * risk_pct) // (sl_pts * TMF_POINT_VALUE))))
    ex_0845 = float(cur_row["day_open"])

    en_p, raw_pnl, exit_reason = None, None, "08:45日盤開盤平倉"
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            m1 = pd.read_parquet(TX_1M_CACHE_PATH)
            m1["date"] = m1["date"].astype(str).str.slice(0, 10)
            m1["t5"] = m1["time"].astype(str).str.slice(0, 5)
            sub_m = m1[(m1["date"] >= d_prev) & (m1["date"] <= latest_date)].copy()
            for c in ("open", "min", "close"):
                sub_m[c] = pd.to_numeric(sub_m[c], errors="coerce")
            sub_m = sub_m[sub_m["close"] > 0].sort_values(["date", "t5"])

            aft = sub_m[(sub_m["date"] == d_prev) & (sub_m["t5"] >= "15:15")]
            morn = sub_m[(sub_m["date"] > d_prev) & (sub_m["date"] <= latest_date) & (sub_m["t5"] <= "05:00")]
            path = pd.concat([aft, morn], ignore_index=True)
            if len(path) >= 20:
                ops = path["open"].to_numpy(float)
                los = path["min"].to_numpy(float)
                en_p = float(ops[0])
                for k in range(len(ops)):
                    if k > 0 and (ops[k] - en_p) <= -sl_pts:
                        raw_pnl, exit_reason = float(ops[k] - en_p), "夜盤跳空觸停損"
                        break
                    if (los[k] - en_p) <= -sl_pts:
                        raw_pnl, exit_reason = -sl_pts, "夜盤盤中觸停損"
                        break
                if raw_pnl is None:
                    raw_pnl, exit_reason = ex_0845 - en_p, "08:45日盤開盤平倉"
        except Exception as e:
            print(f"⚠️ N1 讀取夜盤 1m 警告，改用日夜分盤棒線備援：{e}")

    if raw_pnl is None:
        en_p = float(cur_row.get("night_open") or prev_row["close"])
        n_lo = float(cur_row.get("night_min") or en_p)
        if (en_p - n_lo) >= sl_pts:
            raw_pnl, exit_reason = -sl_pts, "夜盤觸及停損"
        else:
            raw_pnl, exit_reason = ex_0845 - en_p, "08:45日盤開盤平倉"

    net_pts = round(float(raw_pnl - 6.0), 1)
    exit_p = round(float(en_p + raw_pnl), 1)
    net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
    sname = strat_cfg["N1"]["name"]

    ledger["closed_trades"].append({
        "id": tid, "strat_id": "N1", "strat_name": sname,
        "asset": "futures", "code": "TX", "name": "台指期(夜盤)", "direction": "做多",
        "entry_date": d_prev, "exit_date": latest_date, "entry_time": "15:15", "exit_time": "08:45",
        "entry_price": round(en_p, 1), "exit_price": exit_p, "hold_days": 1, "days_held": 1,
        "vol_ref": round(float(park5), 1), "stop_pts": sl_pts, "tmf_lots": tmf_lots,
        "net_pnl": net_pts, "net_ntd": net_ntd, "unit": "點", "exit_reason": exit_reason,
    })
    settled_msgs.append(f"• <b>[{sname}]</b> {tmf_lots}口微台 ({exit_reason})：<b>{net_pts:+.1f} 點（{net_ntd:+,}元）</b>")
    return settled_msgs


# ==============================================================================
# v3.3/v3.4 全天候順勢三核 (A2 / A1 / A3L) 自動對帳與雙槽互斥追蹤引擎
# ==============================================================================
def _resample_recent_15_30_from_1m(m1_raw):
    m1 = m1_raw.copy()
    m1["date"] = m1["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[
        (m1["close"] > 0)
        & m1["date"].str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
        & m1["t5"].str.match(r"^\d{2}:\d{2}$", na=False)
    ].reset_index(drop=True)
    if len(m1) < 500:
        return None

    day_mask = (m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")
    day_ohlc = m1[day_mask].groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)
    if len(day_ohlc) < 15:
        return None

    hi_d, lo_d, cl_d = day_ohlc["d_hi"].to_numpy(float), day_ohlc["d_lo"].to_numpy(float), day_ohlc["d_cl"].to_numpy(float)
    p5_vals = []
    for i in range(len(day_ohlc)):
        if i < 4:
            p5_vals.append(250.0)
        elif calc_parkinson_range_pts is not None:
            v = calc_parkinson_range_pts(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1], cl_d[i - 4:i + 1], window=5)
            p5_vals.append(float(v) if (v and v > 0) else _park5_fallback_arr(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
        else:
            p5_vals.append(_park5_fallback_arr(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
    p5_vals_arr = np.asarray(p5_vals, dtype=float)

    ma20_arr = day_ohlc["d_cl"].rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    hi3d_arr = day_ohlc["d_hi"].rolling(3, min_periods=1).max().to_numpy(float)
    lo3d_arr = day_ohlc["d_lo"].rolling(3, min_periods=1).min().to_numpy(float)

    op15 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = True
    if len(chk) >= 5:
        is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    d_arr = m1["date"].to_numpy(dtype="U10")
    uniq_d, inv_d = np.unique(d_arr, return_inverse=True)
    uniq_day_min = uniq_d.astype("datetime64[D]").astype(np.int64) * 1440

    hh = m1["t5"].str.slice(0, 2).to_numpy(dtype=np.int64)
    mm = m1["t5"].str.slice(3, 5).to_numpy(dtype=np.int64)
    day_base_min = uniq_day_min[inv_d].copy()

    td_dates_arr = day_ohlc["date"].to_numpy(dtype="U10")
    if not is_cal_ts:
        prev_td_map = {td_dates_arr[k]: td_dates_arr[k - 1] for k in range(1, len(td_dates_arr))}
        mapped_prev_d = np.array([prev_td_map.get(d, d) for d in uniq_d], dtype="U10")
        prev_min_lookup = mapped_prev_d.astype("datetime64[D]").astype(np.int64) * 1440
        aft_mask = hh >= 15
        day_base_min[aft_mask] = prev_min_lookup[inv_d[aft_mask]]

    ts_min = day_base_min + hh * 60 + mm
    order = np.argsort(ts_min, kind="mergesort")
    ts_min = ts_min[order]
    op_a = m1["open"].to_numpy(float)[order]
    hi_a = m1["max"].to_numpy(float)[order]
    lo_a = m1["min"].to_numpy(float)[order]
    cl_a = m1["close"].to_numpy(float)[order]
    hh_a = hh[order]
    mm_a = mm[order]

    dedup_mask = np.r_[True, ts_min[1:] != ts_min[:-1]]
    if not dedup_mask.all():
        ts_min, op_a, hi_a, lo_a, cl_a, hh_a, mm_a = (
            ts_min[dedup_mask], op_a[dedup_mask], hi_a[dedup_mask],
            lo_a[dedup_mask], cl_a[dedup_mask], hh_a[dedup_mask], mm_a[dedup_mask]
        )

    uniq_epoch_days, inv_ed = np.unique(ts_min // 1440, return_inverse=True)
    cal_dates_sorted = uniq_epoch_days.astype("datetime64[D]").astype("U10")[inv_ed]

    td_close_ts = td_dates_arr.astype("datetime64[D]").astype(np.int64) * 1440 + (13 * 60 + 45)
    known_idx = np.clip(np.searchsorted(td_close_ts, ts_min, side="right") - 1, 0, len(td_close_ts) - 1)
    p5_1m = p5_vals_arr[known_idx]
    ma20_1m = ma20_arr[known_idx]
    hi3d_1m = hi3d_arr[known_idx]
    lo3d_1m = lo3d_arr[known_idx]

    time_gap = np.r_[9999, ts_min[1:] - ts_min[:-1]]
    sess_id_1m = np.cumsum(time_gap >= 60).astype(np.int64)

    def _agg(freq):
        b = (ts_min - 45) // freq if freq == 15 else (ts_min // freq)
        starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (sess_id_1m[1:] != sess_id_1m[:-1])])
        ends = np.r_[starts[1:] - 1, len(b) - 1]
        df_tf = pd.DataFrame({
            "date": cal_dates_sorted[starts],
            "end_date": cal_dates_sorted[ends],
            "hh": hh_a[starts],
            "mm": mm_a[starts],
            "end_hh": hh_a[ends],
            "end_mm": mm_a[ends],
            "ts_min": ts_min[starts],
            "end_ts_min": ts_min[ends],
            "sess_id": sess_id_1m[starts],
            "open": op_a[starts],
            "high": np.maximum.reduceat(hi_a, starts),
            "low": np.minimum.reduceat(lo_a, starts),
            "close": cl_a[ends],
            "park5": p5_1m[ends],
            "d_ma20": ma20_1m[ends],
            "d_hi3": hi3d_1m[ends],
            "d_lo3": lo3d_1m[ends],
        })
        s_starts = np.flatnonzero(np.r_[True, df_tf["sess_id"].to_numpy()[1:] != df_tf["sess_id"].to_numpy()[:-1]])
        s_inv = np.repeat(np.arange(len(s_starts)), np.diff(np.r_[s_starts, len(df_tf)]))
        df_tf["sess_open"] = df_tf["open"].to_numpy()[s_starts[s_inv]]
        df_tf["sess_bar_no"] = np.arange(len(df_tf)) - s_starts[s_inv]
        df_tf["sess_cum_lo"] = df_tf.groupby("sess_id")["low"].cummin()
        df_tf["sess_prev_lo"] = df_tf.groupby("sess_id")["sess_cum_lo"].shift(1).fillna(df_tf["sess_open"])
        return df_tf

    return {15: _agg(15), 30: _agg(30)}


def _gen_live_convex_signals(df15, df30):
    cl30, op30, hi30, lo30 = df30["close"].to_numpy(float), df30["open"].to_numpy(float), df30["high"].to_numpy(float), df30["low"].to_numpy(float)
    p5_30, ma30 = df30["park5"].to_numpy(float), df30["d_ma20"].to_numpy(float)
    box_hi = pd.Series(hi30).shift(1).rolling(20).max().to_numpy(float)
    box_lo = pd.Series(lo30).shift(1).rolling(20).min().to_numpy(float)
    box_rng = box_hi - box_lo
    a2_l = (box_rng > 25.0) & (box_rng <= 0.78 * p5_30) & (cl30 > ma30) & (cl30 > box_hi + 0.12 * p5_30) & ((cl30 - op30) >= 0.14 * p5_30)
    a2_s = (box_rng > 25.0) & (box_rng <= 0.72 * p5_30) & (cl30 < ma30) & (cl30 < box_lo - 0.22 * p5_30) & ((op30 - cl30) >= 0.22 * p5_30)
    sig_a2 = np.where(a2_l, 1, np.where(a2_s, -1, 0))

    cl15, op15, hi15, lo15 = df15["close"].to_numpy(float), df15["open"].to_numpy(float), df15["high"].to_numpy(float), df15["low"].to_numpy(float)
    p5_15, ma15 = df15["park5"].to_numpy(float), df15["d_ma20"].to_numpy(float)
    hi3_15, lo3_15 = df15["d_hi3"].to_numpy(float), df15["d_lo3"].to_numpy(float)
    prev_cl15 = np.r_[cl15[0], cl15[:-1]]
    tr15 = np.maximum(hi15 - lo15, np.maximum(np.abs(hi15 - prev_cl15), np.abs(lo15 - prev_cl15)))
    atr20 = pd.Series(tr15).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    ema20 = pd.Series(cl15).ewm(span=20, adjust=False).mean().shift(1).bfill().to_numpy(float)
    prev_atr = np.r_[atr20[0], atr20[:-1]]
    body15 = cl15 - op15
    a1_l = (cl15 > ma15) & (cl15 > hi3_15) & (cl15 > ema20 + 2.6 * prev_atr) & (body15 >= 1.6 * prev_atr) & ((cl15 - prev_cl15) >= 0.26 * p5_15)
    a1_s = (cl15 < lo3_15) & (cl15 < ema20 - 3.6 * prev_atr) & (-body15 >= 2.2 * prev_atr) & ((prev_cl15 - cl15) >= 0.40 * p5_15)
    sig_a1 = np.where(a1_l, 1, np.where(a1_s, -1, 0))

    s_id = df15["sess_id"].to_numpy(int)
    s_op = df15["sess_open"].to_numpy(float)
    s_plo = df15["sess_prev_lo"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    raw_a3l = (b_no >= 2) & ((s_op - s_plo) >= 0.45 * p5_15) & (cl15 >= s_op + 0.22 * p5_15) & (body15 >= 0.15 * p5_15)
    sig_a3l = np.zeros(len(cl15), dtype=int)
    last_sid = -1
    for idx in np.flatnonzero(raw_a3l):
        if s_id[idx] != last_sid:
            sig_a3l[idx] = 1
            last_sid = s_id[idx]

    return sig_a2, sig_a1, sig_a3l


def _trace_convex_candidates(df_tf, sig_dir, long_cfg, short_cfg, strat_id, strat_name, risk_pct, bar_mins):
    n = len(df_tf)
    ops, his, los, cls = df_tf["open"].to_numpy(float), df_tf["high"].to_numpy(float), df_tf["low"].to_numpy(float), df_tf["close"].to_numpy(float)
    p5s = df_tf["park5"].to_numpy(float)
    dates, end_dates = df_tf["date"].to_numpy(str), df_tf["end_date"].to_numpy(str)
    hhs, mms = df_tf["hh"].to_numpy(int), df_tf["mm"].to_numpy(int)
    ehhs, emms = df_tf["end_hh"].to_numpy(int), df_tf["end_mm"].to_numpy(int)
    ts_s, ts_e = df_tf["ts_min"].to_numpy(np.int64), df_tf["end_ts_min"].to_numpy(np.int64)

    out = []
    next_free = 40
    for i in range(40, n - 1):
        if i < next_free or sig_dir[i] == 0:
            continue
        en_i = i + 1
        d_sign = int(sig_dir[i])
        en_p = float(ops[en_i])
        if en_p <= 0:
            continue

        ec = long_cfg if d_sign == 1 else short_cfg
        vol_ref = float(p5s[i])
        init_sl = round(float(np.clip(vol_ref * ec["sl_m"], 70.0, 900.0)), 0)
        cur_sl = init_sl
        best_pnl = 0.0
        be_r = ec.get("be_r")
        tr_trig_r = ec.get("tr_trig_r")
        tr_back_r = ec.get("tr_back_r", 1.1)
        tp_r = ec.get("tp_r")
        tp_pts = (init_sl * tp_r) if (tp_r is not None) else 1e9
        hold_bars = int(ec["hold_bars"])
        target_end_i = en_i + hold_bars - 1
        end_i = min(target_end_i, n - 1)

        raw_pnl, ex_i, exit_reason, is_closed = None, end_i, "", False

        for j in range(en_i, end_i + 1):
            if j > en_i:
                op_pnl = d_sign * (float(ops[j]) - en_p)
                if op_pnl <= -cur_sl:
                    raw_pnl, ex_i, is_closed = op_pnl, j, True
                    exit_reason = "跳空鎖利保本" if cur_sl <= 0 else "跳空觸停損"
                    break
                if op_pnl >= tp_pts:
                    raw_pnl, ex_i, is_closed = op_pnl, j, True
                    exit_reason = f"跳空達{tp_r:.1f}R停利"
                    break

            worst_pnl = d_sign * ((float(los[j]) - en_p) if d_sign == 1 else (float(his[j]) - en_p))
            peak_bar = d_sign * ((float(his[j]) - en_p) if d_sign == 1 else (float(los[j]) - en_p))

            if worst_pnl <= -cur_sl:
                raw_pnl, ex_i, is_closed = -cur_sl, j, True
                exit_reason = "吊燈/保本鎖利出場" if cur_sl <= 0 else "觸及Parkinson停損"
                break
            if peak_bar >= tp_pts:
                raw_pnl, ex_i, is_closed = tp_pts, j, True
                exit_reason = f"觸及{tp_r:.1f}R目標停利"
                break

            if peak_bar > best_pnl:
                best_pnl = peak_bar
            if be_r is not None and best_pnl >= be_r * init_sl:
                cur_sl = min(cur_sl, -round(0.08 * init_sl, 1))
            if tr_trig_r is not None and best_pnl >= tr_trig_r * init_sl:
                cur_sl = min(cur_sl, -round(best_pnl - tr_back_r * init_sl, 1))

        if (not is_closed) and (target_end_i <= n - 1):
            raw_pnl = d_sign * (float(cls[end_i]) - en_p)
            ex_i = end_i
            is_closed = True
            exit_reason = f"抱滿{round(hold_bars * bar_mins / 60.0, 1)}h到期平倉"

        next_free = ex_i
        tmf_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * risk_pct) // (init_sl * TMF_POINT_VALUE))))
        en_t_str = f"{hhs[en_i]:02d}:{mms[en_i]:02d}"
        ex_t_str = f"{ehhs[ex_i]:02d}:{emms[ex_i]:02d}"
        tid = f"{strat_id}_{dates[en_i]}_{en_t_str.replace(':', '')}_TX"
        cur_stop_price = round(en_p - cur_sl, 1) if d_sign == 1 else round(en_p + cur_sl, 1)

        if is_closed:
            net_pts = round(float(raw_pnl - 6.0), 1)
            ex_p = round(en_p + raw_pnl, 1) if d_sign == 1 else round(en_p - raw_pnl, 1)
        else:
            unreal_raw = d_sign * (float(cls[n - 1]) - en_p)
            net_pts = round(float(unreal_raw - 6.0), 1)
            ex_p = round(float(cls[n - 1]), 1)

        out.append({
            "id": tid,
            "strat_id": strat_id,
            "strat_name": strat_name,
            "direction": "做多" if d_sign == 1 else "放空",
            "dir_sign": d_sign,
            "entry_date": str(dates[en_i]),
            "exit_date": str(end_dates[ex_i]),
            "entry_time": en_t_str,
            "exit_time": ex_t_str,
            "entry_ts": int(ts_s[en_i]),
            "exit_ts": int(ts_e[ex_i]) if is_closed else int(ts_e[n - 1] + 999999),
            "entry_price": round(en_p, 1),
            "exit_price": ex_p,
            "vol_ref": round(vol_ref, 1),
            "stop_pts": init_sl,
            "cur_stop_price": cur_stop_price,
            "tmf_lots": tmf_lots,
            "net_pnl": net_pts,
            "net_ntd": int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0)),
            "is_closed": is_closed,
            "bars_held": int(ex_i - en_i + 1),
            "hold_bars": hold_bars,
            "bar_mins": bar_mins,
            "exit_reason": exit_reason,
        })
    return out


def settle_and_track_convex_strategies(ledger, latest_date, strat_cfg):
    settled_msgs, active_msgs, open_convex_records = [], [], []
    if not any(k in strat_cfg for k in CONVEX_GROUP_IDS) or not os.path.exists(TX_1M_CACHE_PATH):
        return settled_msgs, active_msgs, open_convex_records

    try:
        dt_cut = datetime.strptime(latest_date, "%Y-%m-%d") - timedelta(days=85)
        cut_str = dt_cut.strftime("%Y-%m-%d")
        raw_1m = pd.read_parquet(TX_1M_CACHE_PATH)
        raw_1m = raw_1m[raw_1m["date"].astype(str).str.slice(0, 10) >= cut_str]
        tfs = _resample_recent_15_30_from_1m(raw_1m)
        if not tfs:
            return settled_msgs, active_msgs, open_convex_records

        df15, df30 = tfs[15], tfs[30]
        sig_a2, sig_a1, sig_a3l = _gen_live_convex_signals(df15, df30)

        L_WIDE_15M  = {"sl_m": 0.50, "be_r": 1.6, "tr_trig_r": 2.2, "tr_back_r": 1.25, "tp_r": None, "hold_bars": 64}
        S_FAST_15M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.80, "tp_r": 3.5,  "hold_bars": 18}
        L_SWING_30M = {"sl_m": 0.55, "be_r": 1.8, "tr_trig_r": 2.3, "tr_back_r": 1.30, "tp_r": None, "hold_bars": 72}
        S_FAST_30M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.85, "tp_r": 3.2,  "hold_bars": 16}

        all_cands = []
        if "A2" in strat_cfg:
            all_cands.extend(_trace_convex_candidates(
                df30, sig_a2, L_SWING_30M, S_FAST_30M, "A2", strat_cfg["A2"]["name"],
                float(strat_cfg["A2"].get("risk_pct", 0.0030)), 30
            ))
        if "A1" in strat_cfg:
            all_cands.extend(_trace_convex_candidates(
                df15, sig_a1, L_WIDE_15M, S_FAST_15M, "A1", strat_cfg["A1"]["name"],
                float(strat_cfg["A1"].get("risk_pct", 0.0035)), 15
            ))
        if "A3L" in strat_cfg:
            all_cands.extend(_trace_convex_candidates(
                df15, sig_a3l, L_WIDE_15M, S_FAST_15M, "A3L", strat_cfg["A3L"]["name"],
                float(strat_cfg["A3L"].get("risk_pct", 0.0030)), 15
            ))

        prio_map = {"A2": 0, "A1": 1, "A3L": 2}
        all_cands.sort(key=lambda x: (x["entry_ts"], prio_map.get(x["strat_id"], 9)))

        accepted = []
        active_slots = []
        for tr in all_cands:
            en_t = tr["entry_ts"]
            active_slots = [(ext, d) for (ext, d) in active_slots if ext > en_t]
            if sum(1 for (_, d) in active_slots if d == tr["dir_sign"]) >= CONVEX_MAX_SAME_DIR_SLOTS:
                continue
            accepted.append(tr)
            active_slots.append((tr["exit_ts"], tr["dir_sign"]))

        existing_closed_ids = {t.get("id") for t in ledger.get("closed_trades", [])}
        for tr in accepted:
            if tr["entry_date"] < CONVEX_LIVE_START_DATE:
                continue
            if tr["is_closed"]:
                if tr["id"] in existing_closed_ids:
                    continue
                ledger["closed_trades"].append({
                    "id": tr["id"], "strat_id": tr["strat_id"], "strat_name": tr["strat_name"],
                    "asset": "futures", "code": "TX", "name": f"台指期({tr['bar_mins']}m全天候)",
                    "direction": tr["direction"], "entry_date": tr["entry_date"], "exit_date": tr["exit_date"],
                    "entry_time": tr["entry_time"], "exit_time": tr["exit_time"],
                    "entry_price": tr["entry_price"], "exit_price": tr["exit_price"],
                    "hold_days": 1, "days_held": 1, "vol_ref": tr["vol_ref"],
                    "stop_pts": tr["stop_pts"], "tmf_lots": tr["tmf_lots"],
                    "net_pnl": tr["net_pnl"], "net_ntd": tr["net_ntd"], "unit": "點",
                    "exit_reason": f"{tr['exit_reason']}({tr['exit_date']} {tr['exit_time']})",
                })
                existing_closed_ids.add(tr["id"])
                settled_msgs.append(
                    f"• <b>[{tr['strat_name']}]</b> {tr['direction']} {tr['tmf_lots']}口微台 ({tr['exit_reason']})："
                    f"<b>{tr['net_pnl']:+.1f} 點（{tr['net_ntd']:+,}元）</b>"
                )
            else:
                hrs_held = round(tr["bars_held"] * tr["bar_mins"] / 60.0, 1)
                hrs_max = round(tr["hold_bars"] * tr["bar_mins"] / 60.0, 1)
                open_convex_records.append({
                    "id": tr["id"], "strat_id": tr["strat_id"], "strat_name": tr["strat_name"],
                    "asset": "futures", "code": "TX", "name": f"台指期({tr['bar_mins']}m順勢)",
                    "direction": tr["direction"], "entry_date": tr["entry_date"], "entry_time": tr["entry_time"],
                    "entry_price": tr["entry_price"], "hold_days": 2, "days_held": 1,
                    "stop_pts": tr["stop_pts"], "trail_stop_price": tr["cur_stop_price"],
                    "unreal_pts": tr["net_pnl"], "tmf_lots": tr["tmf_lots"], "auto_convex": True,
                })
                active_msgs.append(
                    f"• <b>[{tr['strat_name']}]</b> {tr['direction']} <b>{tr['tmf_lots']}口微台</b> "
                    f"({tr['entry_date']} {tr['entry_time']}進 {tr['entry_price']:,.0f}｜已抱 {hrs_held}/{hrs_max}h)："
                    f"保護線 <b>{tr['cur_stop_price']:,.0f}</b>｜浮動 <b>{tr['net_pnl']:+.1f} 點</b>"
                )
    except Exception as e:
        print(f"⚠️ 全天候順勢三核 (A2/A1/A3L) 對帳警告：{e}")

    return settled_msgs, active_msgs, open_convex_records


def settle_s2_stock_5m_intraday(ledger, latest_date, strat_cfg, name_map):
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
        df["code"], df["date"], df["time"] = df["code"].astype(str).str.strip(), df["date"].astype(str).str.slice(0, 10), df["time"].astype(str).str.slice(0, 5)
        df = df[(df["date"] <= latest_date) & (df["code"].str.len() == 4) & df["code"].str.isdigit() & (~df["code"].str.startswith(("00", "28", "58", "60")))].copy()
        if df.empty or (latest_date not in df["date"].values):
            return settled_msgs
        df = df.drop_duplicates(["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)
        daily = df.groupby(["code", "date"], as_index=False).agg(d_open=("open", "first"), d_close=("close", "last"), d_vol=("volume", "sum")).sort_values(["code", "date"]).reset_index(drop=True)
        if daily["date"].nunique() < 3:
            return settled_msgs
        daily["prev_c"] = daily.groupby("code")["d_close"].shift(1)
        daily["prev2_c"] = daily.groupby("code")["d_close"].shift(2)
        daily["prev_vol"] = daily.groupby("code")["d_vol"].shift(1)
        daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
        daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]
        today_base = daily[(daily["date"] == latest_date) & (daily["prev_c"] >= 15.0) & (daily["prev_amt"] >= 8e7) & (daily["prev_vol"] > 0) & (daily["prev_ret"] >= 5.5)].copy()
        if today_base.empty:
            return settled_msgs
        df_today = df[(df["date"] == latest_date) & (df["code"].isin(today_base["code"].unique()))].copy()
        df_today["tp_v"] = ((df_today["high"].astype(float) + df_today["low"].astype(float) + df_today["close"].astype(float)) / 3.0) * df_today["volume"].astype(float)
        s15 = df_today[df_today["time"] <= "09:10"].groupby("code", as_index=False).agg(op0900=("open", "first"), hi_s=("high", "max"), lo_s=("low", "min"), cl_s=("close", "last"), vol_s=("volume", "sum"), pv_s=("tp_v", "sum"))
        s15["vwap_s"] = s15["pv_s"] / s15["vol_s"].replace(0, np.nan)
        m15 = today_base.merge(s15, on="code", how="inner")
        m15["gap_pct"] = (m15["op0900"] - m15["prev_c"]) / m15["prev_c"] * 100.0
        m15["vol_share"] = m15["vol_s"] / m15["prev_vol"]
        cands = m15[(m15["gap_pct"] >= 1.0) & (m15["gap_pct"] <= 6.5) & (m15["vol_share"] >= 0.20) & (m15["cl_s"] < m15["vwap_s"]) & (m15["cl_s"] < m15["op0900"])].sort_values("vol_share", ascending=False).head(3)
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
            entry_p, prev_c = float(bars.iloc[0]["open"]), float(r["prev_c"])
            if entry_p <= prev_c * 0.985 or entry_p >= prev_c * 1.090:
                continue
            sl_p, lu_p = min(entry_p * 1.045, max(float(r["hi_s"]) * 1.008, entry_p * 1.015)), prev_c * 1.098
            hi_arr, cl_arr = bars["high"].to_numpy(float), bars["close"].to_numpy(float)
            raw_ret, exit_p, exit_reason = None, float(cl_arr[-1]), "13:20尾盤回補"
            for hb in hi_arr:
                if hb >= lu_p:
                    raw_ret, exit_p, exit_reason = -((lu_p - entry_p) / entry_p * 100.0 + 0.50), round(lu_p, 2), "觸漲停回補懲罰"
                    break
                if hb >= sl_p:
                    raw_ret, exit_p, exit_reason = -((sl_p - entry_p) / entry_p * 100.0), round(sl_p, 2), "破早盤高點停損"
                    break
            if raw_ret is None:
                raw_ret = (entry_p - exit_p) / entry_p * 100.0
            net_pct = round(float(raw_ret - 0.30), 2)
            nm = name_map.get(code, code)
            ledger["closed_trades"].append({
                "id": tid, "strat_id": "S2", "strat_name": sname, "asset": "stock", "code": code, "name": nm,
                "direction": "放空", "entry_date": latest_date, "exit_date": latest_date, "entry_price": round(entry_p, 2),
                "exit_price": round(exit_p, 2), "hold_days": 0, "days_held": 0, "alloc_ntd": 100_000,
                "net_pnl": net_pct, "unit": "%", "exit_reason": exit_reason
            })
            settled_msgs.append(f"• <b>[{sname}]</b> {code} {nm}：<b>{net_pct:+.2f}%</b>")
    except Exception as e:
        print(f"⚠️ S2 結算警告：{e}")
    return settled_msgs


def decrypt_ledger_vault():
    if not os.path.exists(ENCRYPTED_LEDGER_VAULT_PATH) or not ALPHA_LAB_PASSWORD:
        return None
    try:
        with open(ENCRYPTED_LEDGER_VAULT_PATH, "r", encoding="utf-8") as f:
            v = json.load(f)
        salt, iv, ct = base64.b64decode(v["salt"]), base64.b64decode(v["iv"]), base64.b64decode(v["ct"])
        kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=int(v.get("iter", 150000)))
        data = json.loads(AESGCM(kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))).decrypt(iv, ct, None).decode("utf-8"))
        if isinstance(data, dict):
            data.setdefault("open_positions", [])
            data.setdefault("closed_trades", [])
            data.setdefault("pending_signals", [])
            return data
    except Exception as e:
        print(f"⚠️ 解密金庫失敗：{e}")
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
    salt, iv = os.urandom(16), os.urandom(12)
    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=150000)
    vault_payload = {
        "v": 1, "alg": "AES-256-GCM", "kdf": "PBKDF2-SHA256", "iter": 150000,
        "salt": base64.b64encode(salt).decode("ascii"),
        "iv": base64.b64encode(iv).decode("ascii"),
        "ct": base64.b64encode(AESGCM(kdf.derive(ALPHA_LAB_PASSWORD.encode("utf-8"))).encrypt(iv, raw_bytes, None)).decode("ascii"),
        "updated_at": ledger_data.get("updated_at", "")
    }
    os.makedirs(os.path.dirname(ENCRYPTED_LEDGER_VAULT_PATH), exist_ok=True)
    with open(ENCRYPTED_LEDGER_VAULT_PATH, "w", encoding="utf-8") as f:
        json.dump(vault_payload, f, ensure_ascii=False, separators=(",", ":"))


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
    end_str, start_str = now_tw.strftime("%Y-%m-%d"), (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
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
        p_df["chg_pct"] = (p_df["close"] - p_df["prev_close"]) / p_df["prev_close"].replace(0, np.nan) * 100.0
        p_df["range_pct"] = (p_df["max"] - p_df["min"]) / p_df["prev_close"].replace(0, np.nan) * 100.0
        p_df["ma20"] = p_df["close"].rolling(20).mean()
        p_df["bias_ma20"] = (p_df["close"] - p_df["ma20"]) / p_df["ma20"] * 100.0
        p_df["vr1"] = p_df["vol_lots"] / p_df["vol_lots"].shift(1).replace(0, np.nan)
        p_df["atr10_pct"] = p_df["range_pct"].rolling(10).mean().fillna(5.0)
        frames.append(p_df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def fetch_recent_full_session_tx(days=160):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str, start_str = now_tw.strftime("%Y-%m-%d"), (now_tw - timedelta(days=days)).strftime("%Y-%m-%d")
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
        nb = night_map.get(d_str)
        full_rows.append({
            "date": d_str,
            "open": nb["open"] if nb and nb["open"] > 0 else row["open"],
            "max": max(row["max"], nb["max"]) if nb and nb["max"] > 0 else row["max"],
            "min": min(row["min"], nb["min"]) if nb and nb["min"] > 0 else row["min"],
            "close": row["close"], "day_open": row["open"], "day_max": row["max"], "day_min": row["min"],
            "night_open": nb["open"] if nb else row["open"], "night_max": nb["max"] if nb else row["max"],
            "night_min": nb["min"] if nb else row["min"], "night_close": nb["close"] if nb else row["open"]
        })
    tx = pd.DataFrame(full_rows)
    prev_c = tx["close"].shift(1)
    tx["day_ret_1d"] = ((tx["close"] - prev_c) / prev_c.replace(0, np.nan) * 100.0).fillna(0.0)
    tr = pd.concat([tx["max"] - tx["min"], (tx["max"] - prev_c).abs(), (tx["min"] - prev_c).abs()], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3).mean().fillna(250.0)
    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_str, end_date=end_str)
    if not taiex.empty:
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        tx = tx.merge(taiex.sort_values("date").drop_duplicates("date")[["date", "idx_c"]], on="date", how="left")
        tx["basis_pct"] = (tx["close"] - tx["idx_c"]) / tx["idx_c"] * 100.0
    else:
        tx["basis_pct"] = 0.0
    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_str, end_date=end_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tx = tx.merge(inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi"), on="date", how="left")
        tx = tx.merge(inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("foreign_yi"), on="date", how="left")
    else:
        tx["inst_total_yi"], tx["foreign_yi"] = 0.0, 0.0
    tx["inst_total_yi"], tx["foreign_yi"] = tx["inst_total_yi"].fillna(0.0), tx["foreign_yi"].fillna(0.0)
    tx["foreign_5d_yi"] = tx["foreign_yi"].rolling(5).sum().fillna(0.0)
    tx["ma20"] = tx["close"].rolling(20).mean()
    tx["ma60"] = tx["close"].rolling(60).mean()
    tx["bias_ma20"] = (tx["close"] - tx["ma20"]) / tx["ma20"] * 100.0
    return tx


def _build_m1_cooldown_map(ledger):
    stop_map = {}
    for t in ledger.get("closed_trades", []):
        if t.get("strat_id") == "M1" and str(t.get("exit_reason", "")).startswith(("吊燈", "停損")):
            c = str(t.get("code", "")).strip()
            ed = str(t.get("exit_date", "")).strip()
            if c and ed and ed > stop_map.get(c, ""):
                stop_map[c] = ed
    return stop_map


def _is_m1_in_cooldown(code, signal_date, stop_map, cal_dates_sorted):
    last_stop_d = stop_map.get(str(code).strip())
    if not last_stop_d:
        return False, 0
    if cal_dates_sorted:
        past_after_stop = [d for d in cal_dates_sorted if last_stop_d < d <= signal_date]
        elapsed_td = len(past_after_stop)
        if elapsed_td < M1_STOP_COOLDOWN_DAYS:
            return True, elapsed_td
    return False, M1_STOP_COOLDOWN_DAYS


def run_live_strategies():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    strat_cfg, strat_list = load_active_strategy_config()
    active_count = len(strat_list)
    print(f"📡 啟動【正式上線策略庫（{active_count} 大認證精銳・v3.5 含H1空頭護盾）】({now_tw.strftime('%Y-%m-%d %H:%M')})...")

    ledger = load_ledger()
    ledger["open_positions"] = [
        p for p in ledger.get("open_positions", [])
        if not (p.get("auto_convex") or p.get("strat_id") in CONVEX_GROUP_IDS)
    ]

    name_map = get_stock_name_map()
    hot_sectors = load_hot_sectors_map()
    market_temp, target_exp_pct, temp_cmd_txt = get_today_temperature()

    dash_chip_date, s1_dash_candidates, s2_watch_cnt = extract_s1_and_s2_pool_from_dashboard()
    t20_payload = load_t20_forward_payload()
    t20_top5 = (t20_payload or {}).get("top5", [])
    t20_shield_alert = bool((t20_payload or {}).get("defensive_shield_alert", False))
    m1_shield_active = bool(t20_shield_alert or (market_temp is not None and market_temp < 45))

    target_codes = []
    for p in ledger["open_positions"]:
        if p.get("asset") == "stock" and p.get("code"):
            target_codes.append(str(p["code"]).strip())
    for s in ledger["pending_signals"]:
        if s.get("asset") == "stock" and s.get("code") and s.get("strat_id") in strat_cfg:
            target_codes.append(str(s["code"]).strip())
    for s in s1_dash_candidates:
        if len(str(s.get("c", "")).strip()) == 4:
            target_codes.append(str(s["c"]).strip())
    for x in t20_top5:
        if len(str(x.get("code", "")).strip()) == 4:
            target_codes.append(str(x["code"]).strip())
    target_codes = list(dict.fromkeys(target_codes))

    sdf = fetch_recent_stock_df(target_codes, days=90) if target_codes else pd.DataFrame()
    tx = fetch_recent_full_session_tx(days=160)

    if sdf.empty and tx.empty:
        print("⚠️ 無法取得今日行情資料，結束追蹤。")
        return

    latest_date = str(tx["date"].max()) if not tx.empty else str(sdf["date"].max())
    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")
    cal_dates_sorted = sorted(sdf["date"].astype(str).unique().tolist()) if not sdf.empty else []

    stock_today = {}
    if not sdf.empty:
        for _, r in sdf[sdf["date"] == latest_date].iterrows():
            stock_today[str(r["code"])] = r.to_dict()

    tx_today = tx[tx["date"] == latest_date].iloc[-1].to_dict() if (not tx.empty and latest_date in tx["date"].values) else None

    entered_today_msgs, exited_today_msgs, holding_msgs, skipped_s1_msgs = [], [], [], []

    day_atr3, day_park5, intraday_settled_msgs = get_day_vol_and_settle_intraday(ledger, latest_date, strat_cfg)
    exited_today_msgs.extend(intraday_settled_msgs)
    exited_today_msgs.extend(settle_n1_night_session(ledger, tx, latest_date, strat_cfg))

    convex_settled_msgs, convex_active_msgs, open_convex_records = settle_and_track_convex_strategies(ledger, latest_date, strat_cfg)
    exited_today_msgs.extend(convex_settled_msgs)
    holding_msgs.extend(convex_active_msgs)

    exited_today_msgs.extend(settle_s2_stock_5m_intraday(ledger, latest_date, strat_cfg, name_map))

    remaining_pending = []
    active_s1_codes = {p["code"] for p in ledger["open_positions"] if p.get("asset") == "stock" and p.get("strat_id") != "M1"}
    active_m1_codes = {p["code"] for p in ledger["open_positions"] if p.get("asset") == "stock" and p.get("strat_id") == "M1"}
    already_entered_ids = {p["id"] for p in ledger["open_positions"]} | {t["id"] for t in ledger["closed_trades"] if "id" in t}
    s1_entered_today_cnt = 0
    s1_skipped_items = []

    for sig in ledger["pending_signals"]:
        if sig.get("strat_id") not in strat_cfg:
            continue
        if str(sig.get("signal_date", "")) >= latest_date:
            remaining_pending.append(sig)
            continue

        code = str(sig["code"]).strip()
        pos_id = f"{sig['strat_id']}_{latest_date}_{code}"
        if pos_id in already_entered_ids:
            continue

        is_fut = sig["asset"] == "futures"
        if is_fut and tx_today:
            entry_sess = sig.get("entry_session", "day_open")
            open_p = float(tx_today["day_open"]) if entry_sess == "day_open" else float(tx_today["open"])
            tmf_lots = int(sig.get("tmf_lots", 1))
            init_sl_pts = float(sig.get("stop_pts", 250.0))
            pos_rec = {
                "id": pos_id, "strat_id": sig["strat_id"], "strat_name": sig["strat_name"],
                "asset": "futures", "code": "TX", "name": "台指期",
                "direction": sig["direction"], "entry_date": latest_date, "entry_session": entry_sess,
                "entry_price": open_p, "hold_days": sig["hold_days"], "days_held": 0,
                "atr3_ref": float(sig.get("atr3_ref", 250.0)), "stop_pts": init_sl_pts,
                "be_trig_pts": sig.get("be_trig_pts"), "trail_trig_pts": sig.get("trail_trig_pts"),
                "trail_back_pts": sig.get("trail_back_pts"), "best_profit_pts": 0.0, "tmf_lots": tmf_lots
            }
            if sig["strat_id"] == "H1":
                pos_rec["park5_ref"] = float(sig.get("park5_ref", day_park5))
                pos_rec["chand_width_pts"] = float(sig.get("chand_width_pts", round(pos_rec["park5_ref"] * 2.0, 0)))
                pos_rec["best_low_price"] = open_p
                pos_rec["cur_stop_price"] = round(open_p + init_sl_pts, 1)
                pos_rec["exit_on_ma20_reclaim"] = True
                pos_rec["pending_ma20_exit"] = False
            ledger["open_positions"].append(pos_rec)
            extra_h1 = f" (初始保護線 {round(open_p + init_sl_pts):,})" if sig["strat_id"] == "H1" else ""
            entered_today_msgs.append(
                f"• <b>[{sig['strat_name']}]</b> 台指期 ({sig['direction']}・<b>{tmf_lots}口微台</b>)｜08:45進場 <b>{open_p:,.0f}</b>{extra_h1}"
            )
        elif (not is_fut) and code in stock_today:
            q = stock_today[code]
            open_p = float(q["open"])
            if sig["strat_id"] == "M1":
                if len(active_m1_codes) >= M1_MAX_SLOTS or code in active_m1_codes:
                    continue
                atr10_v = float(q.get("atr10_pct", 5.0) or 5.0)
                sl_pct = -float(np.clip(1.8 * atr10_v, 8.0, 14.0))
                active_m1_codes.add(code)
                ledger["open_positions"].append({
                    "id": pos_id, "strat_id": "M1", "strat_name": sig["strat_name"],
                    "asset": "stock", "code": code, "name": sig.get("name") or name_map.get(code, code),
                    "direction": "做多", "entry_date": latest_date, "entry_price": open_p,
                    "peak_price": open_p, "atr10_ref": round(atr10_v, 2),
                    "hold_days": 20, "days_held": 0,
                    "alloc_ntd": int(sig.get("alloc_ntd", M1_SLOT_ALLOC_NTD)),
                    "stop_pct": round(sl_pct, 2), "best_profit_pct": 0.0
                })
                entered_today_msgs.append(
                    f"• <b>[{sig['strat_name']}]</b> {code} {name_map.get(code, code)} (5槽×10萬)｜09:00進場 <b>{open_p:.2f}</b> (吊燈 -{abs(sl_pct):.1f}%)"
                )
            else:
                if len(active_s1_codes) >= MAX_CONCURRENT_STOCKS or s1_entered_today_cnt >= MAX_DAILY_SHORTS or code in active_s1_codes:
                    continue
                prev_c = float(sig["signal_close"]) if float(sig.get("signal_close", 0) or 0) > 0 else float(q["prev_close"])
                gap_pct = (open_p - prev_c) / prev_c * 100.0 if prev_c > 0 else 0.0
                if sig["strat_id"] == "S1" and not (0.5 <= gap_pct <= 3.0 and q["vr1"] <= 0.85 and q["atr10_pct"] <= 6.0):
                    s1_skipped_items.append(f"{code} {name_map.get(code, code)}(跳空{gap_pct:+.1f}%/量比{q['vr1']:.2f}x)")
                    continue
                active_s1_codes.add(code)
                s1_entered_today_cnt += 1
                ledger["open_positions"].append({
                    "id": pos_id, "strat_id": sig["strat_id"], "strat_name": sig["strat_name"],
                    "asset": "stock", "code": code, "name": sig.get("name") or name_map.get(code, code),
                    "direction": sig["direction"], "entry_date": latest_date, "entry_price": open_p,
                    "hold_days": sig["hold_days"], "days_held": 0,
                    "alloc_ntd": int(sig.get("alloc_ntd", 100_000)),
                    "stop_pct": float(sig.get("stop_pct", -4.0)), "best_profit_pct": 0.0
                })
                entered_today_msgs.append(
                    f"• <b>[{sig['strat_name']}]</b> {code} {name_map.get(code, code)}｜開盤進場 <b>{open_p:.2f}</b>"
                )

    if s1_skipped_items:
        sample_sk = "、".join(s1_skipped_items[:3])
        more_sk = f" 等{len(s1_skipped_items)}檔" if len(s1_skipped_items) > 3 else ""
        skipped_s1_msgs.append(f"• [S1開盤紀律略過] {sample_sk}{more_sk}（未達開高0.5~3%且量縮≤0.85x）")

    ledger["pending_signals"] = remaining_pending

    still_open = []
    for pos in ledger["open_positions"]:
        is_fut = pos["asset"] == "futures"
        is_long = pos["direction"] == "做多"
        already_evaluated_today = (pos.get("last_eval_date") == latest_date)
        if not already_evaluated_today:
            pos["days_held"] = 1 if pos["entry_date"] == latest_date else int(pos.get("days_held", 0)) + 1
            pos["last_eval_date"] = latest_date

        if is_fut and tx_today:
            entry_p, close_p, tmf_lots = float(pos["entry_price"]), float(tx_today["close"]), int(pos.get("tmf_lots", 1))
            if pos.get("strat_id") == "H1":
                chand_w = float(pos.get("chand_width_pts") or round(float(pos.get("park5_ref", day_park5)) * 2.0, 0))
                cur_stop_p = float(pos.get("cur_stop_price") or (entry_p + float(pos.get("stop_pts", 300.0))))
                best_lo = float(pos.get("best_low_price") or entry_p)

                if already_evaluated_today:
                    unreal_pts = round((entry_p - close_p) - 6.0, 1)
                    ma20_tag = "｜⚠️昨收站回MA20，今08:45開盤解除" if pos.get("pending_ma20_exit") else ""
                    still_open.append(pos)
                    holding_msgs.append(
                        f"• <b>[{pos['strat_name']}]</b> 放空 {tmf_lots}口微台 ({pos['days_held']}/{pos['hold_days']}日｜吊燈 <b>{cur_stop_p:,.0f}</b>)："
                        f"浮動 <b>{unreal_pts:+.1f} 點</b>{ma20_tag}"
                    )
                    continue

                # 若前一交易日收盤已站回 MA20，先檢核隔夜夜盤是否觸及保護線，否則於今日 08:45 日盤開盤平倉解除護盾
                if pos.get("pending_ma20_exit"):
                    n_op, n_hi = float(tx_today["night_open"]), float(tx_today["night_max"])
                    if n_op >= cur_stop_p:
                        ex_p, exit_reason = n_op, "夜盤跳空觸吊燈停損"
                    elif n_hi >= cur_stop_p:
                        ex_p, exit_reason = cur_stop_p, "夜盤觸及Parkinson吊燈"
                    else:
                        ex_p, exit_reason = float(tx_today["day_open"]), "站回月線MA20・隔早08:45解除護盾"
                    net_pts = round((entry_p - ex_p) - 6.0, 1)
                    net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
                    ledger["closed_trades"].append({
                        **pos, "exit_date": latest_date, "exit_price": round(ex_p, 1),
                        "net_pnl": net_pts, "net_ntd": net_ntd, "unit": "點", "exit_reason": exit_reason
                    })
                    exited_today_msgs.append(f"• <b>[{pos['strat_name']}]</b> {tmf_lots}口 ({exit_reason})：<b>{net_pts:+.1f} 點（{net_ntd:+,}元）</b>")
                    continue

                is_day1 = (pos["entry_date"] == latest_date) and (pos.get("entry_session", "day_open") == "day_open")
                segments = [("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))] if is_day1 else [
                    ("夜盤", float(tx_today["night_open"]), float(tx_today["night_max"]), float(tx_today["night_min"])),
                    ("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))
                ]
                exited, ex_p, exit_reason = False, close_p, ""
                for seg_idx, (seg_name, s_open, s_hi, s_lo) in enumerate(segments):
                    is_first_seg = (is_day1 and seg_idx == 0)
                    if (not is_first_seg) and s_open >= cur_stop_p:
                        exited, ex_p, exit_reason = True, s_open, f"{seg_name}跳空觸吊燈停損"
                        break
                    if s_hi >= cur_stop_p:
                        exited, ex_p, exit_reason = True, cur_stop_p, f"{seg_name}觸及Parkinson吊燈"
                        break
                    if s_lo < best_lo:
                        best_lo = s_lo

                if (not exited) and pos["days_held"] >= int(pos.get("hold_days", 25)):
                    exited, ex_p, exit_reason = True, close_p, f"抱滿{pos['hold_days']}日到期平倉"

                if exited:
                    net_pts = round((entry_p - ex_p) - 6.0, 1)
                    net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
                    ledger["closed_trades"].append({
                        **pos, "exit_date": latest_date, "exit_price": round(ex_p, 1),
                        "net_pnl": net_pts, "net_ntd": net_ntd, "unit": "點", "exit_reason": exit_reason
                    })
                    exited_today_msgs.append(f"• <b>[{pos['strat_name']}]</b> {tmf_lots}口 ({exit_reason})：<b>{net_pts:+.1f} 點（{net_ntd:+,}元）</b>")
                else:
                    new_stop_p = round(min(cur_stop_p, best_lo + chand_w), 1)
                    pos["best_low_price"] = round(best_lo, 1)
                    pos["cur_stop_price"] = new_stop_p
                    pos["stop_pts"] = round(new_stop_p - entry_p, 1)
                    ma20_v = tx_today.get("ma20")
                    if pos.get("exit_on_ma20_reclaim", True) and pd.notna(ma20_v) and close_p > float(ma20_v):
                        pos["pending_ma20_exit"] = True
                    unreal_pts = round((entry_p - close_p) - 6.0, 1)
                    still_open.append(pos)
                    ma20_note = "｜⚠️<b>收盤站回MA20，明早08:45開盤平倉解除</b>" if pos.get("pending_ma20_exit") else ""
                    holding_msgs.append(
                        f"• <b>[{pos['strat_name']}]</b> 放空 <b>{tmf_lots}口微台</b> ({pos['days_held']}/{pos['hold_days']}日｜進 {entry_p:,.0f})："
                        f"吊燈保護線 <b>{new_stop_p:,.0f}</b>｜浮動 <b>{unreal_pts:+.1f} 點</b>{ma20_note}"
                    )
                continue

            if already_evaluated_today:
                unreal_pts = round(((close_p - entry_p) if is_long else (entry_p - close_p)) - 6.0, 1)
                still_open.append(pos)
                holding_msgs.append(f"• <b>[{pos['strat_name']}]</b> 台指期 {tmf_lots}口 ({pos['days_held']}/{pos['hold_days']}日)：浮動 <b>{unreal_pts:+.1f} 點</b>")
                continue
            atr3_ref, current_sl, best_prof = float(pos.get("atr3_ref", 250.0)), float(pos.get("stop_pts", 250.0)), float(pos.get("best_profit_pts", 0.0))
            be_trig, tr_trig, tr_back = pos.get("be_trig_pts"), pos.get("trail_trig_pts"), pos.get("trail_back_pts")
            is_day1 = (pos["entry_date"] == latest_date) and (pos.get("entry_session", "day_open") == "day_open")
            segments = [("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))] if is_day1 else [
                ("夜盤", float(tx_today["night_open"]), float(tx_today["night_max"]), float(tx_today["night_min"])),
                ("日盤", float(tx_today["day_open"]), float(tx_today["day_max"]), float(tx_today["day_min"]))
            ]
            exited, exit_raw_pts, exit_reason = False, 0.0, ""
            for seg_name, s_open, s_hi, s_lo in segments:
                open_pnl = (s_open - entry_p) if is_long else (entry_p - s_open)
                if open_pnl <= -current_sl:
                    exited, exit_raw_pts, exit_reason = True, open_pnl, f"{seg_name}跳空觸價停損"
                    break
                worst_pnl, best_pnl = ((s_lo - entry_p) if is_long else (entry_p - s_hi)), ((s_hi - entry_p) if is_long else (entry_p - s_lo))
                if worst_pnl <= -current_sl:
                    exited, exit_raw_pts, exit_reason = True, -current_sl, f"{seg_name}觸及停損"
                    break
                if best_pnl > best_prof:
                    best_prof = best_pnl
                if be_trig is not None and best_prof >= float(be_trig):
                    current_sl = min(current_sl, -20.0)
                if tr_trig is not None and tr_back is not None and best_prof >= float(tr_trig):
                    eff_back = min(float(tr_back), atr3_ref * 0.35) if ((not is_long) and best_prof >= atr3_ref * 1.5) else float(tr_back)
                    current_sl = min(current_sl, -(best_prof - eff_back))
            pos["stop_pts"], pos["best_profit_pts"] = round(current_sl, 1), round(best_prof, 1)
            if not exited and pos["days_held"] >= pos["hold_days"]:
                exited, exit_raw_pts, exit_reason = True, ((close_p - entry_p) if is_long else (entry_p - close_p)), f"抱滿{pos['hold_days']}日平倉"
            if exited:
                net_pts = round(exit_raw_pts - 6.0, 1)
                net_ntd = int(round(net_pts * TMF_POINT_VALUE * tmf_lots, 0))
                ledger["closed_trades"].append({**pos, "exit_date": latest_date, "exit_price": close_p, "net_pnl": net_pts, "net_ntd": net_ntd, "unit": "點", "exit_reason": exit_reason})
                exited_today_msgs.append(f"• <b>[{pos['strat_name']}]</b> {tmf_lots}口 ({exit_reason})：<b>{net_pts:+.1f} 點（{net_ntd:+,}元）</b>")
            else:
                unreal_pts = round(((close_p - entry_p) if is_long else (entry_p - close_p)) - 6.0, 1)
                still_open.append(pos)
                holding_msgs.append(f"• <b>[{pos['strat_name']}]</b> 台指期 {tmf_lots}口 ({pos['days_held']}/{pos['hold_days']}日)：浮動 <b>{unreal_pts:+.1f} 點</b>")
        elif (not is_fut) and pos["code"] in stock_today:
            q = stock_today[pos["code"]]
            entry_p, close_p = float(pos["entry_price"]), float(q["close"])
            if pos.get("strat_id") == "M1":
                atr10_ref = float(pos.get("atr10_ref") or q.get("atr10_pct") or 5.0)
                sl_w = float(np.clip(1.8 * atr10_ref, 8.0, 14.0)) / 100.0
                prev_peak = float(pos.get("peak_price") or entry_p)
                cur_stop_p = float(pos.get("trail_stop_price") or entry_p * (1.0 - sl_w))
                if already_evaluated_today:
                    unreal_pct = round((close_p - entry_p) / entry_p * 100.0 - 0.25, 2)
                    still_open.append(pos)
                    holding_msgs.append(f"• <b>[M1波段]</b> {pos['code']} {pos['name']} ({pos['days_held']}/20日)：現 {close_p:.2f}｜吊燈 {cur_stop_p:.2f}｜<b>{unreal_pct:+.2f}%</b>")
                    continue
                hit_stop = float(q["min"]) <= cur_stop_p
                hit_time = pos["days_held"] >= int(pos.get("hold_days", 20))
                if hit_stop or hit_time:
                    ex_p = cur_stop_p if hit_stop else close_p
                    net_pct = round((ex_p - entry_p) / entry_p * 100.0 - 0.25, 2)
                    reason = "吊燈停損出場" if hit_stop else "抱滿20日到期出場"
                    ledger["closed_trades"].append({**pos, "exit_date": latest_date, "exit_price": round(ex_p, 2), "net_pnl": net_pct, "unit": "%", "exit_reason": reason})
                    exited_today_msgs.append(f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({reason})：<b>{net_pct:+.2f}%</b>")
                else:
                    new_peak = max(prev_peak, float(q["max"]))
                    pos["peak_price"] = round(new_peak, 2)
                    pos["trail_stop_price"] = round(max(cur_stop_p, new_peak * (1.0 - sl_w)), 2)
                    pos["stop_pct"] = round((pos["trail_stop_price"] - entry_p) / entry_p * 100.0, 2)
                    still_open.append(pos)
                    unreal_pct = round((close_p - entry_p) / entry_p * 100.0 - 0.25, 2)
                    holding_msgs.append(f"• <b>[M1波段]</b> {pos['code']} {pos['name']} ({pos['days_held']}/20日)：現 {close_p:.2f}｜吊燈 {pos['trail_stop_price']:.2f}｜<b>{unreal_pct:+.2f}%</b>")
            else:
                stop_pct = float(pos.get("stop_pct", -4.0))
                if already_evaluated_today:
                    unreal_pct = round((((close_p - entry_p) / entry_p * 100.0) if is_long else ((entry_p - close_p) / entry_p * 100.0)) - 0.25, 2)
                    still_open.append(pos)
                    holding_msgs.append(f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({pos['days_held']}/{pos['hold_days']}日)：<b>{unreal_pct:+.2f}%</b>")
                    continue
                worst_p = float(q["min"]) if is_long else float(q["max"])
                worst_ret = ((worst_p - entry_p) / entry_p * 100.0) if is_long else ((entry_p - worst_p) / entry_p * 100.0)
                hit_stop, hit_time = (worst_ret <= stop_pct), (pos["days_held"] >= pos["hold_days"])
                if hit_stop or hit_time:
                    raw_pct = stop_pct if hit_stop else (((close_p - entry_p) / entry_p * 100.0) if is_long else ((entry_p - close_p) / entry_p * 100.0))
                    net_pct = round(raw_pct - 0.25, 2)
                    reason = "觸發停損" if hit_stop else f"抱滿{pos['hold_days']}日到期出場"
                    ledger["closed_trades"].append({**pos, "exit_date": latest_date, "exit_price": close_p, "net_pnl": net_pct, "unit": "%", "exit_reason": reason})
                    exited_today_msgs.append(f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({reason})：<b>{net_pct:+.2f}%</b>")
                else:
                    still_open.append(pos)
                    unreal_pct = round((((close_p - entry_p) / entry_p * 100.0) if is_long else ((entry_p - close_p) / entry_p * 100.0)) - 0.25, 2)
                    holding_msgs.append(f"• <b>[{pos['strat_name']}]</b> {pos['code']} {pos['name']} ({pos['days_held']}/{pos['hold_days']}日)：<b>{unreal_pct:+.2f}%</b>")
        else:
            still_open.append(pos)

    still_open.extend(open_convex_records)
    ledger["open_positions"] = still_open

    raw_candidates = []

    # 1. M1 AI 自動選股波段多單
    m1_queued_count = 0
    if "M1" in strat_cfg and t20_top5 and (not m1_shield_active):
        v7_bs_map = load_dashboard_v7_bs_map()
        stop_map = _build_m1_cooldown_map(ledger)
        occupied_m1 = active_m1_codes | {str(x["code"]).strip() for x in ledger["pending_signals"] if x.get("strat_id") == "M1"}
        cur_m1_slots = len(occupied_m1)

        for item in t20_top5:
            if cur_m1_slots >= M1_MAX_SLOTS or m1_queued_count >= M1_MAX_NEW_PER_DAY:
                break
            c = str(item.get("code", "")).strip()
            if not c or c in occupied_m1:
                continue
            if v7_bs_map.get(c, 0) >= 2:
                continue
            in_cd, elapsed_td = _is_m1_in_cooldown(c, latest_date, stop_map, cal_dates_sorted)
            if in_cd:
                print(f"⏸️ [M1防呆冷卻] {c} 停損後僅隔 {elapsed_td}/{M1_STOP_COOLDOWN_DAYS} 交易日，暫不買回。")
                continue
            q_row = stock_today.get(c, {})
            if stop_map.get(c) and q_row and float(q_row.get("chg_pct", 0.0) or 0.0) <= 0.0:
                print(f"⏸️ [M1防呆收紅] {c} 停損後重返榜單但當日未收紅，暫不接刀。")
                continue
            nm = str(item.get("name") or name_map.get(c, c))
            raw_candidates.append({
                "strat_id": "M1", "strat_name": strat_cfg["M1"]["name"],
                "priority": float(strat_cfg["M1"].get("priority", 1.12)) - m1_queued_count * 0.001,
                "asset": "stock", "code": c, "name": nm,
                "direction": "做多", "hold_days": 20, "alloc_ntd": M1_SLOT_ALLOC_NTD,
                "signal_date": latest_date, "signal_close": float(item.get("close", 0) or 0),
                "note": f"M1波段5槽×10萬｜勝率{item.get('prob_pct')}%｜吊燈-1.8×ATR10(冷卻3日+收紅防呆)"
            })
            occupied_m1.add(c)
            cur_m1_slots += 1
            m1_queued_count += 1

    # 2. S1 打黑K v5.0（完整收錄達標首選供戰情室橫向捲軸與 06:00 合併清單顯示）
    if "S1" in strat_cfg and s1_dash_candidates and (not dash_chip_date or dash_chip_date == latest_date):
        for idx_s1, s in enumerate(s1_dash_candidates):
            c = str(s.get("c", "")).strip()
            r_row = stock_today.get(c, {})
            if r_row and float(r_row.get("atr10_pct", 0.0) or 0.0) > 6.0:
                continue
            eff_s1_alloc, risk_tags = evaluate_stock_risk_tags(r_row, 100_000)
            bs_val = int(s.get("bs", 1) or 1)
            vr_val = float(s.get("vr1") if s.get("vr1") is not None else (s.get("vr5", 1.0) or 1.0))
            sec_name = str(s.get("sec") or s.get("sector") or "").strip()
            is_hot_sector = bool(sec_name and sec_name in hot_sectors)
            sector_warn = f"｜🛡️強勢族群({sec_name})防軋空" if is_hot_sector else ""
            extra_risk = f"｜{risk_tags}" if (risk_tags and risk_tags != "風險正常") else ""
            s1_prio = float(strat_cfg["S1"].get("priority", 0.95)) - idx_s1 * 0.0001 - (0.05 if is_hot_sector else 0.0)
            raw_candidates.append({
                "strat_id": "S1", "strat_name": strat_cfg["S1"]["name"],
                "priority": s1_prio,
                "asset": "stock", "code": c, "name": s.get("n", c),
                "direction": "放空", "hold_days": 1, "stop_pct": -4.0, "alloc_ntd": eff_s1_alloc,
                "bs": bs_val, "vol_ratio": round(vr_val, 2),
                "signal_date": latest_date, "signal_close": float(s.get("p", 0) or (r_row.get("close", 0) if r_row else 0)),
                "note": f"B級({eff_s1_alloc/10000:.1f}萬｜惡化{bs_val}分/量比{vr_val:.2f}x){extra_risk}{sector_warn}"
            })

    # 3. S7 & S8 日線台指
    if tx_today:
        c_tx, atr3 = float(tx_today["close"]), float(tx_today["atr_3"])
        nxt_td = get_next_trading_day_approx(dt_latest)
        txo_latest = load_latest_txo_features()
        txo_is_fresh = bool(txo_latest and txo_latest.get("date") == latest_date)
        pc_bias20 = txo_latest["txo_pc_bias20"] if txo_is_fresh else None
        vix_chg = txo_latest["txo_vix_chg"] if txo_is_fresh else None

        if "S7" in strat_cfg and (tx_today["inst_total_yi"] < -100.0) and (tx_today["basis_pct"] > 0.25) and (pc_bias20 is not None) and (pc_bias20 < 0.0):
            is_high_conv = (vix_chg is not None) and (vix_chg > 0.0)
            s7_risk_pct = 0.010 if is_high_conv else 0.005
            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s7 = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * s7_risk_pct) // (sl_s7 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S7", "strat_name": strat_cfg["S7"]["name"], "priority": float(strat_cfg["S7"].get("priority", 1.18)),
                "asset": "futures", "code": "TX", "name": "台指期", "direction": "放空", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3, "stop_pts": sl_s7, "be_trig_pts": round(atr3 * 0.45, 0), "trail_trig_pts": round(atr3 * 0.90, 0), "trail_back_pts": round(atr3 * 0.45, 0),
                "tmf_lots": lots_s7, "signal_date": latest_date, "signal_close": c_tx,
                "note": f"{'AA恐慌1.0%' if is_high_conv else 'B級降倉0.5%'}｜08:45進 {lots_s7}口微台｜停損 {sl_s7:.0f}點"
            })

        if "S8" in strat_cfg and is_third_wednesday(nxt_td) and tx_today["bias_ma20"] > 0 and tx_today["foreign_yi"] > 0:
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s8 = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.010) // (sl_s8 * TMF_POINT_VALUE))))
            raw_candidates.append({
                "strat_id": "S8", "strat_name": strat_cfg["S8"]["name"], "priority": float(strat_cfg["S8"].get("priority", 1.28)),
                "asset": "futures", "code": "TX", "name": "台指期", "direction": "做多", "hold_days": 1, "entry_session": "day_open",
                "atr3_ref": atr3, "stop_pts": sl_s8, "be_trig_pts": None, "trail_trig_pts": round(atr3 * 0.90, 0), "trail_back_pts": round(atr3 * 0.45, 0),
                "tmf_lots": lots_s8, "signal_date": latest_date, "signal_close": c_tx,
                "note": f"AA級1.0%｜08:45進 {lots_s8}口微台｜停損 {sl_s8:.0f}點"
            })

        # H1 空頭季線雙均底倉護盾：收 < MA60 & MA20 < MA60 & 外資近5日累賣 <= -150億（單一不疊倉）
        h1_occupied = (
            any(p.get("strat_id") == "H1" for p in still_open)
            or any(x.get("strat_id") == "H1" for x in ledger.get("pending_signals", []))
        )
        ma20_v, ma60_v = tx_today.get("ma20"), tx_today.get("ma60")
        f5_yi = float(tx_today.get("foreign_5d_yi", 0.0) or 0.0)
        if (
            "H1" in strat_cfg
            and (not h1_occupied)
            and pd.notna(ma20_v)
            and pd.notna(ma60_v)
            and (c_tx < float(ma60_v))
            and (float(ma20_v) < float(ma60_v))
            and (f5_yi <= _scaled_yi(-150.0, ma20_v))
        ):
            p5_ref = day_park5 if day_park5 > 0 else atr3
            sl_h1 = round(float(np.clip(p5_ref * 1.30, 90.0, 900.0)), 0)
            chand_h1 = round(float(np.clip(p5_ref * 2.00, 120.0, 1200.0)), 0)
            h1_risk_p = float(strat_cfg["H1"].get("risk_pct", 0.0050))
            lots_h1 = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * h1_risk_p) // (sl_h1 * TMF_POINT_VALUE))))
            hedge_per_1m_spot = max(1, int(round(500_000 / max(c_tx * TMF_POINT_VALUE, 1.0))))
            raw_candidates.append({
                "strat_id": "H1", "strat_name": strat_cfg["H1"]["name"], "priority": float(strat_cfg["H1"].get("priority", 1.24)),
                "asset": "futures", "code": "TX", "name": "台指期(空頭護盾)", "direction": "放空", "hold_days": 25, "entry_session": "day_open",
                "atr3_ref": atr3, "park5_ref": p5_ref, "stop_pts": sl_h1, "chand_width_pts": chand_h1,
                "tmf_lots": lots_h1, "signal_date": latest_date, "signal_close": c_tx,
                "note": (
                    f"A級{h1_risk_p*100:.2f}%｜08:45放空 {lots_h1}口微台(或每100萬現貨對沖約{hedge_per_1m_spot}口)｜"
                    f"初損 {sl_h1:.0f}點/吊燈 {chand_h1:.0f}點｜外資5日 {f5_yi:+.0f}億"
                )
            })

    raw_candidates.sort(key=lambda x: x["priority"], reverse=True)
    seen_s1_codes = {p["code"] for p in still_open if p.get("asset") == "stock" and p.get("strat_id") != "M1"}
    selected_signals, s1_rank_no = [], 0
    for cand in raw_candidates:
        if cand["asset"] == "futures" or cand["strat_id"] == "M1":
            selected_signals.append(cand)
        else:
            if cand["code"] in seen_s1_codes:
                continue
            seen_s1_codes.add(cand["code"])
            s1_rank_no += 1
            cand["note"] = f"首選#{s1_rank_no}｜" + cand["note"]
            selected_signals.append(cand)

    existing_keys = {(x["strat_id"], x["signal_date"], x["code"]) for x in ledger["pending_signals"]}
    for s in selected_signals:
        if (s["strat_id"], s["signal_date"], s["code"]) not in existing_keys:
            ledger["pending_signals"].append(s)

    today_tw_str = now_tw.strftime("%Y-%m-%d")
    manual_run = is_manual_dispatch()

    # 合併連假／週末期間已靜默結算但尚未推播之損益訊息，確保連假後首個開盤日 06:00 一併呈報
    prev_buf_exits = list(ledger.get("buffered_settled_msgs") or [])
    prev_buf_entries = list(ledger.get("buffered_entry_msgs") or [])
    all_exited_msgs = list(dict.fromkeys(prev_buf_exits + list(exited_today_msgs)))
    all_entry_msgs = list(dict.fromkeys(prev_buf_entries + list(entered_today_msgs) + list(skipped_s1_msgs)))

    # 休市日／週末靜音鎖：今日台股不開盤時，僅靜默更新加密金庫帳本，不發送 06:00 晨間戰報打擾
    if (not manual_run) and (not is_twse_trading_day(today_tw_str)):
        ledger["buffered_settled_msgs"] = all_exited_msgs
        ledger["buffered_entry_msgs"] = all_entry_msgs
        ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
        save_ledger(ledger)
        print(f"⏭️ 今日 ({today_tw_str}) 為台股週末／國定休市日，已完成帳本靜默結算存檔，06:00 晨報順延至下一開市日推播。")
        return

    if (not manual_run) and (ledger.get("last_morning_alert_date") == today_tw_str):
        ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
        save_ledger(ledger)
        print(f"⏭️ 今日 ({today_tw_str}) 06:00 晨報已推播過，自動靜音略過。")
        return

    prep_dt = now_tw if (today_tw_str > latest_date and is_twse_trading_day(today_tw_str)) else get_next_trading_day_approx(dt_latest)
    prep_wd = prep_dt.weekday()

    i2b_cfg = strat_cfg.get("I2b", {})
    i2b_t1_r = float(i2b_cfg.get("risk_pct", I2B_T1_RISK_PCT))
    i2b_t2_r = float(i2b_cfg.get("alt_track_risk_pct", I2B_T2_RISK_PCT))
    i2b_sl = round(float(np.clip(day_park5 * 0.55, 70.0, 900.0)), 0)
    i2b_t1_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * i2b_t1_r) // (i2b_sl * TMF_POINT_VALUE))))
    i2b_t2_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * i2b_t2_r) // (i2b_sl * TMF_POINT_VALUE))))

    # 預先檢核 latest_date 盤後籌碼是否已為今日即將到來之 09:15 觸發『軌二跨日電子失血上膛』
    latest_bias20 = float(tx_today["bias_ma20"]) if (tx_today and pd.notna(tx_today.get("bias_ma20"))) else None
    t2_next_chip = get_i2b_v2_track2_chip_status(latest_date, prev_tx_bias20=latest_bias20)

    i6_risk_p = float(strat_cfg.get("I6", {}).get("risk_pct", 0.0075))
    i6_sl = round(float(np.clip(day_park5 * 0.55, 70.0, 900.0)), 0)
    i6_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * i6_risk_p) // (i6_sl * TMF_POINT_VALUE))))

    n1_risk_p = float(strat_cfg.get("N1", {}).get("risk_pct", 0.0075))
    n1_sl = round(float(np.clip(day_park5 * 0.60, 90.0, 500.0)), 0)
    n1_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * n1_risk_p) // (n1_sl * TMF_POINT_VALUE))))
    n1_active_overnight = bool(
        "N1" in strat_cfg and tx_today
        and float(tx_today.get("foreign_yi", 0.0)) >= _scaled_yi(150.0, tx_today.get("ma20"))
        and float(tx_today.get("bias_ma20", 0.0)) > 0.0
        and float(tx_today.get("day_ret_1d", 0.0)) > 0.0
    )

    a2_sl_l = round(float(np.clip(day_park5 * 0.55, 70.0, 900.0)), 0)
    a1_sl_l = round(float(np.clip(day_park5 * 0.50, 70.0, 900.0)), 0)
    a2_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * float(strat_cfg.get("A2", {}).get("risk_pct", 0.0030))) // (a2_sl_l * TMF_POINT_VALUE))))
    a1_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * float(strat_cfg.get("A1", {}).get("risk_pct", 0.0035))) // (a1_sl_l * TMF_POINT_VALUE))))
    a3_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * float(strat_cfg.get("A3L", {}).get("risk_pct", 0.0030))) // (a1_sl_l * TMF_POINT_VALUE))))

    # 彙整今日 08:45 台指開盤與 09:00 個股開盤之「第一行立即執行結論」
    today_pending = [s for s in ledger["pending_signals"] if s["signal_date"] == latest_date]
    fut_open_orders = [s for s in today_pending if s["asset"] == "futures"]
    m1_open_orders = [s for s in today_pending if s["strat_id"] == "M1"]
    s1_open_watch = [s for s in today_pending if s["strat_id"] == "S1"]

    h1_open_list = [p for p in still_open if p.get("strat_id") == "H1"]
    fut_0845_actions = []
    if n1_active_overnight:
        fut_0845_actions.append(f"平倉 N1 夜盤多 {n1_lots}口")
    if h1_open_list and h1_open_list[0].get("pending_ma20_exit"):
        fut_0845_actions.append(f"08:45 H1 空頭護盾解除提醒(平倉回補 {h1_open_list[0].get('tmf_lots', 1)}口)")
    for fs in fut_open_orders:
        fut_0845_actions.append(f"新進 {fs['strat_id']} {fs['direction']} {fs.get('tmf_lots', 1)}口(停損{fs.get('stop_pts', 0):.0f}點)")

    if fut_0845_actions:
        top_fut_conclusion = f"👉 <b>08:45 台指開盤結論：🚨 立即執行 ➔ {' ＋ '.join(fut_0845_actions)}</b>"
    else:
        top_fut_conclusion = "👉 <b>08:45 台指開盤結論：🛑 空手免動作</b>（無隔夜單須平倉、無日線 S8/S7/H1 新訊號）"

    if m1_open_orders:
        m1_names = "、".join([f"{x['code']} {x['name']}" for x in m1_open_orders])
        top_stk_conclusion = f"👉 <b>09:00 個股開盤結論：🚀 M1 波段多新進 {m1_names}</b>（S1當沖空等 09:15 雷達判定）"
    else:
        m1_reason = "市場偏弱護盾暫停開新倉" if m1_shield_active else f"持有 {len(active_m1_codes)}/{M1_MAX_SLOTS}槽無新訊號"
        s1_hint = f"｜S1候選 {len(s1_open_watch)}檔等 09:15 雷達" if s1_open_watch else ""
        top_stk_conclusion = f"👉 <b>09:00 個股開盤結論：🛑 開盤免動作</b>（M1 {m1_reason}{s1_hint}）"

    if prep_wd == 2:
        i2b_line = "• <b>[09:15 I2b 雙軌空]</b> 🛑 週三結算例行休兵 (0口)"
    elif t2_next_chip["armed"]:
        i2b_line = (
            f"• <b>[09:15 I2b 雙軌空]</b> ⏳ 待09:15開盤判定｜{t2_next_chip['summary']} "
            f"(若達標下 軌一<b>{i2b_t1_lots}口</b> / 軌二<b>{i2b_t2_lots}口</b>｜SL {i2b_sl:.0f}/TP {round(i2b_sl*1.5):.0f})"
        )
    else:
        i2b_line = (
            f"• <b>[09:15 I2b 雙軌空]</b> ⏳ 待09:15開盤判定｜{t2_next_chip['summary']} "
            f"(若軌一達標下 <b>{i2b_t1_lots}口</b>｜SL {i2b_sl:.0f}/TP {round(i2b_sl*1.5):.0f})"
        )

    intraday_ready_lines = [i2b_line]
    intraday_ready_lines.append(
        f"• <b>[09:15 S1/S2 個股空]</b> ⏳ 待09:15開盤量價判定（掃描母體：S1 <b>{len(s1_dash_candidates)}檔</b> / S2 <b>{s2_watch_cnt}檔</b>）"
    )
    intraday_ready_lines.append(
        f"• <b>[09:30 I6 擴散多]</b> ⏳ 待09:30盤中判定（若達標下 <b>{i6_lots}口微台</b>｜SL {i6_sl:.0f}/TP {round(i6_sl*1.5):.0f}）"
    )
    if n1_active_overnight:
        intraday_ready_lines.append(
            f"• <b>[08:45 N1 夜盤平倉提醒]</b> 🚨 昨({latest_date}) 15:15 進場(<b>{n1_lots}口</b>/SL {n1_sl:.0f}點)，未觸損請於 <b>08:45 開盤平倉</b>！"
        )
    elif "N1" in strat_cfg:
        intraday_ready_lines.append(
            f"• <b>[15:15 N1 夜盤多]</b> ⏳ 待15:10外資買超判定（外資≥150億才進｜若達標下 <b>{n1_lots}口</b>/SL {n1_sl:.0f}點）"
        )
    if "H1" in strat_cfg:
        if h1_open_list and h1_open_list[0].get("pending_ma20_exit"):
            hp = h1_open_list[0]
            intraday_ready_lines.append(
                f"• <b>[08:45 H1 空頭護盾解除提醒]</b> 🛡️ 昨({latest_date})收盤已站回月線 MA20，請於 <b>08:45 開盤平倉回補 {hp.get('tmf_lots', 1)}口微台</b>！"
            )
        elif h1_open_list:
            hp = h1_open_list[0]
            intraday_ready_lines.append(
                f"• <b>[H1 空頭季線護盾]</b> 🛡️ 在途保護現貨中 (<b>{hp.get('tmf_lots', 1)}口微台</b>｜{hp.get('days_held', 1)}/25日｜吊燈 <b>{hp.get('cur_stop_price', 0):,.0f}</b>)"
            )
        else:
            ma60_cur = tx_today.get("ma60") if tx_today else None
            f5_cur = float(tx_today.get("foreign_5d_yi", 0.0) or 0.0) if tx_today else 0.0
            is_bear_armed = bool(tx_today and pd.notna(ma60_cur) and float(tx_today["close"]) < float(ma60_cur) and float(tx_today["ma20"]) < float(ma60_cur))
            h1_stat = f"空頭排列已成形(外資5日{f5_cur:+.0f}億，達-150億啟動)" if is_bear_armed else "多頭休眠中(不干擾現貨)"
            intraday_ready_lines.append(f"• <b>[H1 空頭季線護盾]</b> ⚪ {h1_stat}")
    if any(k in strat_cfg for k in CONVEX_GROUP_IDS):
        intraday_ready_lines.append(
            f"• <b>[全天候 A2/A1/A3L]</b> 🤖 15m/30m連續監控中（目前在途 <b>{len(open_convex_records)}筆</b>｜若突破每次下 <b>{a2_lots}/{a1_lots}/{a3_lots}口</b>）"
        )
    intraday_ready_lines.append(
        f"• <b>[M1 波段5槽×10萬]</b> 持有 <b>{len(active_m1_codes)}/{M1_MAX_SLOTS}槽</b>｜{'🛡️護盾減倉暫停開新倉' if m1_shield_active else '🟢可依序補槽'}"
    )

    # 期貨策略改讀永豐 Shioaji 真實平倉紀錄 (~/trader/closed_trades.jsonl)，個股維持原帳本追蹤
    sj_closed_by_sid = {}
    sj_closed_path = "/home/timliu_tl13/trader/closed_trades.jsonl"
    if os.path.exists(sj_closed_path):
        try:
            with open(sj_closed_path, "r", encoding="utf-8") as cf:
                for line in cf:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    k = str(rec.get("strategy_key") or "").strip()
                    if k:
                        sj_closed_by_sid.setdefault(k, []).append({
                            "net_pnl": float(rec.get("pts", 0.0) or 0.0),
                            "net_ntd": int(round(float(rec.get("pnl_ntd", 0.0) or 0.0))),
                            "mode": str(rec.get("mode") or "SIM"),
                        })
        except Exception as e:
            print(f"⚠️ 讀取永豐平倉紀錄異常: {e}")

    is_monday = (now_tw.weekday() == 0)
    summary_lines, idle_count = [], 0
    for s_item in strat_list:
        sid, sname = s_item["id"], s_item["name"]
        is_fut = (s_item.get("asset_type") == "futures")
        unit = "點" if is_fut else "%"
        trs = sj_closed_by_sid.get(sid, []) if is_fut else [t for t in ledger["closed_trades"] if t["strat_id"] == sid]
        if not trs:
            idle_count += 1
            if is_monday:
                summary_lines.append(f"• {sname}：尚無已平倉紀錄（監控中）")
        else:
            cnt = len(trs)
            wr = sum(1 for t in trs if t["net_pnl"] > 0) / cnt * 100.0
            tot = sum(t["net_pnl"] for t in trs)
            ntd_sum = sum(int(t.get("net_ntd", 0) or 0) for t in trs)
            ntd_tag = f"（{ntd_sum:+,}元）" if (is_fut and ntd_sum != 0) else ""
            mode_tag = ""
            if is_fut:
                modes = {t.get("mode", "SIM") for t in trs}
                mode_tag = "[永豐實盤]" if modes == {"LIVE"} else ("[永豐模擬]" if modes == {"SIM"} else "[永豐混算]")
            fmt_tot = f"{tot:+.1f} 點" if is_fut else f"{tot:+.2f}%"
            summary_lines.append(f"• {mode_tag}<b>{sname}</b>：{cnt}筆｜勝率 <b>{wr:.0f}%</b>｜累計 <b>{fmt_tot}</b>{ntd_tag}")

    if (not is_monday) and idle_count > 0:
        summary_lines.append(f"• 其餘 {idle_count} 支策略監控中（期貨待永豐平倉入帳）")

    next_sig_lines = []
    for fs in fut_open_orders:
        next_sig_lines.append(f"• 🚨 <b>[08:45 立即開盤執行｜{fs['strat_name']}]</b> 台指期 TX ➔ {fs['note']}")

    if m1_open_orders:
        next_sig_lines.append(f"• 🚨 <b>[09:00 開盤買進｜M1 AI波段多（共 {len(m1_open_orders)} 檔・每槽10萬）]</b>")
        for idx_m, ms in enumerate(m1_open_orders, 1):
            sc_p = float(ms.get("signal_close", 0) or 0)
            p_txt = f" (昨收 {sc_p:.2f})" if sc_p > 0 else ""
            short_m_note = str(ms.get("note", "")).replace("M1波段5槽×10萬｜", "")
            next_sig_lines.append(f"  {idx_m}. <b>{ms['code']} {ms['name']}</b>{p_txt} ➔ {short_m_note}")

    if s1_open_watch:
        next_sig_lines.append(f"• ⏳ <b>[等09:15量縮確認才空｜S1]</b>（共 <b>{len(s1_open_watch)}</b> 檔候選・預設B級10萬）")
        show_s1 = s1_open_watch[:12]
        for idx_s, ss in enumerate(show_s1, 1):
            raw_n = re.sub(r"^首選#\d+｜", "", str(ss.get("note", "")))
            raw_n = raw_n.replace("｜風險正常", "").replace("風險正常", "")
            raw_n = raw_n.replace("B級(10.0萬｜", "(").replace("B級(5.0萬｜", "(⚠️縮半5萬｜")
            raw_n = re.sub(r"｜⚠️ATR10=([0-9.]+)%高波動\(部位縮半\)", r" ⚠️ATR\1%", raw_n).strip("｜ ")
            next_sig_lines.append(f"  {idx_s}. <b>{ss['code']} {ss['name']}</b> {raw_n}")
        if len(s1_open_watch) > len(show_s1):
            rem_cnt = len(s1_open_watch) - len(show_s1)
            next_sig_lines.append(f"  └ 另有 {rem_cnt} 檔已同步至戰情室橫向捲軸與 09:15 自動掃描池")

    regime_status_txt = f"<b>讀取失敗</b>（🟡 {temp_cmd_txt}）" if market_temp is None else f"<b>{market_temp} / 100</b>｜{temp_cmd_txt}"

    report = [
        f"📡 <b>【06:00 晨間戰備總表（{active_count} 大認證精銳・v3.5）】</b>（{latest_date} 基準）",
        top_fut_conclusion,
        top_stk_conclusion,
        f"🌡️ 市場溫度：{regime_status_txt}｜Parkinson5：<b>{day_park5:.0f}點</b>",
        "━━━━━━━━━━━━━━━━━━",
        "<b>⏳ 盤中／夜盤待判定時程（非立即下單，達標時另發通知）</b>", *intraday_ready_lines,
    ]
    if next_sig_lines:
        report.extend(["━━━━━━━━━━━━━━━━━━", "<b>🎯 今日開盤訊號與觀察明細</b>", *next_sig_lines])
    if holding_msgs:
        report.extend(["━━━━━━━━━━━━━━━━━━", "<b>📦 持有中部位</b>", *holding_msgs])
    if all_exited_msgs:
        report.extend(["━━━━━━━━━━━━━━━━━━", "<b>💰 前日結算／當沖入帳</b>", *all_exited_msgs])
    if all_entry_msgs:
        report.extend(["━━━━━━━━━━━━━━━━━━", "<b>🚀 前日日線進場與檢核紀錄</b>", *all_entry_msgs])
    if summary_lines:
        report.extend(["━━━━━━━━━━━━━━━━━━", "<b>📊 累計實盤</b>", *summary_lines])

    send_telegram_text("\n".join(report), label=f"{active_count}大認證精銳戰報")
    ledger["buffered_settled_msgs"] = []
    ledger["buffered_entry_msgs"] = []
    ledger["last_morning_alert_date"] = today_tw_str
    ledger["updated_at"] = now_tw.strftime("%Y-%m-%d %H:%M")
    save_ledger(ledger)
    print(f"🎉 正式上線 {active_count} 大認證精銳策略庫追蹤完成！")


if __name__ == "__main__":
    run_live_strategies()
