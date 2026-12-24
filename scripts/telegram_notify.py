import os
import sys
import json
import time
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import urllib3
import numpy as np
import pandas as pd

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

try:
    from track_active_etf_holdings import ACTIVE_HIST_PATH, compute_active_consensus_signals
except Exception:
    ACTIVE_HIST_PATH = "data/active_etf/active_etf_holdings_hist.parquet"
    compute_active_consensus_signals = None

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()
FINMIND_TOKEN = (
    os.environ.get("FINMIND_TOKEN", "").strip()
    or os.environ.get("FINMIND_API_TOKEN", "").strip()
)
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
REGISTRY_PATH = "public/strategy_registry.json"
DATA_PATH = "public/market_dashboard_data.json"
SECTOR_MAP_PATH = "scripts/sector_mapping.json"
HISTORY_PATH = "public/black_k_history.json"
NOTIFY_STATE_PATH = "public/tg_notify_state.json"
TX_1M_CACHE_PATH = "data/tx_1m_5y.parquet"
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
BREADTH_FEAT_CACHE = "data/weight_breadth_5y.parquet"

DEFAULT_ACCOUNT_EQUITY = 1_000_000
TMF_POINT_VALUE = 10
MAX_TMF_LOTS = 15

# I2b v2.0 雙軌聯防門檻（軌一 AA 1.0% / 軌二跨日電子失血共振 A 0.75%）
I2B_T1_DEFAULT_RISK = 0.0100
I2B_T2_DEFAULT_RISK = 0.0075
I2B_T2_DRAIN_MIN = 0.25
I2B_T2_ELEC_FIN_YI_MAX = -15.0
I2B_T2_BIAS20_MAX = 2.5

TSMC_CODE = "2330"
TECH_EX_TSMC = ["2317", "2454", "2308", "2382", "3711", "3231"]
FIN_CORE = ["2881", "2882", "2891"]
CORE_10_CODES = [TSMC_CODE] + TECH_EX_TSMC + FIN_CORE

# 17 檔電金權值備援清單（當本地 weight_breadth_5y.parquet 尚未更新至前一交易日時計價備援）
FALLBACK_TECH_12 = ["2330", "2317", "2454", "2308", "2382", "3711", "2303", "3231", "2357", "2345", "2379", "3034"]
FALLBACK_FIN_5 = ["2881", "2882", "2891", "2886", "2884"]

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}
WEEKDAY_ZH = {0: "週一", 1: "週二", 2: "週三", 3: "週四", 4: "週五", 5: "週六", 6: "週日"}


def is_manual_test_mode():
    return (os.environ.get("GITHUB_EVENT_NAME", "") == "workflow_dispatch") and ("--strict" not in sys.argv)


def sfloat(val, default=0.0):
    if val is None:
        return default
    s = str(val).replace(",", "").replace("+", "").replace("%", "").strip()
    if s in ["", "-", "--", "---", "N/A", "nan", "None", "X"]:
        return default
    try:
        return float(s)
    except Exception:
        return default


def load_live_registry_risk():
    """動態讀取 strategy_registry.json 基準本金與 I2b/I6 風險比例，無硬編碼落差"""
    eq = DEFAULT_ACCOUNT_EQUITY
    i2b_t1 = I2B_T1_DEFAULT_RISK
    i2b_t2 = I2B_T2_DEFAULT_RISK
    i6_r = 0.0075
    if os.path.exists(REGISTRY_PATH):
        try:
            with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
                reg = json.load(f)
            if reg.get("account_equity_ntd"):
                eq = int(reg["account_equity_ntd"])
            for s in reg.get("strategies", []):
                if s.get("id") == "I2b":
                    i2b_t1 = float(s.get("risk_pct", i2b_t1))
                    i2b_t2 = float(s.get("alt_track_risk_pct", i2b_t2))
                elif s.get("id") == "I6":
                    i6_r = float(s.get("risk_pct", i6_r))
        except Exception:
            pass
    return eq, i2b_t1, i2b_t2, i6_r


def is_excluded(code):
    c = str(code).strip()
    return len(c) != 4 or c.startswith(("28", "58", "60", "00")) or (c in HEAVY_EXCLUDE)


def build_hot_sector_context(data, top_n=10, min_ret_pct=4.0, floor_ret_pct=1.5):
    """
    建立 107 細產業強勢族群防軋空對照上下文：
    - hot_sectors: {sector_name: daily_ret_pct}
    - stock_secs_map: {code: [sector_names...]}
    """
    hot_sectors = {}
    sectors = (data or {}).get("sectors", [])
    ranked = sorted(
        [s for s in sectors if s.get("n") and s.get("d") is not None],
        key=lambda x: float(x.get("d", 0.0)),
        reverse=True,
    )
    for idx, s in enumerate(ranked):
        sn = str(s["n"]).strip()
        dv = float(s.get("d", 0.0))
        if (idx < top_n and dv >= floor_ret_pct) or dv >= min_ret_pct:
            hot_sectors[sn] = dv

    stock_secs_map = {}
    raw_ss = (data or {}).get("stock_sectors")
    if isinstance(raw_ss, dict) and raw_ss:
        for c, secs in raw_ss.items():
            if isinstance(secs, list) and secs:
                stock_secs_map[str(c).strip()] = [str(x).strip() for x in secs if str(x).strip()]

    for item in (data or {}).get("v7_stocks", []):
        c = str(item.get("c", "")).strip()
        if not c or c in stock_secs_map:
            continue
        secs = item.get("secs")
        if isinstance(secs, list) and secs:
            stock_secs_map[c] = [str(x).strip() for x in secs if str(x).strip()]
        else:
            sec_one = str(item.get("sec") or item.get("sector") or "").strip()
            if sec_one:
                stock_secs_map[c] = [sec_one]

    if not stock_secs_map and os.path.exists(SECTOR_MAP_PATH):
        try:
            quotes_map = (data or {}).get("all_quotes", {})
            rev_name = {str(v.get("n", "")).strip(): str(k).strip() for k, v in quotes_map.items() if v.get("n")}
            with open(SECTOR_MAP_PATH, "r", encoding="utf-8") as f:
                s_map = json.load(f)
            for sec in s_map:
                sn = str(sec.get("name", "")).strip()
                if not sn:
                    continue
                for m in sec.get("members", []):
                    mc = str(m.get("c") or rev_name.get(str(m.get("n", "")).strip(), "") or "").strip()
                    if mc:
                        lst = stock_secs_map.setdefault(mc, [])
                        if sn not in lst:
                            lst.append(sn)
        except Exception:
            pass

    return hot_sectors, stock_secs_map


def match_hot_sector_warning(code, hot_sectors, stock_secs_map, fallback_item=None):
    if not hot_sectors:
        return None, None
    c = str(code).strip()
    secs = list(stock_secs_map.get(c, []))
    if fallback_item:
        fb_secs = fallback_item.get("secs")
        if isinstance(fb_secs, list):
            for x in fb_secs:
                xs = str(x).strip()
                if xs and xs not in secs:
                    secs.append(xs)
        fb_one = str(fallback_item.get("sec") or fallback_item.get("sector") or "").strip()
        if fb_one and fb_one not in secs:
            secs.append(fb_one)

    best_sec, best_ret = None, None
    for sn in secs:
        if sn in hot_sectors:
            rv = float(hot_sectors[sn])
            if best_ret is None or rv > best_ret:
                best_sec, best_ret = sn, rv
    return best_sec, best_ret


def load_notify_state():
    if os.path.exists(NOTIFY_STATE_PATH):
        try:
            with open(NOTIFY_STATE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_notify_state(state):
    os.makedirs(os.path.dirname(NOTIFY_STATE_PATH), exist_ok=True)
    with open(NOTIFY_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def make_list_signature(chip_date, prime_list, sniper_list):
    items = [(str(s.get("c", "")), int(s.get("bs", 0)), round(float(s.get("p", 0)), 2)) for s in prime_list]
    snipers = [str(s.get("c", "")) for s in sniper_list]
    raw = json.dumps({"date": chip_date, "items": items, "snipers": snipers}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def has_single_stock_chip_data(s):
    return (
        abs(float(s.get("d1", 0) or 0)) > 0.001
        or abs(float(s.get("mf1", 0) or 0)) > 0.001
        or abs(float(s.get("mf5", 0) or 0)) > 0.001
    )


def check_chip_data_completeness(v7_stocks):
    valid_universe = [s for s in v7_stocks if not is_excluded(s.get("c", ""))]
    if not valid_universe:
        return False, 0.0
    complete_cnt = sum(1 for s in valid_universe if has_single_stock_chip_data(s))
    ratio = round(complete_cnt / len(valid_universe) * 100.0, 1)
    return ratio >= 50.0, ratio


def select_black_k_prime_candidates(v7_stocks):
    candidates = []
    for s in v7_stocks:
        c = str(s.get("c", "")).strip()
        if is_excluded(c) or s.get("news_risk"):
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
            s_copy["_priority"] = priority
            s_copy["_is_surge_weak"] = is_surge_weak
            s_copy["_vol_ratio"] = vol_ratio
            candidates.append(s_copy)

    candidates.sort(key=lambda x: (-x.get("_priority", 0), float(x.get("sc", 0) or 0)))
    return candidates


def filter_sniper_with_v7_veto(sniper_list, v7_stocks):
    v7_map = {str(s.get("c", "")).strip(): s for s in (v7_stocks or [])}
    passed = []
    vetoed = []
    for item in (sniper_list or []):
        c = str(item.get("c", "")).strip()
        if is_excluded(c):
            continue
        v7 = v7_map.get(c)
        if v7:
            d1 = float(v7.get("d1", 0) or 0)
            mf5 = float(v7.get("mf5", 0) or 0)
            sit_buy = int(v7.get("sit_buy", 0) or 0)
            is_wave = bool(v7.get("isWavePrime")) or (int(v7.get("sms", 0) or 0) == 1 and d1 <= -5 and mf5 >= 1.0)
            has_news = bool(v7.get("news_risk"))
            if d1 <= -15.0 or mf5 > 3.0 or sit_buy == 1 or is_wave or has_news:
                vetoed.append(f"{c} {item.get('n', '')}")
                continue
        passed.append(item)
    return passed, vetoed


def send_telegram(text):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("⚠️ 尚未設定 TG_BOT_TOKEN 或 TG_CHAT_ID，跳過發送。")
        return False
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        text.replace("<b>", "__B_OPEN__").replace("</b>", "__B_CLOSE__")
        .replace("<code>", "__C_OPEN__").replace("</code>", "__C_CLOSE__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__B_OPEN__", "<b>").replace("__B_CLOSE__", "</b>")
        .replace("__C_OPEN__", "<code>").replace("__C_CLOSE__", "</code>")
    )
    for chunk in [safe_html[i:i + 3800] for i in range(0, len(safe_html), 3800)]:
        payload = {
            "chat_id": TG_CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }
        sent = False
        for attempt in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    sent = True
                    break
                if resp.status_code == 400 and "parse entities" in resp.text:
                    plain_text = (
                        chunk.replace("<b>", "").replace("</b>", "")
                        .replace("<code>", "").replace("</code>", "")
                        .replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
                    )
                    r2 = requests.post(
                        url,
                        json={"chat_id": TG_CHAT_ID, "text": plain_text, "disable_web_page_preview": True},
                        timeout=20
                    )
                    if r2.status_code == 200:
                        sent = True
                        break
                print(f"⚠️ Telegram 回應異常 (第 {attempt + 1} 次): {resp.status_code} {resp.text[:150]}")
            except Exception as e:
                print(f"⚠️ Telegram 連線瞬斷 (第 {attempt + 1} 次重試): {e}")
            time.sleep(3 * (attempt + 1))
        if not sent:
            print("❌ Telegram 連續 3 次發送失敗，略過通知以確保數據正常存檔。")
            return False
    print("✅ Telegram 訊息發送成功！")
    return True


def wait_until_tw_time(target_hh, target_mm, target_ss=5, max_wait_mins=16):
    if is_manual_test_mode():
        return datetime.utcnow() + timedelta(hours=8)

    now_tw = datetime.utcnow() + timedelta(hours=8)
    target_dt = now_tw.replace(hour=target_hh, minute=target_mm, second=target_ss, microsecond=0)
    wait_sec = (target_dt - now_tw).total_seconds()
    if 0 < wait_sec <= max_wait_mins * 60:
        print(f"⏳ 目前時間 {now_tw.strftime('%H:%M:%S')}，精準等待 {int(wait_sec)} 秒至 {target_dt.strftime('%H:%M:%S')} 擷取快照...")
        time.sleep(wait_sec)
    return datetime.utcnow() + timedelta(hours=8)


def fetch_twse_mis_batch(codes, expected_tw_date=None, include_otc=False, include_taiex=False):
    ex_items = []
    if include_taiex:
        ex_items.append("tse_t00.tw")
    for c in codes:
        c_str = str(c).strip()
        ex_items.append(f"tse_{c_str}.tw")
        if include_otc:
            ex_items.append(f"otc_{c_str}.tw")

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0",
        "Referer": "https://mis.twse.com.tw/stock/fibest.jsp"
    }
    sess = requests.Session()
    try:
        sess.get("https://mis.twse.com.tw/stock/index.jsp", headers=headers, timeout=6, verify=False)
    except Exception:
        pass

    results = {}
    exp_compact = expected_tw_date.replace("-", "") if expected_tw_date else None

    for i in range(0, len(ex_items), 30):
        chunk = ex_items[i:i + 30]
        url = f"https://mis.twse.com.tw/stock/api/getStockInfo.jsp?ex_ch={'|'.join(chunk)}&json=1&delay=0"
        for attempt in range(2):
            try:
                r = sess.get(url, headers=headers, timeout=8, verify=False)
                if r.status_code != 200:
                    continue
                msg_arr = r.json().get("msgArray", [])
                for row in msg_arr:
                    c_code = str(row.get("c", "")).strip()
                    if not c_code:
                        continue
                    q_d = str(row.get("d", "")).strip()
                    if exp_compact and q_d and q_d != exp_compact:
                        continue

                    prev_c = sfloat(row.get("y"))
                    open_p = sfloat(row.get("o"))
                    last_p = sfloat(row.get("z"))
                    if last_p <= 0:
                        b_arr = [sfloat(x) for x in str(row.get("b", "")).split("_") if sfloat(x) > 0]
                        a_arr = [sfloat(x) for x in str(row.get("a", "")).split("_") if sfloat(x) > 0]
                        if b_arr and a_arr:
                            last_p = round((b_arr[0] + a_arr[0]) / 2.0, 2)
                        elif b_arr:
                            last_p = b_arr[0]
                        elif a_arr:
                            last_p = a_arr[0]
                        else:
                            last_p = open_p

                    if open_p <= 0:
                        open_p = last_p
                    hi_p = max(sfloat(row.get("h")), open_p, last_p)
                    lo_raw = sfloat(row.get("l"))
                    lo_p = min(lo_raw, open_p, last_p) if lo_raw > 0 else min(open_p, last_p)
                    vol_lots = sfloat(row.get("v"))

                    if prev_c > 0 and last_p > 0:
                        results[c_code] = {
                            "prev_close": prev_c,
                            "open_price": open_p,
                            "high_price": hi_p,
                            "low_price": lo_p,
                            "price": last_p,
                            "vol_lots": vol_lots,
                            "est_vwap": round((open_p + hi_p + lo_p + last_p) / 4.0, 2),
                            "chg_pct": round((last_p - prev_c) / prev_c * 100.0, 2),
                            "ret_open_pct": round((last_p - open_p) / open_p * 100.0, 3) if open_p > 0 else 0.0,
                            "gap_pct": round((open_p - prev_c) / prev_c * 100.0, 3),
                            "date": q_d
                        }
                break
            except Exception as e:
                print(f"⚠️ 證交所 MIS 批次查詢第 {attempt + 1} 次異常：{e}")
                time.sleep(1.0)

    return results


def fetch_yahoo_intraday_quote(code, expected_tw_date=None, is_index=False, cutoff_hhmm=None):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    symbols = [code] if is_index else [f"{code}.TW", f"{code}.TWO"]

    for sym in symbols:
        try:
            url = f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1m&range=1d"
            r = requests.get(url, headers=headers, timeout=10)
            if r.status_code != 200:
                continue
            res = r.json().get("chart", {}).get("result", [])
            if not res:
                continue
            meta = res[0].get("meta", {})
            reg_time = meta.get("regularMarketTime")
            if expected_tw_date and reg_time:
                q_date = (datetime.utcfromtimestamp(int(reg_time)) + timedelta(hours=8)).strftime("%Y-%m-%d")
                if q_date != expected_tw_date:
                    return None

            prev_close = float(meta.get("previousClose") or meta.get("chartPreviousClose") or 0)
            reg_price = float(meta.get("regularMarketPrice") or 0)
            reg_vol = float(meta.get("regularMarketVolume") or 0) / 1000.0

            open_price = float(meta.get("regularMarketOpen") or 0)
            ts_list = res[0].get("timestamp") or []
            quote_block = (res[0].get("indicators", {}).get("quote") or [{}])[0]
            opens_list = quote_block.get("open") or []
            for ov in opens_list:
                if ov is not None and float(ov) > 0:
                    open_price = float(ov)
                    break
            if open_price <= 0:
                open_price = reg_price

            highs_raw = quote_block.get("high") or []
            lows_raw = quote_block.get("low") or []
            closes_raw = quote_block.get("close") or []
            vols_raw = quote_block.get("volume") or []

            highs_list = [float(hv) for hv in highs_raw if hv is not None and float(hv) > 0]
            lows_list = [float(lv) for lv in lows_raw if lv is not None and float(lv) > 0]
            meta_hi = float(meta.get("regularMarketDayHigh") or 0)
            meta_lo = float(meta.get("regularMarketDayLow") or 0)
            high_price = max([meta_hi, open_price, reg_price, *(highs_list or [0.0])])
            low_cands = [x for x in [meta_lo, *(lows_list or [])] if x > 0] + [open_price, reg_price]
            low_price = min(low_cands)

            tp_v_sum = 0.0
            v_sum = 0.0
            sub_vol_shares = 0.0
            sub_last_p = None
            sub_hi = 0.0
            for idx_b, ts_val in enumerate(ts_list):
                if cutoff_hhmm:
                    hhmm = (datetime.utcfromtimestamp(int(ts_val)) + timedelta(hours=8)).strftime("%H:%M")
                    if hhmm > cutoff_hhmm:
                        continue
                c_b = closes_raw[idx_b] if idx_b < len(closes_raw) else None
                h_b = highs_raw[idx_b] if idx_b < len(highs_raw) else None
                l_b = lows_raw[idx_b] if idx_b < len(lows_raw) else None
                v_b = vols_raw[idx_b] if idx_b < len(vols_raw) else 0
                if c_b is not None and float(c_b) > 0:
                    cf = float(c_b)
                    hf = float(h_b) if (h_b is not None and float(h_b) > 0) else cf
                    lf = float(l_b) if (l_b is not None and float(l_b) > 0) else cf
                    vf = float(v_b or 0)
                    sub_last_p = cf
                    sub_hi = max(sub_hi, hf)
                    sub_vol_shares += vf
                    if vf > 0:
                        tp_v_sum += ((hf + lf + cf) / 3.0) * vf
                        v_sum += vf

            use_p = sub_last_p if (cutoff_hhmm and sub_last_p) else reg_price
            use_vol = (sub_vol_shares / 1000.0) if (cutoff_hhmm and sub_vol_shares > 0) else reg_vol
            use_hi = max(open_price, sub_hi) if (cutoff_hhmm and sub_hi > 0) else high_price
            vwap_val = round(tp_v_sum / v_sum, 2) if v_sum > 0 else round((open_price + use_hi + low_price + use_p) / 4.0, 2)

            if prev_close > 0 and use_p > 0:
                return {
                    "prev_close": prev_close,
                    "open_price": open_price,
                    "high_price": use_hi,
                    "low_price": low_price,
                    "price": use_p,
                    "vol_lots": use_vol,
                    "vwap": vwap_val,
                    "chg_pct": round((use_p - prev_close) / prev_close * 100.0, 2),
                    "ret_open_pct": round((use_p - open_price) / open_price * 100.0, 3) if open_price > 0 else 0.0,
                    "gap_pct": round((open_price - prev_close) / prev_close * 100.0, 3)
                }
        except Exception:
            continue
    return None


def _attach_tx_derived_metrics(tx_dict):
    op = float(tx_dict["open_price"])
    lp = float(tx_dict["price"])
    hi = max(float(tx_dict.get("high_price") or op), op, lp)
    lo_raw = float(tx_dict.get("low_price") or 0)
    lo = min(lo_raw, op, lp) if lo_raw > 0 else min(op, lp)
    tx_dict["high_price"] = hi
    tx_dict["low_price"] = lo
    tx_dict["ret_open_pct"] = round((lp - op) / op * 100.0, 3) if op > 0 else 0.0
    tx_dict["day_pos"] = round((lp - lo) / (hi - lo), 3) if hi > lo else 0.5
    return tx_dict


def fetch_taifex_live_tx(expected_tw_date=None, twse_t00_quote=None):
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0",
        "Content-Type": "application/json",
        "Origin": "https://mis.taifex.com.tw",
        "Referer": "https://mis.taifex.com.tw/futures/RegularSession/EquityIndices/FuturesDomestic/"
    }
    payload = {
        "MarketType": "0", "SymbolType": "F", "KindID": "1", "CID": "TXF",
        "ExpireMonth": "", "RowSize": "全部", "PageNo": "", "SortColumn": "", "AscDesc": "A"
    }
    for attempt in range(3):
        try:
            r = requests.post("https://mis.taifex.com.tw/futures/api/getQuoteList", json=payload, headers=headers, timeout=8)
            if r.status_code == 200:
                q_list = r.json().get("RtData", {}).get("QuoteList", [])
                valid = []
                for row in q_list:
                    sym = str(row.get("SymbolID", "")).strip()
                    if (not sym.startswith("TXF")) or ("/" in sym) or (len(sym) > 7):
                        continue
                    op = sfloat(row.get("COpenPrice"))
                    lp = sfloat(row.get("CLastPrice"))
                    ref = sfloat(row.get("CRefPrice"))
                    hi = sfloat(row.get("CHighPrice"))
                    lo = sfloat(row.get("CLowPrice"))
                    vol = sfloat(row.get("CTotalVolume"))
                    if op > 1000 and lp > 1000 and ref > 1000:
                        valid.append((vol, sym, op, lp, ref, hi, lo))
                if valid:
                    valid.sort(key=lambda x: x[0], reverse=True)
                    _, sym, op, lp, ref, hi, lo = valid[0]
                    return _attach_tx_derived_metrics({
                        "source": f"期交所即時 {sym}",
                        "open_price": op,
                        "high_price": hi,
                        "low_price": lo,
                        "price": lp,
                        "ref_price": ref,
                        "gap_pct": round((op - ref) / ref * 100.0, 3)
                    })
        except Exception as e:
            print(f"⚠️ 期交所即時報價第 {attempt + 1} 次嘗試異常：{e}")
        time.sleep(1.0)

    basis = 0.0
    if os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                basis = float(json.load(f).get("market_summary", {}).get("tx_basis", 0.0) or 0.0)
        except Exception:
            basis = 0.0

    if twse_t00_quote and twse_t00_quote.get("price", 0) > 1000:
        return _attach_tx_derived_metrics({
            "source": "證交所即時加權+基差",
            "open_price": round(twse_t00_quote["open_price"] + basis, 1),
            "high_price": round(twse_t00_quote.get("high_price", twse_t00_quote["price"]) + basis, 1),
            "low_price": round(twse_t00_quote.get("low_price", twse_t00_quote["price"]) + basis, 1),
            "price": round(twse_t00_quote["price"] + basis, 1),
            "ref_price": round(twse_t00_quote["prev_close"] + basis, 1),
            "gap_pct": twse_t00_quote["gap_pct"]
        })

    twii = fetch_yahoo_intraday_quote("^TWII", expected_tw_date=expected_tw_date, is_index=True)
    if twii:
        return _attach_tx_derived_metrics({
            "source": "加權^TWII+基差估算",
            "open_price": round(twii["open_price"] + basis, 1),
            "high_price": round(twii.get("high_price", twii["price"]) + basis, 1),
            "low_price": round(twii.get("low_price", twii["price"]) + basis, 1),
            "price": round(twii["price"] + basis, 1),
            "ref_price": round(twii["prev_close"] + basis, 1),
            "gap_pct": twii["gap_pct"]
        })
    return None


def get_latest_day_vol_and_bias_metrics(today_str):
    """回傳截至前一交易日確立之 (atr3, park5, prev_tx_date, prev_bias20)，零未來函數"""
    atr3 = 350.0
    park5 = None
    prev_tx_date = ""
    prev_bias20 = None

    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            m_df = pd.read_parquet(TX_1M_CACHE_PATH)
            if not m_df.empty and {"date", "time", "max", "min", "close"}.issubset(set(m_df.columns)):
                m_df["date"] = m_df["date"].astype(str).str.slice(0, 10)
                m_df["t5"] = m_df["time"].astype(str).str.slice(0, 5)
                day_m = m_df[(m_df["date"] < today_str) & (m_df["t5"] >= "08:45") & (m_df["t5"] <= "13:45")].sort_values(["date", "t5"])
                if not day_m.empty:
                    daily_ohlc = day_m.groupby("date", as_index=False).agg(
                        d_high=("max", "max"), d_low=("min", "min"), d_close=("close", "last")
                    ).sort_values("date").reset_index(drop=True)
                    daily_ohlc["rng"] = daily_ohlc["d_high"] - daily_ohlc["d_low"]
                    prev_tx_date = str(daily_ohlc.iloc[-1]["date"])
                    if len(daily_ohlc) >= 10:
                        ma20_s = daily_ohlc["d_close"].rolling(20, min_periods=10).mean()
                        m20_last = float(ma20_s.iloc[-1])
                        if m20_last > 0:
                            prev_bias20 = round((float(daily_ohlc.iloc[-1]["d_close"]) - m20_last) / m20_last * 100.0, 2)
                    if len(daily_ohlc) >= 1:
                        atr3 = round(float(daily_ohlc["rng"].tail(3).mean()), 1)
                    if calc_parkinson_range_pts is not None and len(daily_ohlc) >= 5:
                        park5 = calc_parkinson_range_pts(
                            daily_ohlc["d_high"].to_numpy(dtype=float),
                            daily_ohlc["d_low"].to_numpy(dtype=float),
                            daily_ohlc["d_close"].to_numpy(dtype=float),
                            window=5
                        )
        except Exception as e:
            print(f"⚠️ 讀取 {TX_1M_CACHE_PATH} 計算波動指標失敗：{e}")

    if not prev_tx_date and os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                td = str(json.load(f).get("trade_date", "")).strip()
            if td and td < today_str:
                prev_tx_date = td
        except Exception:
            pass

    if atr3 == 350.0 and os.path.exists(INTRADAY_FEAT_PATH):
        try:
            fdf = pd.read_parquet(INTRADAY_FEAT_PATH).sort_values("date")
            if not fdf.empty and "prev_atr3_pts" in fdf.columns:
                atr3 = round(float(fdf.iloc[-1]["prev_atr3_pts"]), 1)
        except Exception:
            pass

    if park5 is None or park5 <= 0:
        park5 = atr3
    return atr3, round(float(park5), 1), prev_tx_date, prev_bias20


def get_latest_day_vol_metrics(today_str):
    atr3, park5, _, _ = get_latest_day_vol_and_bias_metrics(today_str)
    return atr3, park5


def _fetch_finmind_prev_day_breadth_fallback(target_date):
    """當本地 weight_breadth_5y.parquet 尚未更新至前一交易日時，自動向 FinMind 補抓 17 大電金權值收盤廣度與外資電金差"""
    if not target_date:
        return None
    try:
        p_params = {"dataset": "TaiwanStockPrice", "start_date": target_date, "end_date": target_date}
        i_params = {"dataset": "TaiwanStockInstitutionalInvestorsBuySell", "start_date": target_date, "end_date": target_date}
        if FINMIND_TOKEN:
            p_params["token"] = FINMIND_TOKEN
            i_params["token"] = FINMIND_TOKEN

        rp = requests.get(FINMIND_URL, params=p_params, timeout=12).json()
        ri = requests.get(FINMIND_URL, params=i_params, timeout=12).json()
        if rp.get("msg") != "success" or not rp.get("data"):
            return None

        tech_set = set(FALLBACK_TECH_12)
        fin_set = set(FALLBACK_FIN_5)
        p_map = {}
        for row in rp["data"]:
            cid = str(row.get("stock_id", "")).strip()
            if cid in tech_set or cid in fin_set:
                op = sfloat(row.get("open"))
                cl = sfloat(row.get("close"))
                sp = sfloat(row.get("spread"))
                if op > 0 and cl > 0:
                    p_map[cid] = {"op": op, "cl": cl, "sp": sp}

        t_found = [p_map[c] for c in FALLBACK_TECH_12 if c in p_map]
        if len(t_found) < 8 or ri.get("msg") != "success":
            return None

        tech_bk_ratio = sum(1 for x in t_found if x["cl"] < x["op"]) / float(len(t_found))
        tech_up_ratio = sum(1 for x in t_found if x["sp"] > 0) / float(len(t_found))

        tech_f_ntd = 0.0
        fin_f_ntd = 0.0
        for row in (ri.get("data") or []):
            cid = str(row.get("stock_id", "")).strip()
            if cid not in p_map:
                continue
            nm = str(row.get("name", "")).strip()
            if nm not in ("Foreign_Investor", "Foreign_Dealer_Self"):
                continue
            net_shares = sfloat(row.get("buy")) - sfloat(row.get("sell"))
            net_ntd = net_shares * p_map[cid]["cl"]
            if cid in tech_set:
                tech_f_ntd += net_ntd
            elif cid in fin_set:
                fin_f_ntd += net_ntd

        return {
            "ref_date": target_date,
            "source": "FinMind即時補算",
            "tech_drain_spread": round(tech_bk_ratio - tech_up_ratio, 3),
            "elec_fin_foreign_yi": round((tech_f_ntd - fin_f_ntd) / 1e8, 1),
        }
    except Exception as e:
        print(f"⚠️ FinMind 跨日電金廣度備援計算異常：{e}")
        return None


def resolve_i2b_v2_track2_chip(today_str, prev_tx_date="", prev_bias20=None):
    """
    取得截至今日開盤前最新一個交易日 (< today_str) 之軌二跨日電子失血乾柴狀態：
      - 優先讀取本地 data/weight_breadth_5y.parquet
      - 若本地快取落後超過 1 個交易日，自動觸發 FinMind 單日批次補算，確保 09:15 雷達零漏接
    """
    chip_info = None
    if os.path.exists(BREADTH_FEAT_CACHE):
        try:
            bdf = pd.read_parquet(BREADTH_FEAT_CACHE)
            if not bdf.empty and "date" in bdf.columns:
                bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
                sub = bdf[bdf["date"] < today_str].sort_values("date")
                if not sub.empty:
                    last_row = sub.iloc[-1]
                    b_date = str(last_row["date"])
                    gap_days = (datetime.strptime(today_str, "%Y-%m-%d") - datetime.strptime(b_date, "%Y-%m-%d")).days
                    if (not prev_tx_date and gap_days <= 5) or (b_date >= prev_tx_date):
                        if pd.notna(last_row.get("tech_bk_ratio")) and pd.notna(last_row.get("tech_up_ratio")) and pd.notna(last_row.get("elec_fin_foreign_yi")):
                            chip_info = {
                                "ref_date": b_date,
                                "source": "本地廣度庫",
                                "tech_drain_spread": round(float(last_row["tech_bk_ratio"]) - float(last_row["tech_up_ratio"]), 3),
                                "elec_fin_foreign_yi": round(float(last_row["elec_fin_foreign_yi"]), 1),
                            }
        except Exception as e:
            print(f"⚠️ 讀取 {BREADTH_FEAT_CACHE} 警告：{e}")

    if chip_info is None and prev_tx_date:
        chip_info = _fetch_finmind_prev_day_breadth_fallback(prev_tx_date)

    if chip_info is None:
        return {
            "ready": False, "armed": False, "ref_date": prev_tx_date,
            "drain": None, "ef_yi": None, "bias20": prev_bias20,
            "fail_brief": "昨廣度資料未就緒",
            "compact_line": "⚪未上膛 (昨電金廣度未就緒，僅監控軌一)",
        }

    drain = chip_info["tech_drain_spread"]
    ef_yi = chip_info["elec_fin_foreign_yi"]
    d_ok = drain >= I2B_T2_DRAIN_MIN
    e_ok = ef_yi <= I2B_T2_ELEC_FIN_YI_MAX
    b_ok = True if prev_bias20 is None else (prev_bias20 < I2B_T2_BIAS20_MAX)
    armed = bool(d_ok and e_ok and b_ok)

    fails = []
    if not d_ok:
        fails.append(f"破位差{drain:+.2f}<0.25")
    if not e_ok:
        fails.append(f"外資電金{ef_yi:+.0f}億>-15億")
    if not b_ok and prev_bias20 is not None:
        fails.append(f"月乖離{prev_bias20:+.1f}%≥2.5%")

    b_txt = f" / 乖離{prev_bias20:+.1f}%{'✅' if b_ok else '❌'}" if prev_bias20 is not None else ""
    badge = "🔥<b>已上膛</b>" if armed else "⚪未上膛"

    return {
        "ready": True,
        "armed": armed,
        "ref_date": chip_info["ref_date"],
        "drain": drain,
        "ef_yi": ef_yi,
        "bias20": prev_bias20,
        "fail_brief": "、".join(fails) if fails else "",
        "compact_line": (
            f"{badge} (昨{chip_info['ref_date']} 破位差{drain:+.2f}{'✅' if d_ok else '❌'} / "
            f"外資電金{ef_yi:+.0f}億{'✅' if e_ok else '❌'}{b_txt})"
        ),
    }


def fetch_core_10_live_snapshot(expected_tw_date=None):
    mis_map = fetch_twse_mis_batch(CORE_10_CODES, expected_tw_date=expected_tw_date, include_otc=False, include_taiex=True)
    t00_quote = mis_map.get("t00")
    quotes = {c: mis_map[c] for c in CORE_10_CODES if c in mis_map}
    source_tag = "證交所即時MIS"

    missing = [c for c in CORE_10_CODES if c not in quotes]
    if missing:
        with ThreadPoolExecutor(max_workers=5) as ex:
            futs = {ex.submit(fetch_yahoo_intraday_quote, c, expected_tw_date, False): c for c in missing}
            for fut in as_completed(futs):
                c = futs[fut]
                try:
                    q = fut.result()
                    if q:
                        quotes[c] = q
                except Exception:
                    pass
        if len(mis_map) == 0:
            source_tag = "Yahoo Finance"
        else:
            source_tag = "證交所MIS+Yahoo補齊"

    if TSMC_CODE not in quotes or len(quotes) < 8:
        print(f"⚠️ 10大權值即時報價不足（僅取得 {len(quotes)}/10 檔，MIS={len(mis_map)}，日期校驗={expected_tw_date}）")
        return None, t00_quote

    tsmc_ret = quotes[TSMC_CODE]["ret_open_pct"]
    tech_items = [quotes[c] for c in TECH_EX_TSMC if c in quotes]
    all_items = list(quotes.values())
    if not tech_items:
        return None, t00_quote

    tech_ret = round(sum(x["ret_open_pct"] for x in tech_items) / len(tech_items), 3)
    tech_bk_cnt = sum(1 for x in tech_items if x["price"] < x["open_price"])
    tech_bk_ratio = round(tech_bk_cnt / len(tech_items), 3)

    core_bk_cnt = sum(1 for x in all_items if x["price"] < x["open_price"])
    core_bk_ratio = round(core_bk_cnt / len(all_items), 3)

    return {
        "source": source_tag,
        "n_valid": len(all_items),
        "tsmc_ret": tsmc_ret,
        "tech_ret": tech_ret,
        "tech_bk_cnt": tech_bk_cnt,
        "tech_total": len(tech_items),
        "tech_bk_ratio": tech_bk_ratio,
        "core_bk_cnt": core_bk_cnt,
        "core_bk_ratio": core_bk_ratio,
    }, t00_quote


def fetch_live_bundle_with_retry(expected_date, retries=2, sleep_sec=30):
    for idx in range(retries + 1):
        snap, t00_q = fetch_core_10_live_snapshot(expected_tw_date=expected_date)
        tx_q = fetch_taifex_live_tx(expected_tw_date=expected_date, twse_t00_quote=t00_q)
        if snap is not None and tx_q is not None:
            return snap, tx_q
        if idx < retries:
            print(f"⏳ 第 {idx + 1} 次尚未取得完整當日即時報價，等待 {sleep_sec} 秒後重試...")
            time.sleep(sleep_sec)
    return None, None


def summarize_0915_tendency_1liner(tx_q, snap, wd=None, t2_hit=False):
    r15 = float(tx_q.get("ret_open_pct", 0.0))
    gap = float(tx_q.get("gap_pct", 0.0))
    tsmc_r = float(snap.get("tsmc_ret", 0.0))
    tech_bk = float(snap.get("tech_bk_ratio", 0.5))

    if gap >= 0.15 and tsmc_r <= 0.0 and tech_bk >= 0.65:
        base = "🟢開高翻黑壓盤日(歷史黑K約81%)"
    elif t2_hit:
        base = "🩸跨日失血補跌日(空方勝率約65%)"
    elif r15 <= -0.30 and tsmc_r <= 0.0 and tech_bk >= 0.65:
        base = "🟢強空共振破線日(歷史黑K約86%)"
    elif r15 >= 0.30 and tsmc_r > 0.0 and tech_bk <= 0.20:
        base = "⚠️急拉防追高(追多續漲率僅約33%)"
    else:
        base = f"⚪早盤中性拉鋸(較開盤{r15:+.2f}%)"

    if wd == 1:
        base += "｜🖤週二空方順風"
    elif wd == 2:
        base += "｜⚠️週三結算防拉尾盤"
    return base


def summarize_0930_tendency_1liner(tx_q, snap):
    r30 = float(tx_q.get("ret_open_pct", 0.0))
    pos30 = float(tx_q.get("day_pos", 0.5))
    tech_r = float(snap.get("tech_ret", 0.0))
    core_bk = float(snap.get("core_bk_ratio", 0.5))

    if tech_r >= 0.50 and core_bk <= 0.20:
        return "🔴強電子真擴散推升日(歷史紅K約73%)"
    if r30 <= -0.40 and pos30 <= 0.30 and core_bk >= 0.70:
        return "🟢空方極弱壓盤日(歷史黑K約87%)"
    if r30 >= 0.40 and pos30 >= 0.70 and core_bk <= 0.30:
        return "🟡偏多高檔鈍化(逢回不追高)"
    return f"⚪盤中區間震盪(較開盤{r30:+.2f}%)"


def build_i2b_0915_block(today_str, expected_date):
    """
    09:15 台指期 I2b v2.0 雙軌雷達（策略標題下第一行直接給操作結論，細節置於下方）
    """
    snap, tx_q = fetch_live_bundle_with_retry(expected_date, retries=2, sleep_sec=30)
    if snap is None or tx_q is None:
        return None, None, None, None, False, False

    try:
        wd = datetime.strptime(today_str, "%Y-%m-%d").weekday()
    except Exception:
        wd = (datetime.utcnow() + timedelta(hours=8)).weekday()
    wd_name = WEEKDAY_ZH.get(wd, "")
    is_wed_skip = (wd == 2)

    eq_ntd, t1_risk_pct, t2_risk_pct, _ = load_live_registry_risk()
    atr3, park5, prev_tx_date, prev_bias20 = get_latest_day_vol_and_bias_metrics(today_str)
    t2_chip = resolve_i2b_v2_track2_chip(today_str, prev_tx_date=prev_tx_date, prev_bias20=prev_bias20)

    sl_pts = round(float(np.clip(park5 * 0.55, 70.0, 900.0)), 0)
    tp_pts = round(sl_pts * 1.5, 0)

    gap_v = float(tx_q["gap_pct"])
    tsmc_v = float(snap["tsmc_ret"])
    tbk_v = float(snap["tech_bk_ratio"])
    tbk_cnt = int(snap["tech_bk_cnt"])
    tbk_tot = int(snap["tech_total"])

    # 軌一：原版盤中背離 (AA 1.0%)
    t1_gap_ok = gap_v >= 0.15
    t1_tsmc_ok = tsmc_v <= 0.0
    t1_tech_ok = tbk_v >= 0.65
    hit_t1 = t1_gap_ok and t1_tsmc_ok and t1_tech_ok

    # 軌二：F4 跨日電子失血 × 今早電子翻黑 >= 50% (A 0.75%)
    t2_gap_ok = gap_v > -0.35
    t2_tech_ok = tbk_v >= 0.50
    hit_t2 = bool(t2_chip["armed"]) and t2_gap_ok and t2_tech_ok

    triggered_any = hit_t1 or hit_t2
    use_risk_pct = t1_risk_pct if hit_t1 else (t2_risk_pct if hit_t2 else t1_risk_pct)
    budget_ntd = int(eq_ntd * use_risk_pct)
    tmf_lots = max(1, min(MAX_TMF_LOTS, int(budget_ntd // (sl_pts * TMF_POINT_VALUE))))
    actual_risk_ntd = int(sl_pts * TMF_POINT_VALUE * tmf_lots)

    tx_p = tx_q["price"]
    sl_price = round(tx_p + sl_pts)
    tp_price = round(tx_p - tp_pts)
    tend_txt = summarize_0915_tendency_1liner(tx_q, snap, wd=wd, t2_hit=(hit_t2 and not is_wed_skip))

    t1_chk_line = (
        f"├ 軌一檢核(AA)：跳空 <b>{gap_v:+.2f}%</b>{'✅' if t1_gap_ok else '❌'}(≥+0.15%) ｜ "
        f"台積 <b>{tsmc_v:+.2f}%</b>{'✅' if t1_tsmc_ok else '❌'}(≤0%) ｜ "
        f"電子黑K <b>{tbk_cnt}/{tbk_tot}({tbk_v*100:.0f}%)</b>{'✅' if t1_tech_ok else '❌'}(≥65%)"
    )
    if t2_chip["armed"]:
        t2_chk_line = (
            f"├ 軌二檢核(A)：{t2_chip['compact_line']} ➔ "
            f"今跳空{'✅' if t2_gap_ok else '❌'}(>-0.35%) / 電子黑K{'✅' if t2_tech_ok else '❌'}(≥50%)"
        )
    else:
        t2_chk_line = f"├ 軌二檢核(A)：{t2_chip['compact_line']}"

    header = "⚡ <b>【09:15 台指期自動策略｜I2b v2.0 雙軌空】</b>"

    if is_wed_skip:
        sub_note = "雖達條件但逢週三結算強制休兵" if triggered_any else "逢週三週選結算例行休兵"
        lines = [
            header,
            f"👉 <b>結論：🛑 今日空手 0 口（{sub_note}）</b>",
            t1_chk_line,
            t2_chk_line,
            f"└ 現價 <b>{tx_p:,.0f}</b> ({tx_q['source']})｜P5={park5:.0f}點｜{tend_txt}",
        ]
    elif triggered_any:
        if hit_t1 and hit_t2:
            mode_tag = f"🔥雙軌共振（合併單筆・AA級 {use_risk_pct*100:.1f}%）"
        elif hit_t1:
            mode_tag = f"軌一：開高台積翻黑（AA級 {use_risk_pct*100:.1f}%）"
        else:
            mode_tag = f"🩸軌二：跨日電子失血×早盤翻黑（A級 {use_risk_pct*100:.2f}%）"

        lines = [
            header,
            f"👉 <b>結論：🚨 09:16 立即放空微台 {tmf_lots} 口＠{tx_p:,.0f}（停損 {sl_price:,} / 停利 {tp_price:,} / 13:30平）</b>",
            f"├ 觸發軌道：{mode_tag}｜風控 +{sl_pts:.0f}點 / -{tp_pts:.0f}點(1.5R)｜實險 {actual_risk_ntd:,}元",
            t1_chk_line,
            t2_chk_line,
            f"└ 報價 {tx_q['source']}｜P5={park5:.0f}點｜{tend_txt}",
        ]
    else:
        t1_fails = []
        if not t1_gap_ok:
            t1_fails.append(f"台指未開高({gap_v:+.2f}%)")
        if not t1_tsmc_ok:
            t1_fails.append(f"台積未翻黑({tsmc_v:+.2f}%)")
        if not t1_tech_ok:
            t1_fails.append(f"電子翻黑不足({tbk_cnt}/{tbk_tot})")

        if t2_chip["armed"]:
            t2_fails = []
            if not t2_gap_ok:
                t2_fails.append(f"開低過深({gap_v:+.2f}%)")
            if not t2_tech_ok:
                t2_fails.append(f"電子翻黑未過半({tbk_cnt}/{tbk_tot})")
            short_why = f"軌一缺{'、'.join(t1_fails)}；軌二缺{'、'.join(t2_fails)}"
        else:
            t2_brief = f"({t2_chip['fail_brief']})" if t2_chip.get("fail_brief") else ""
            short_why = f"軌一缺{'、'.join(t1_fails)}；軌二昨未上膛{t2_brief}"

        lines = [
            header,
            f"👉 <b>結論：🛑 今日空手免動作</b>（{short_why}）",
            t1_chk_line,
            t2_chk_line,
            f"└ 現價 <b>{tx_p:,.0f}</b> ({tx_q['source']})｜P5={park5:.0f}點｜{tend_txt}",
        ]

    return lines, tx_q, snap, wd, True, (hit_t2 and not is_wed_skip)


def _extract_s1_reason_tags(s_item):
    tags = []
    if s_item.get("smf"):
        tags.append("主力倒")
    if s_item.get("sm"):
        tags.append("融資增")
    if s_item.get("sit"):
        tags.append("投信賣")
    if s_item.get("sd"):
        tags.append("分點散")
    if s_item.get("sdt"):
        tags.append("當沖熱")
    if s_item.get("_is_surge_weak"):
        tags.append(f"昨爆量{s_item.get('_vol_ratio', 1.5):.1f}x")
    return ("[" + "/".join(tags[:3]) + "]") if tags else ""


def build_s2_0915_vwap_short_block(data, expected_date, hot_sectors=None, stock_secs_map=None):
    """
    手動個股空 ②｜S2 隔日沖爆量破 VWAP 空（策略標題下第一行直接給放空標的與停損停利結論，細節置於下方）
    """
    hot_sectors = hot_sectors or {}
    stock_secs_map = stock_secs_map or {}
    header = "💣 <b>【09:15 手動個股空 ②｜S2 隔日沖破均價線空】</b>"

    v7_stocks = data.get("v7_stocks", [])
    quotes_map = data.get("all_quotes", {})
    v7_map = {str(s.get("c", "")).strip(): s for s in v7_stocks}

    cand_pool = {}
    all_codes = set(list(quotes_map.keys()) + list(v7_map.keys()))
    for raw_c in all_codes:
        c = str(raw_c).strip()
        if len(c) != 4 or (not c.isdigit()) or c.startswith(("00", "28", "58", "60")):
            continue
        v7_item = v7_map.get(c, {})
        if v7_item.get("news_risk"):
            continue
        q_item = quotes_map.get(c, {})
        prev_c = float(v7_item.get("p") or q_item.get("p") or 0)
        prev_chg = float(v7_item.get("chg") if v7_item.get("chg") is not None else (q_item.get("chg") or 0))
        prev_vol = float(v7_item.get("v") or q_item.get("v") or 0)
        name = str(v7_item.get("n") or q_item.get("n") or c)

        if prev_c >= 15.0 and prev_chg >= 5.5 and prev_vol > 0 and (prev_c * prev_vol >= 80_000):
            cand_pool[c] = {"c": c, "n": name, "prev_c": prev_c, "prev_chg": prev_chg, "prev_vol": prev_vol, "v7": v7_item}

    if not cand_pool:
        return [
            "━━━━━━━━━━━━━━━━━━",
            header,
            "👉 <b>結論：🛑 今日空手免動作</b>（昨日無漲 ≥5.5% 且成交 ≥8千萬之隔日沖母體）"
        ]

    manual_cutoff = "09:15" if is_manual_test_mode() else None
    mis_map = {} if manual_cutoff else fetch_twse_mis_batch(list(cand_pool.keys()), expected_tw_date=expected_date, include_otc=True, include_taiex=False)

    hits = []
    for c, info in cand_pool.items():
        q = mis_map.get(c)
        if q is None:
            q = fetch_yahoo_intraday_quote(c, expected_tw_date=expected_date, cutoff_hhmm=manual_cutoff)
        if not q:
            continue

        gap_pct = float(q["gap_pct"])
        vol_share = float(q["vol_lots"]) / float(info["prev_vol"])
        cur_p = float(q["price"])
        open_p = float(q["open_price"])
        prev_c = float(info["prev_c"])

        if not (1.0 <= gap_pct <= 6.5 and vol_share >= 0.20 and cur_p < open_p):
            continue
        if cur_p <= prev_c * 0.985 or cur_p >= prev_c * 1.090:
            continue

        vwap_val = q.get("vwap")
        hi_p = float(q.get("high_price") or open_p)
        if vwap_val is None:
            yq = fetch_yahoo_intraday_quote(c, expected_tw_date=expected_date, cutoff_hhmm=manual_cutoff)
            if yq and yq.get("vwap"):
                vwap_val = float(yq["vwap"])
                hi_p = max(hi_p, float(yq.get("high_price") or 0))
            else:
                vwap_val = float(q.get("est_vwap") or open_p)

        if cur_p < vwap_val:
            sl_p = round(min(cur_p * 1.045, max(hi_p * 1.008, cur_p * 1.015)), 2)
            sl_pct = round((sl_p - cur_p) / cur_p * 100.0, 1)
            risk_pts = max(sl_p - cur_p, cur_p * 0.015)
            tp_2r = round(max(prev_c * 0.91, cur_p - 2.0 * risk_pts), 2)
            tp_pct = round((cur_p - tp_2r) / cur_p * 100.0, 1)
            hot_sec, hot_ret = match_hot_sector_warning(c, hot_sectors, stock_secs_map, fallback_item=info["v7"])
            hits.append({
                "c": c, "n": info["n"], "prev_chg": info["prev_chg"], "gap": gap_pct,
                "p": cur_p, "chg": q["chg_pct"], "vwap": vwap_val, "vol_share": vol_share,
                "sl_p": sl_p, "sl_pct": sl_pct, "tp_p": tp_2r, "tp_pct": tp_pct,
                "hot_sec": hot_sec, "hot_ret": hot_ret
            })

    hits.sort(key=lambda x: x["vol_share"], reverse=True)
    top_hits = hits[:5]

    if not top_hits:
        return [
            "━━━━━━━━━━━━━━━━━━",
            header,
            f"👉 <b>結論：🛑 今日空手免動作</b>（掃描昨強勢股 {len(cand_pool)} 檔，無開高爆量破VWAP標的）"
        ]

    quick_tags = [f"{h['c']} {h['n']}(現{h['p']:.2f}/損{h['sl_p']:.2f}/利{h['tp_p']:.2f})" for h in top_hits[:3]]
    more_txt = f" 等{len(top_hits)}檔" if len(top_hits) > 3 else ""
    lines = [
        "━━━━━━━━━━━━━━━━━━",
        header,
        f"👉 <b>結論：🚨 可手動放空 {len(top_hits)} 檔 ➔ {'、'.join(quick_tags)}{more_txt}</b>（13:20前補・先確認現沖賣資格）",
    ]
    for idx, h in enumerate(top_hits, 1):
        sec_warn = f" ｜ ⚠️<b>強勢族群({h['hot_sec']}{h['hot_ret']:+.1f}%)防軋空</b>" if h.get("hot_sec") else ""
        lines.append(
            f"{idx}. 💣 <b>{h['c']} {h['n']}</b>｜現價 <b>{h['p']:.2f}</b> ({h['chg']:+.2f}%)｜🛡️損 <b>{h['sl_p']:.2f}</b>(+{h['sl_pct']:.1f}%) / 💰利 <b>{h['tp_p']:.2f}</b>(-{h['tp_pct']:.1f}%)\n"
            f"   └ 理由：昨大漲{h['prev_chg']:+.1f}% ＋ 今開高{h['gap']:+.1f}% 爆昨量<b>{h['vol_share']*100:.0f}%</b> 殺破均價({h['vwap']:.2f}){sec_warn}"
        )
    return lines


def run_intraday_black_k_alert():
    """早盤 09:15 實戰簡潔雷達：每個策略標題下第一行直接寫操作結論，細節附於下方"""
    manual_test = is_manual_test_mode()
    now_tw = wait_until_tw_time(9, 15, 5, max_wait_mins=16)
    today_str = now_tw.strftime("%Y-%m-%d")
    state = load_notify_state()

    if not manual_test:
        in_window = (now_tw.hour == 9 and 10 <= now_tw.minute <= 45)
        if not in_window:
            print(f"⏭️ 目前時間 {now_tw.strftime('%H:%M')} 不在 09:10~09:45 早盤時段，自動安全略過。")
            return
        if state.get("last_intraday_date") == today_str:
            print(f"⏭️ {today_str} 早盤 09:15 雷達已推播過，自動跳過。")
            return

    expected_date = None if manual_test else today_str

    i2b_lines, tx_q, snap, wd, market_open_ok, t2_hit = build_i2b_0915_block(today_str, expected_date)
    if not market_open_ok:
        print(f"⏭️ {today_str} 台股休市或尚未取得當日即時報價，自動略過 09:15 雷達。")
        return

    bk_lines = []
    s2_lines = []
    s1_header = "📉 <b>【09:15 手動個股空 ①｜S1 無量誘多空】</b>"
    if os.path.exists(DATA_PATH):
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        hot_sectors, stock_secs_map = build_hot_sector_context(data)
        v7 = data.get("v7_stocks", [])
        is_complete, comp_ratio = check_chip_data_completeness(v7)
        if not is_complete:
            bk_lines = [
                "━━━━━━━━━━━━━━━━━━",
                s1_header,
                f"👉 <b>結論：🛑 今日暫停點名</b>（昨日分點資料完整度僅 {comp_ratio}%）"
            ]
        else:
            quotes_map = data.get("all_quotes", {})
            watch_list = select_black_k_prime_candidates(v7)[:25]
            watch_codes = [str(s["c"]) for s in watch_list]
            mis_bk_map = fetch_twse_mis_batch(watch_codes, expected_tw_date=expected_date, include_otc=True, include_taiex=False)

            now_curr = datetime.utcnow() + timedelta(hours=8)
            mins_elapsed = max(15, min(270, (now_curr.hour - 9) * 60 + now_curr.minute))
            pace_factor = 4.2 if mins_elapsed <= 20 else (270.0 / mins_elapsed)
            hits = []
            for s in watch_list:
                code = str(s["c"])
                name = str(s["n"])
                prev_vol = float(s.get("v") or quotes_map.get(code, {}).get("v") or 0)
                if prev_vol <= 0:
                    continue
                q = mis_bk_map.get(code) or fetch_yahoo_intraday_quote(code, expected_tw_date=expected_date)
                if not q:
                    continue
                est_vr = round(q["vol_lots"] * pace_factor / prev_vol, 2)
                chg_pct = float(q["chg_pct"])
                if 1.0 <= chg_pct <= 4.5 and est_vr <= 0.75:
                    cur_p = float(q["price"])
                    prev_c = float(q["prev_close"])
                    sl_p = round(min(prev_c * 1.095, cur_p * 1.04), 2)
                    sl_pct = round((sl_p - cur_p) / cur_p * 100.0, 1)
                    tp_p = round(max(prev_c * 0.91, cur_p * 0.97), 2)
                    tp_pct = round((cur_p - tp_p) / cur_p * 100.0, 1)
                    hot_sec, hot_ret = match_hot_sector_warning(code, hot_sectors, stock_secs_map, fallback_item=s)
                    hits.append({
                        "c": code, "n": name, "p": cur_p, "prev_c": prev_c,
                        "chg": chg_pct, "est_vr": est_vr, "bs": s.get("bs", 1),
                        "tag_txt": _extract_s1_reason_tags(s),
                        "sl_p": sl_p, "sl_pct": sl_pct, "tp_p": tp_p, "tp_pct": tp_pct,
                        "hot_sec": hot_sec, "hot_ret": hot_ret
                    })

            if not hits:
                bk_lines = [
                    "━━━━━━━━━━━━━━━━━━",
                    s1_header,
                    "👉 <b>結論：🛑 今日空手免動作</b>（無符合「籌碼惡化＋開高1%~4.5%＋量縮≤0.75x」標的）"
                ]
            else:
                hits.sort(key=lambda x: (1 if x.get("hot_sec") else 0, x["est_vr"]))
                quick_s1 = [f"{h['c']} {h['n']}(現{h['p']:.2f}/損{h['sl_p']:.2f}/利{h['tp_p']:.2f})" for h in hits[:3]]
                more_s1 = f" 等{len(hits)}檔" if len(hits) > 3 else ""
                bk_lines = [
                    "━━━━━━━━━━━━━━━━━━",
                    s1_header,
                    f"👉 <b>結論：🎯 可手動放空 {len(hits)} 檔 ➔ {'、'.join(quick_s1)}{more_s1}</b>（13:25前補）",
                ]
                for idx, h in enumerate(hits, 1):
                    sec_tag = f" ｜ ⚠️<b>強勢族群({h['hot_sec']}{h['hot_ret']:+.1f}%)防軋空</b>" if h.get("hot_sec") else ""
                    bk_lines.append(
                        f"{idx}. 🎯 <b>{h['c']} {h['n']}</b>｜現價 <b>{h['p']:.2f}</b> ({h['chg']:+.2f}%)｜🛡️損 <b>{h['sl_p']:.2f}</b>(+{h['sl_pct']:.1f}%) / 💰利 <b>{h['tp_p']:.2f}</b>(-{h['tp_pct']:.1f}%)\n"
                        f"   └ 理由：昨籌碼惡化{h['bs']}分{h['tag_txt']} ＋ 今開高無量追價(量比 <b>{h['est_vr']:.2f}x</b>){sec_tag}"
                    )

        s2_lines = build_s2_0915_vwap_short_block(data, expected_date, hot_sectors=hot_sectors, stock_secs_map=stock_secs_map)

    full_msg = "\n".join(i2b_lines + bk_lines + s2_lines)
    if send_telegram(full_msg):
        if not manual_test:
            state["last_intraday_date"] = today_str
            save_notify_state(state)


def run_intraday_0930_alert():
    """早盤 09:30 台指日內 I6 雷達（策略標題下第一行直接給操作結論，細節附於下方）"""
    manual_test = is_manual_test_mode()
    now_tw = wait_until_tw_time(9, 30, 5, max_wait_mins=16)
    today_str = now_tw.strftime("%Y-%m-%d")
    state = load_notify_state()

    if not manual_test:
        in_window = (now_tw.hour == 9 and 25 <= now_tw.minute <= 55)
        if not in_window:
            print(f"⏭️ 目前時間 {now_tw.strftime('%H:%M')} 不在 09:25~09:55 時段，自動安全略過 09:30 雷達。")
            return
        if state.get("last_intraday_0930_date") == today_str:
            print(f"⏭️ {today_str} 09:30 I6 雷達已推播過，自動跳過。")
            return

    expected_date = None if manual_test else today_str
    snap, tx_q = fetch_live_bundle_with_retry(expected_date, retries=2, sleep_sec=20)
    if snap is None or tx_q is None:
        print(f"⏭️ {today_str} 台股休市或尚未取得當日即時報價，略過 09:30 雷達。")
        return

    eq_ntd, _, _, i6_risk_pct = load_live_registry_risk()
    atr3, park5 = get_latest_day_vol_metrics(today_str)
    budget_ntd = int(eq_ntd * i6_risk_pct)
    tx_p = tx_q["price"]
    gap_v = float(tx_q["gap_pct"])
    pos30 = float(tx_q.get("day_pos", 0.5))
    core_bk = float(snap["core_bk_ratio"])
    tech_ret = float(snap["tech_ret"])

    i6_sl = round(float(np.clip(park5 * 0.55, 70.0, 900.0)), 0)
    i6_tp = round(i6_sl * 1.5, 0)
    i6_lots = max(1, min(MAX_TMF_LOTS, int(budget_ntd // (i6_sl * TMF_POINT_VALUE))))
    i6_risk = int(i6_sl * TMF_POINT_VALUE * i6_lots)

    gap_ok = (-0.25 < gap_v <= 0.80)
    pos_ok = (pos30 >= 0.65)
    tech_ok = (tech_ret >= 0.35)
    core_ok = (core_bk <= 0.25)
    i6_hit = gap_ok and pos_ok and tech_ok and core_ok

    sl_price = round(tx_p - i6_sl)
    tp_price = round(tx_p + i6_tp)
    tend30 = summarize_0930_tendency_1liner(tx_q, snap)
    header = "⚡ <b>【09:30 台指期自動策略｜I6 強電子擴散多】</b>"
    chk_line = (
        f"├ 條件檢核：跳空 <b>{gap_v:+.2f}%</b>{'✅' if gap_ok else '❌'} ｜ "
        f"位階 <b>{pos30*100:.0f}%</b>{'✅' if pos_ok else '❌'}(≥65%) ｜ "
        f"電子均漲 <b>{tech_ret:+.2f}%</b>{'✅' if tech_ok else '❌'}(≥+0.35%) ｜ "
        f"電金黑K <b>{snap['core_bk_cnt']}/{snap['n_valid']}</b>{'✅' if core_ok else '❌'}(≤25%)"
    )

    if i6_hit:
        lines = [
            header,
            f"👉 <b>結論：🚨 09:31 立即做多微台 {i6_lots} 口＠{tx_p:,.0f}（停損 {sl_price:,} / 停利 {tp_price:,} / 13:30平）</b>",
            f"├ 風控規格：A級 {i6_risk_pct*100:.2f}%（實險 {i6_risk:,}元）｜-{i6_sl:.0f}點(0.55×P5) / +{i6_tp:.0f}點(1.5R)",
            chk_line,
            f"└ 報價 {tx_q['source']}｜P5={park5:.0f}點｜{tend30}",
        ]
    else:
        fails = []
        if not gap_ok:
            fails.append(f"跳空超界({gap_v:+.2f}%)")
        if not pos_ok:
            fails.append(f"位階不足({pos30*100:.0f}%<65%)")
        if not tech_ok:
            fails.append(f"電子均漲不足({tech_ret:+.2f}%<+0.35%)")
        if not core_ok:
            fails.append(f"電金翻黑過多({core_bk*100:.0f}%>25%)")
        lines = [
            header,
            f"👉 <b>結論：🛑 今日空手免動作</b>（未過：{'、'.join(fails)}）",
            chk_line,
            f"└ 現價 <b>{tx_p:,.0f}</b> ({tx_q['source']})｜P5={park5:.0f}點｜{tend30}",
        ]

    if send_telegram("\n".join(lines)):
        if not manual_test:
            state["last_intraday_0930_date"] = today_str
            save_notify_state(state)


def build_active_etf_midcap_night_block(v7_stocks, quotes_map):
    if compute_active_consensus_signals is None or (not os.path.exists(ACTIVE_HIST_PATH)):
        return []
    try:
        hist_df = pd.read_parquet(ACTIVE_HIST_PATH)
        if hist_df.empty:
            return []
        agg_sig, full_df = compute_active_consensus_signals(hist_df)
        if agg_sig.empty:
            return []

        latest_d = str(full_df["date"].max())
        sub = agg_sig[(agg_sig["date"] == latest_d) & (agg_sig["buy_consensus"] >= 2)].copy()
        if sub.empty:
            return []

        v7_map = {str(s.get("c", "")).strip(): s for s in (v7_stocks or [])}
        sub = sub[~sub["code"].apply(is_excluded)].sort_values(
            ["buy_consensus", "new_cnt", "avg_weight"], ascending=[False, False, False]
        )

        picks_lines = []
        top_names = []
        for _, r in sub.iterrows():
            c = str(r["code"]).strip()
            v7 = v7_map.get(c, {})
            if int(v7.get("bs", 0) or 0) >= 2:
                continue
            nm = str(v7.get("n") or (quotes_map or {}).get(c, {}).get("n") or "")
            d1_txt = f"｜分點 {float(v7['d1']):+.1f}%" if "d1" in v7 else ""
            top_names.append(f"{c} {nm}({int(r['buy_consensus'])}檔)")
            picks_lines.append(
                f"• 🔥 <b>{c} {nm}</b>：<b>{int(r['buy_consensus'])}檔主動ETF共識買進</b> (新進{int(r['new_cnt'])}/大加碼{int(r['add_cnt'])})｜均權重 {r['avg_weight']:.2f}%{d1_txt}\n"
                f"  └ 認養：{r['etf_list']}"
            )
            if len(picks_lines) >= 6:
                break

        if not picks_lines:
            return []
        return [
            "──────────────────",
            f"🏦 <b>【晚間研究 ③｜12大主動式ETF共識建倉多方榜】</b>（{latest_d}）",
            f"👉 <b>結論：🔥 多家投信主動ETF同步建倉 {len(picks_lines)} 檔 ➔ {'、'.join(top_names[:3])}</b>（供基本面做多研究，非放空）",
            *picks_lines
        ]
    except Exception as e:
        print(f"⚠️ 讀取主動式ETF晚間雷達略過：{e}")
        return []


def get_finmind_today_market_and_ohlc():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_str = (now_tw - timedelta(days=10)).strftime("%Y-%m-%d")
    end_str = now_tw.strftime("%Y-%m-%d")

    params_cal = {"dataset": "TaiwanStockPrice", "data_id": "2330", "start_date": start_str, "end_date": end_str}
    if FINMIND_TOKEN:
        params_cal["token"] = FINMIND_TOKEN

    latest_date = ""
    try:
        r_cal = requests.get(FINMIND_URL, params=params_cal, timeout=20).json()
        if r_cal.get("msg") == "success" and r_cal.get("data"):
            latest_date = sorted(list(set(x["date"] for x in r_cal["data"])))[-1]
    except Exception:
        pass

    if not latest_date:
        return "", {}, {}

    params_all = {"dataset": "TaiwanStockPrice", "start_date": latest_date, "end_date": latest_date}
    if FINMIND_TOKEN:
        params_all["token"] = FINMIND_TOKEN

    prices = {}
    mkt_tot = 0
    mkt_bk = 0
    try:
        r_all = requests.get(FINMIND_URL, params=params_all, timeout=30).json()
        if r_all.get("msg") == "success" and r_all.get("data"):
            for row in r_all["data"]:
                c = str(row.get("stock_id", "")).strip()
                op = float(row.get("open", 0) or 0)
                cp = float(row.get("close", 0) or 0)
                sp = float(row.get("spread", 0) or 0)
                prev_c = cp - sp
                chg_pct = round(sp / prev_c * 100, 2) if prev_c > 0 else 0.0
                if cp > 0:
                    prices[c] = {"o": op, "c": cp, "chg": chg_pct}
                    if len(c) == 4 and not c.startswith("00") and op > 0:
                        mkt_tot += 1
                        if cp < op:
                            mkt_bk += 1
    except Exception:
        pass

    mkt_bk_rate = round(mkt_bk / mkt_tot * 100, 1) if mkt_tot > 0 else 50.0

    taiex_chg = None
    tpex_chg = None
    if os.path.exists(DATA_PATH):
        try:
            with open(DATA_PATH, "r", encoding="utf-8") as f:
                d_json = json.load(f)
            if str(d_json.get("trade_date", "")) == latest_date:
                ms = d_json.get("market_summary", {})
                if ms.get("twse_chg") is not None:
                    taiex_chg = float(ms["twse_chg"])
                if ms.get("tpex_chg") is not None:
                    tpex_chg = float(ms["tpex_chg"])
        except Exception:
            pass

    idx_info = {
        "taiex_chg": taiex_chg if taiex_chg is not None else 0.0,
        "tpex_chg": tpex_chg if tpex_chg is not None else 0.0,
        "mkt_bk_rate": mkt_bk_rate
    }
    return latest_date, prices, idx_info


def format_sniper_block(sniper_list, vetoed_list=None, hot_sectors=None, stock_secs_map=None):
    if not sniper_list and not vetoed_list:
        return []
    hot_sectors = hot_sectors or {}
    stock_secs_map = stock_secs_map or {}
    header = "🎯 <b>【晚間選股 ②｜事件狙擊波段空雷達】</b>"
    if not sniper_list:
        return [
            "──────────────────",
            header,
            f"👉 <b>結論：🛑 無通過防軋空檢核標的</b>（V7濾網已自動攔截 {len(vetoed_list or [])} 檔主力鎖碼股）"
        ]

    top_sn = [f"{it['c']} {it['n']}" for it in sniper_list[:3]]
    block = [
        "──────────────────",
        header,
        f"👉 <b>結論：🚨 高檔主力倒貨波段空候選 {len(sniper_list)} 檔 ➔ {'、'.join(top_sn)}</b>（手動評估融券/股期，停損設+4%）"
    ]
    if vetoed_list:
        block.append(f"🛡️ 已自動攔截 {len(vetoed_list)} 檔主力鎖碼/投信認養股防軋空：{', '.join(vetoed_list[:5])}")
    for idx, item in enumerate(sniper_list[:10], 1):
        h_tag = item.get("hold_tag", "3日波段空")
        strat_name = item.get("strategy", "高檔爆量長影主力倒貨空")
        p_now = sfloat(item.get("p", 0))
        sl_ref = round(p_now * 1.04, 2) if p_now > 0 else 0
        mc_val = int(round(sfloat(item.get("margin_chg", 0))))
        mc_str = f"｜資增 <b>{mc_val:+,}張</b>" if mc_val != 0 else ""
        hot_sec, hot_ret = match_hot_sector_warning(item.get("c", ""), hot_sectors, stock_secs_map, fallback_item=item)
        sec_warn = f"｜⚠️強勢族群({hot_sec} {hot_ret:+.1f}%)防軋空" if hot_sec else ""
        block.append(
            f"{idx}. 🚨 <b>{item['c']} {item['n']}</b>｜昨收 {item['p']} ({item['chg']:+.2f}%)｜🛡️停損參考 {sl_ref} (+4%)【{h_tag}】\n"
            f"   └ 理由：{strat_name}｜月乖離 +{item['bias_ma20']:.1f}%｜量比 {item['vr5']:.2f}x｜外資 {item['foreign_lots']:,}張{mc_str}{sec_warn}"
        )
    return block


def run_night_picks():
    if not os.path.exists(DATA_PATH):
        print("⚠️ 找不到 market_dashboard_data.json，無法產生推播名單。")
        return
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    chip_date = str(data.get("v7_trade_date", data.get("trade_date", ""))).strip()
    v7 = data.get("v7_stocks", [])
    quotes_map = data.get("all_quotes", {})
    hot_sectors, stock_secs_map = build_hot_sector_context(data)
    sniper_list, vetoed_snipers = filter_sniper_with_v7_veto(data.get("event_sniper_picks", []), v7)
    active_etf_lines = build_active_etf_midcap_night_block(v7, quotes_map)
    s1_night_header = f"🌙 <b>【晚間選股 ①｜S1 明日打黑K觀察母體】</b>（<code>{chip_date}</code>）"

    is_complete, comp_ratio = check_chip_data_completeness(v7)
    if not is_complete:
        warn_lines = [
            s1_night_header,
            f"👉 <b>結論：⚠️ 分點資料尚未補齊（覆蓋率 {comp_ratio}%），今晚暫停產出打黑K名單</b>",
            *format_sniper_block(sniper_list, vetoed_snipers, hot_sectors=hot_sectors, stock_secs_map=stock_secs_map),
            *active_etf_lines
        ]
        send_telegram("\n".join(warn_lines))
        return

    prime_list = select_black_k_prime_candidates(v7)[:30]

    history = {}
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except Exception:
            history = {}

    history[chip_date] = [{"c": s["c"], "n": s["n"], "bs": s["bs"], "prev_c": s["p"]} for s in prime_list]
    for old_k in sorted(history.keys())[:-30]:
        history.pop(old_k, None)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    state = load_notify_state()
    curr_sig = make_list_signature(chip_date, prime_list, sniper_list)

    if (
        event_name != "workflow_dispatch"
        and state.get("last_night_chip_date") == chip_date
        and state.get("last_night_signature") == curr_sig
    ):
        print(f"⏭️ 籌碼基準日 {chip_date} 已推播過相同名單，本次自動跳過。")
        return

    sniper_lines = format_sniper_block(sniper_list, vetoed_snipers, hot_sectors=hot_sectors, stock_secs_map=stock_secs_map)

    if not prime_list:
        msg_lines = [
            s1_night_header,
            "👉 <b>結論：🟢 今日無高檔籌碼惡化股，明早 09:15 S1 無量空休兵</b>",
            *sniper_lines,
            *active_etf_lines
        ]
        if send_telegram("\n".join(msg_lines)):
            state["last_night_chip_date"] = chip_date
            state["last_night_signature"] = curr_sig
            save_notify_state(state)
        return

    surge_items = [s for s in prime_list if s.get("_is_surge_weak")]
    non_surge_items = [s for s in prime_list if not s.get("_is_surge_weak")]
    display_list = surge_items if len(surge_items) >= 10 else (surge_items + non_surge_items[:10 - len(surge_items)])
    hidden_cnt = len(prime_list) - len(display_list)
    hidden_note = f"（精選顯示 {len(display_list)} 檔，另 {hidden_cnt} 檔同步納入明早 09:15 掃描）" if hidden_cnt > 0 else ""

    lines = [
        s1_night_header,
        f"👉 <b>結論：⏳ 今晚免掛單！已鎖定 {len(prime_list)} 檔籌碼惡化股，明早 09:15 開高無量(≤0.75x)才會通知放空</b>",
        f"📋 籌碼明細{hidden_note}：",
    ]
    for idx, s in enumerate(display_list, 1):
        tags = []
        if s.get("_is_surge_weak"):
            tags.append(f"爆量{s['_vol_ratio']:.2f}x")
        if s.get("sd"):
            tags.append("發散")
        if s.get("sdt"):
            tags.append("當沖熱")
        if s.get("sm"):
            tags.append("融資增")
        if s.get("smf"):
            tags.append("主力倒")
        if s.get("sit"):
            tags.append("投信賣")
        tag_str = "/".join(tags)
        star = "🔥" if s.get("_is_surge_weak") else "▼"
        hot_sec, hot_ret = match_hot_sector_warning(s["c"], hot_sectors, stock_secs_map, fallback_item=s)
        sec_warn = f"｜⚠️強勢族群({hot_sec} {hot_ret:+.1f}%)防軋空" if hot_sec else ""
        lines.append(
            f"{idx}. {star}<b>{s['c']} {s['n']}</b>｜昨收 {s['p']} ({s['chg']:+.2f}%)｜惡化 <b>{s['bs']}分</b> [{tag_str}]{sec_warn}"
        )

    lines.extend(sniper_lines)
    lines.extend(active_etf_lines)
    if send_telegram("\n".join(lines)):
        state["last_night_chip_date"] = chip_date
        state["last_night_signature"] = curr_sig
        save_notify_state(state)


def run_afternoon_verify():
    if not os.path.exists(HISTORY_PATH):
        print("⚠️ 尚無歷史推播紀錄可驗證。")
        return
    with open(HISTORY_PATH, "r", encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        return

    latest_date, prices, idx_info = get_finmind_today_market_and_ohlc()
    if len(prices) < 500:
        print("⚠️ FinMind 今日盤後報價尚未完整，稍後再驗證。")
        return

    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    state = load_notify_state()
    if event_name != "workflow_dispatch" and state.get("last_verify_date") == latest_date:
        print(f"⏭️ {latest_date} 盤後驗收已推播過，自動跳過。")
        return

    past_dates = [d for d in sorted(history.keys()) if d < latest_date]
    if not past_dates:
        print("⚠️ 尚無前一交易日之推薦名單可驗收（避免拿當日名單自我驗收），略過。")
        return

    target_pick_date = past_dates[-1]
    picks = history[target_pick_date]
    if not picks:
        return

    black_k_cnt = 0
    total_cnt = 0
    detail_lines = []

    for item in picks:
        c = item["c"]
        n = item["n"]
        bs = item["bs"]
        p_info = prices.get(c)
        if not p_info or p_info["o"] <= 0 or p_info["c"] <= 0:
            continue
        total_cnt += 1
        op, cp, chg_pct = p_info["o"], p_info["c"], p_info["chg"]
        if cp < op:
            black_k_cnt += 1
            icon = "🖤"
        else:
            icon = "❤️"
        detail_lines.append(f"{icon} <b>{c} {n}</b>({bs}分) 收{cp:.2f} ({chg_pct:+.2f}%)")

    if total_cnt == 0:
        return

    win_rate = round(black_k_cnt / total_cnt * 100, 1)
    taiex_chg = idx_info["taiex_chg"]
    tpex_chg = idx_info["tpex_chg"]
    mkt_bk_rate = idx_info["mkt_bk_rate"]
    alpha = round(win_rate - mkt_bk_rate, 1)

    avg_idx_chg = (taiex_chg + tpex_chg) / 2.0
    if avg_idx_chg > 0.8:
        regime, target_bar = "大盤長紅逆風盤", 40.0
    elif avg_idx_chg < -0.8:
        regime, target_bar = "大盤長黑順風盤", 80.0
    else:
        regime, target_bar = "大盤震盪盤整盤", 55.0

    badge = "🔥達標" if (win_rate >= target_bar and alpha > 0) else ("✅合格" if (win_rate >= target_bar or alpha >= 5.0) else "⚠️未達標")

    msg = "\n".join([
        f"📊 <b>【16:15 盤後驗收｜S1 打黑K推薦勝率】</b>（<code>{latest_date}</code>）",
        f"👉 <b>結論：{badge}！今日黑K勝率 {win_rate}%（{black_k_cnt}/{total_cnt}檔｜勝全市場基準 {alpha:+.1f}%）</b>",
        f"📈 盤勢背景：{regime}（加權 {taiex_chg:+.2f}% / 櫃買 {tpex_chg:+.2f}% / 全市場黑K率 {mkt_bk_rate}%）",
        "──────────────────",
        *detail_lines
    ])
    if send_telegram(msg):
        state["last_verify_date"] = latest_date
        save_notify_state(state)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "night"
    if mode == "intraday":
        run_intraday_black_k_alert()
    elif mode == "intraday_0930":
        run_intraday_0930_alert()
    elif mode == "verify":
        run_afternoon_verify()
    else:
        run_night_picks()
