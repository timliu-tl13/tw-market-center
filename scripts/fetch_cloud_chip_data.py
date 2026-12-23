import os
import json
import time
import threading
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import urllib3
import pandas as pd

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ==============================================================================
# FinMind 方案設定：Sponsor ($999/月｜6,000 次/小時)
# ==============================================================================
FINMIND_PLAN = "Sponsor"
FINMIND_HOURLY_QUOTA = 6000
MAX_API_CALLS_PER_RUN = 4200
SCAN_TOP_N_STOCKS = 400

FINMIND_TOKEN = (
    os.environ.get("FINMIND_TOKEN", "").strip()
    or os.environ.get("FINMIND_API_TOKEN", "").strip()
)
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
OUTPUT_PATH = "public/market_dashboard_data.json"
SECTOR_MAP_PATH = "scripts/sector_mapping.json"
REV_CACHE_PATH = "data/monthly_revenue_5y.parquet"
PICK_TRACK_PATH = "data/pick_track_history.json"

HEAVY_EXCLUDE = {
    "2330", "2317", "2454", "2412", "2308", "2382", "3045", "4904",
    "6505", "1301", "1303", "2002", "1216", "2633", "2912", "9904"
}

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*"
}

API_CALL_COUNT = 0
API_LOCK = threading.Lock()


def sfloat(val, default=0.0):
    if val is None:
        return default
    s = str(val).replace(",", "").replace("+", "").replace("%", "").strip()
    if s in ["", "-", "--", "---", "N/A", "nan", "None", "X", "不適用"]:
        return default
    try:
        return float(s)
    except Exception:
        return default


def sint(val, default=0):
    return int(round(sfloat(val, default)))


def get_json(url, params=None, timeout=25):
    for _ in range(3):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=timeout, verify=False)
            if r.status_code == 200:
                return r.json()
        except Exception:
            time.sleep(2)
    return None


def fetch_finmind(dataset, data_id="", start_date="", end_date="", ignore_budget=False):
    global API_CALL_COUNT
    with API_LOCK:
        if not ignore_budget and API_CALL_COUNT >= MAX_API_CALLS_PER_RUN:
            return pd.DataFrame()

    params = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    if end_date and dataset != "TaiwanStockTradingDailyReport":
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for _ in range(3):
        try:
            with API_LOCK:
                API_CALL_COUNT += 1
            resp = requests.get(FINMIND_URL, params=params, timeout=30)
            data = resp.json()
            if data.get("msg") == "success":
                return pd.DataFrame(data.get("data", []))
            msg = str(data.get("msg", ""))
            if "limit" in msg.lower():
                print("⚠️ FinMind 暫時觸發頻率保護，暫停 15 秒後重試...")
                time.sleep(15)
                continue
            return pd.DataFrame()
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def load_existing_json():
    if os.path.exists(OUTPUT_PATH):
        try:
            with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def fetch_official_it_holding_pct():
    hold_pct_map = {}
    twse_data = get_json("https://openapi.twse.com.tw/v1/fund/TWT44U")
    if isinstance(twse_data, list):
        for r in twse_data:
            code = str(r.get("Code") or r.get("證券代號") or "").strip()
            pct = sfloat(r.get("InvestmentTrustHoldingRatio") or r.get("投信持股比率") or r.get("持股比率"))
            if len(code) == 4 and pct > 0:
                hold_pct_map[code] = round(pct, 2)

    tpex_data = get_json("https://www.tpex.org.tw/openapi/v1/tpex_sitc_holding")
    if isinstance(tpex_data, list):
        for r in tpex_data:
            code = str(r.get("SecuritiesCompanyCode") or r.get("Code") or r.get("代號") or "").strip()
            pct = sfloat(r.get("HoldingRatio") or r.get("投信持股比率") or r.get("持股比率"))
            if len(code) == 4 and pct > 0:
                hold_pct_map[code] = round(pct, 2)

    return hold_pct_map


def check_news_anti_trap(code, name):
    risk_keywords = ["併購", "收購", "處置", "分盤", "大單", "擴廠", "暴增", "漲停", "調升", "庫藏股", "法說驚豔"]
    try:
        q = urllib.parse.quote(f"{code} {name} 台股")
        url = f"https://news.google.com/rss/search?q={q}+when:2d&hl=zh-TW&gl=TW&ceid=TW:zh-Hant"
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.text)
        hits = []
        for item in root.findall(".//item")[:6]:
            title = item.findtext("title") or ""
            for kw in risk_keywords:
                if kw in title and kw not in hits:
                    hits.append(kw)
        return hits[:3]
    except Exception:
        return []


def fetch_sponsor_monthly_revenue(stocks_map, now_tw, existing_rev):
    """使用 Sponsor 方案並行查詢單月營收；每月 14 日後若當期已完整收錄則直接同步今日股價以節省 API 配額"""
    end_str = now_tw.strftime("%Y-%m-%d")
    start_str = (now_tw - timedelta(days=430)).strftime("%Y-%m-%d")
    exp_y = now_tw.year - 1 if now_tw.month == 1 else now_tw.year
    exp_m = 12 if now_tw.month == 1 else (now_tw.month - 1)
    expected_prev_ym = f"{exp_y}-{exp_m:02d}"

    old_smap = existing_rev.get("stock_map", {}) if isinstance(existing_rev, dict) else {}
    if (
        now_tw.day >= 14
        and os.environ.get("FORCE_REVENUE_REFRESH", "") != "1"
        and isinstance(existing_rev, dict)
        and existing_rev.get("target_ym") == expected_prev_ym
        and isinstance(old_smap, dict)
        and len(old_smap) >= 200
    ):
        rev_records = []
        for c, r_info in old_smap.items():
            st = stocks_map.get(c)
            if not st:
                continue
            rev_records.append({
                "c": c, "n": st["n"], "p": st["p"], "chg": st["chg"], "amt_yi": st["amt_yi"],
                "rev_yi": r_info.get("rev_yi", 0), "mom": r_info.get("mom"), "yoy": r_info.get("yoy"),
                "ath": bool(r_info.get("ath")), "ann_date": r_info.get("ann", "")
            })
        top_mom = sorted([x for x in rev_records if x["mom"] is not None and x["mom"] > 0], key=lambda x: x["mom"], reverse=True)[:25]
        top_yoy = sorted([x for x in rev_records if x["yoy"] is not None and x["yoy"] > 0], key=lambda x: x["yoy"], reverse=True)[:25]
        print(f"⚡ 單月營收 ({expected_prev_ym}) 已於中旬前全數收錄（{len(rev_records)} 檔），直接同步最新股價，節省數百次 API 請求。")
        return {
            **existing_rev,
            "is_before_10th": False,
            "total_reported": len(rev_records),
            "daily_new_ath": [],
            "daily_new_mom": [],
            "daily_new_yoy": [],
            "top_mom": top_mom,
            "top_yoy": top_yoy,
            "stock_map": old_smap
        }

    target_codes = [c for c, st in stocks_map.items() if st.get("amt_yi", 0) >= 0.5]
    if not target_codes:
        return existing_rev

    hist_max_map = {}
    if os.path.exists(REV_CACHE_PATH):
        try:
            cdf = pd.read_parquet(REV_CACHE_PATH)
            if not cdf.empty and "stock_id" in cdf.columns and "revenue" in cdf.columns:
                cdf["code"] = cdf["stock_id"].astype(str).str.strip()
                cdf["rev_num"] = cdf["revenue"].apply(sfloat)
                hist_max_map = cdf.groupby("code")["rev_num"].max().to_dict()
        except Exception:
            pass

    def _fetch_one(code):
        df_one = fetch_finmind("TaiwanStockMonthRevenue", data_id=code, start_date=start_str, end_date=end_str, ignore_budget=True)
        if df_one.empty:
            return None
        df_one["rev_ntd"] = df_one["revenue"].apply(sfloat)
        df_one["ry"] = df_one["revenue_year"].apply(sint)
        df_one["rm"] = df_one["revenue_month"].apply(sint)
        df_one["ann_date"] = df_one["date"].astype(str).str.strip()
        df_one = df_one[df_one["rev_ntd"] > 0].copy()
        if df_one.empty:
            return None
        df_one["ym_val"] = df_one["ry"] * 100 + df_one["rm"]
        df_one = df_one.sort_values("ann_date").drop_duplicates("ym_val", keep="last").sort_values("ym_val")
        last_r = df_one.iloc[-1]
        latest_ym = int(last_r["ym_val"])
        ty, tm = latest_ym // 100, latest_ym % 100
        prev_ym = (ty - 1) * 100 + 12 if tm == 1 else ty * 100 + (tm - 1)
        last_y_ym = (ty - 1) * 100 + tm

        rev_ntd = float(last_r["rev_ntd"])
        pm_rows = df_one[df_one["ym_val"] == prev_ym]
        ly_rows = df_one[df_one["ym_val"] == last_y_ym]
        pm_val = float(pm_rows.iloc[-1]["rev_ntd"]) if not pm_rows.empty else 0.0
        ly_val = float(ly_rows.iloc[-1]["rev_ntd"]) if not ly_rows.empty else 0.0

        before_df = df_one[df_one["ym_val"] < latest_ym]
        local_max = float(before_df["rev_ntd"].max()) if not before_df.empty else 0.0
        h_max = max(float(hist_max_map.get(code, 0)), local_max)

        return {
            "c": code,
            "ym_val": latest_ym,
            "ym": f"{ty}-{tm:02d}",
            "rev_yi": round(rev_ntd / 1e8, 2),
            "mom": round((rev_ntd - pm_val) / pm_val * 100, 2) if pm_val > 0 else None,
            "yoy": round((rev_ntd - ly_val) / ly_val * 100, 2) if ly_val > 0 else None,
            "ath": bool(h_max > 0 and rev_ntd > h_max),
            "ann_date": str(last_r["ann_date"])
        }

    results = []
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(_fetch_one, c): c for c in target_codes}
        for fut in as_completed(futures):
            try:
                res = fut.result()
                if res:
                    results.append(res)
            except Exception:
                pass

    if not results:
        print("⚠️ 並行單月營收查詢無回傳資料，保留既有紀錄。")
        return existing_rev

    ym_counts = {}
    for r in results:
        ym_counts[r["ym_val"]] = ym_counts.get(r["ym_val"], 0) + 1
    target_ym_val = max(ym_counts.keys(), key=lambda k: (ym_counts[k] >= 50, k))
    target_ym_str = f"{target_ym_val // 100}-{target_ym_val % 100:02d}"

    curr_items = [r for r in results if r["ym_val"] == target_ym_val]
    latest_ann_date = max((r["ann_date"] for r in curr_items), default=end_str)

    rev_records = []
    rev_stock_map = {}
    for r in curr_items:
        c = r["c"]
        st = stocks_map[c]
        rev_stock_map[c] = {
            "ym": r["ym"], "rev_yi": r["rev_yi"], "mom": r["mom"],
            "yoy": r["yoy"], "ath": r["ath"], "ann": r["ann_date"]
        }
        rev_records.append({
            "c": c, "n": st["n"], "p": st["p"], "chg": st["chg"],
            "amt_yi": st["amt_yi"], "rev_yi": r["rev_yi"], "mom": r["mom"],
            "yoy": r["yoy"], "ath": r["ath"], "ann_date": r["ann_date"]
        })

    is_before_10th = now_tw.day <= 11
    daily_new_recs = [x for x in rev_records if x["ann_date"] == latest_ann_date] if is_before_10th else []

    daily_new_ath = sorted([x for x in daily_new_recs if x["ath"]], key=lambda x: (x["yoy"] if x["yoy"] is not None else -999), reverse=True)[:12]
    daily_new_mom = sorted([x for x in daily_new_recs if x["mom"] is not None and x["mom"] > 0], key=lambda x: x["mom"], reverse=True)[:10]
    daily_new_yoy = sorted([x for x in daily_new_recs if x["yoy"] is not None and x["yoy"] > 0], key=lambda x: x["yoy"], reverse=True)[:10]

    top_mom = sorted([x for x in rev_records if x["mom"] is not None and x["mom"] > 0], key=lambda x: x["mom"], reverse=True)[:25]
    top_yoy = sorted([x for x in rev_records if x["yoy"] is not None and x["yoy"] > 0], key=lambda x: x["yoy"], reverse=True)[:25]

    print(f"💰 FinMind [Sponsor並行] 單月營收 ({target_ym_str}) 完成：已公告 {len(curr_items)} 檔｜MoM榜 {len(top_mom)} 檔｜YoY榜 {len(top_yoy)} 檔！")
    return {
        "target_ym": target_ym_str,
        "latest_ann_date": latest_ann_date,
        "is_before_10th": is_before_10th,
        "total_reported": len(curr_items),
        "daily_new_ath": daily_new_ath,
        "daily_new_mom": daily_new_mom,
        "daily_new_yoy": daily_new_yoy,
        "top_mom": top_mom,
        "top_yoy": top_yoy,
        "stock_map": rev_stock_map
    }


def update_pick_performance_tracker(latest_date, stocks_map, active_v7, v7_trade_date):
    """追蹤歷史選股 T+1 / T+3 真實報酬（含 last_eval_date 同日重跑防呆，且僅在當日分點結算後才寫入新名單）"""
    os.makedirs(os.path.dirname(PICK_TRACK_PATH), exist_ok=True)
    tracker = {"records": []}
    if os.path.exists(PICK_TRACK_PATH):
        try:
            with open(PICK_TRACK_PATH, "r", encoding="utf-8") as f:
                tracker = json.load(f)
        except Exception:
            tracker = {"records": []}

    records = tracker.get("records", [])

    for rec in records:
        rec_date = str(rec.get("date", "")).strip()
        if not rec_date or rec_date >= latest_date:
            continue
        c = rec.get("c", "")
        st = stocks_map.get(c)
        if not st:
            continue
        side = rec.get("side", "long")
        entry_p = sfloat(rec.get("entry_p"))
        if entry_p <= 0:
            if st["o"] > 0:
                rec["entry_p"] = st["o"]
                entry_p = st["o"]
            else:
                continue

        if rec.get("last_eval_date") != latest_date:
            rec["days_elapsed"] = int(rec.get("days_elapsed", 0)) + 1
            rec["last_eval_date"] = latest_date

        days_elapsed = int(rec.get("days_elapsed", 0))
        raw_ret = (st["p"] - entry_p) / entry_p * 100.0
        net_ret = round((-raw_ret - 0.25) if side == "short" else (raw_ret - 0.25), 2)

        if days_elapsed == 1 and (rec.get("t1_ret") is None or rec.get("t1_date") == latest_date):
            rec["t1_ret"] = net_ret
            rec["t1_date"] = latest_date
        if days_elapsed >= 3 and (rec.get("t3_ret") is None or rec.get("t3_date") == latest_date):
            rec["t3_ret"] = net_ret
            rec["t3_date"] = latest_date

    complete_cnt = sum(
        1 for s in active_v7
        if abs(float(s.get("d1", 0) or 0)) > 0.001 or abs(float(s.get("mf1", 0) or 0)) > 0.001
    )
    is_data_ready = (v7_trade_date == latest_date) and len(active_v7) > 0 and (complete_cnt / len(active_v7) >= 0.50)

    existing_dates = {r.get("date") for r in records}
    if latest_date not in existing_dates and is_data_ready:
        good_picks = [
            s for s in active_v7
            if not s["c"].startswith(("28", "58", "60", "00"))
            and (abs(float(s.get("d1", 0) or 0)) > 0.001 or abs(float(s.get("mf1", 0) or 0)) > 0.001)
            and (s.get("sg") == 1 or s.get("sit_buy") == 1 or s.get("sms") == 1)
            and s.get("bs", 0) == 0
        ]
        good_picks.sort(key=lambda x: x.get("sc", 0), reverse=True)
        for s in good_picks[:8]:
            records.append({
                "date": latest_date,
                "side": "long",
                "tag": "波段首選",
                "c": s["c"],
                "n": s["n"],
                "signal_p": s["p"],
                "entry_p": 0.0,
                "days_elapsed": 0,
                "last_eval_date": "",
                "t1_ret": None,
                "t3_ret": None
            })

        bad_picks = [
            s for s in active_v7
            if s.get("isBlackKPrime") and not s.get("news_risk")
        ]
        bad_picks.sort(key=lambda x: (-float(x.get("bk_priority", 0) or 0), float(x.get("sc", 0) or 0)))
        for s in bad_picks[:8]:
            records.append({
                "date": latest_date,
                "side": "short",
                "tag": "打黑K首選",
                "c": s["c"],
                "n": s["n"],
                "signal_p": s["p"],
                "entry_p": 0.0,
                "days_elapsed": 0,
                "last_eval_date": "",
                "t1_ret": None,
                "t3_ret": None
            })

    keep_dates = sorted(list({r.get("date") for r in records if r.get("date")}))[-20:]
    records = [r for r in records if r.get("date") in keep_dates]
    tracker["records"] = records

    with open(PICK_TRACK_PATH, "w", encoding="utf-8") as f:
        json.dump(tracker, f, ensure_ascii=False, indent=2)

    long_t3 = [r["t3_ret"] for r in records if r["side"] == "long" and r.get("t3_ret") is not None]
    short_t1 = [r["t1_ret"] for r in records if r["side"] == "short" and r.get("t1_ret") is not None]

    return {
        "long_count": len(long_t3),
        "long_win_rate": round(sum(1 for x in long_t3 if x > 0) / len(long_t3) * 100, 1) if long_t3 else None,
        "long_avg_ret": round(sum(long_t3) / len(long_t3), 2) if long_t3 else None,
        "short_count": len(short_t1),
        "short_win_rate": round(sum(1 for x in short_t1 if x > 0) / len(short_t1) * 100, 1) if short_t1 else None,
        "short_avg_ret": round(sum(short_t1) / len(short_t1), 2) if short_t1 else None,
        "recent_records": list(reversed(records[-32:]))
    }


def main():
    print(f"🚀 啟動台股多空戰情指揮中心全自動爬蟲（FinMind {FINMIND_PLAN} 方案｜額度 {FINMIND_HOURLY_QUOTA}/hr）...")
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_cal_str = (now_tw - timedelta(days=120)).strftime("%Y-%m-%d")

    cal_df = fetch_finmind("TaiwanStockPrice", data_id="2330", start_date=start_cal_str, end_date=end_str, ignore_budget=True)
    if cal_df.empty:
        print("❌ 無法從 FinMind 取得交易日曆，請確認 Token 狀態。")
        return

    all_dates = sorted(cal_df["date"].unique().tolist())
    latest_date = all_dates[-1]
    prev_trade_date = all_dates[-2] if len(all_dates) >= 2 else latest_date
    recent_5_days = all_dates[-5:]
    recent_60_days = all_dates[-60:]
    week_ago_date = all_dates[-6] if len(all_dates) >= 6 else all_dates[0]
    month_ago_date = all_dates[-21] if len(all_dates) >= 21 else all_dates[0]

    dt_latest = datetime.strptime(latest_date, "%Y-%m-%d")
    d60_start = (dt_latest - timedelta(days=115)).strftime("%Y-%m-%d")
    print(f"📅 最新交易日: {latest_date}（前交易日: {prev_trade_date}）")

    existing_data = load_existing_json()
    market_summary = existing_data.get("market_summary", {})
    market_summary["trade_date"] = latest_date

    # 1. 上市櫃基本資料
    info_df = fetch_finmind("TaiwanStockInfo", ignore_budget=True)
    name_map = {}
    mkt_map = {}
    if not info_df.empty:
        for _, row in info_df.iterrows():
            sid = str(row.get("stock_id", "")).strip()
            if len(sid) == 4 and not sid.startswith("00"):
                name_map[sid] = str(row.get("stock_name", sid)).strip()
                t_type = str(row.get("type", "")).lower()
                mkt_map[sid] = "tpex" if ("otc" in t_type or "tpex" in t_type or "櫃" in t_type) else "twse"

    # 2. 今日全市場收盤價與成交量
    df_today_all = fetch_finmind("TaiwanStockPrice", start_date=latest_date, end_date=latest_date, ignore_budget=True)
    if df_today_all.empty or len(df_today_all) < 500:
        print(f"⚠️ {latest_date} 全市場日K尚未完整結算（僅 {len(df_today_all)} 筆），保留舊資料不覆蓋。")
        return

    stocks_map = {}
    twse_amt_sum = 0.0
    tpex_amt_sum = 0.0

    for _, row in df_today_all.iterrows():
        code = str(row.get("stock_id", "")).strip()
        if len(code) != 4 or code.startswith("00"):
            continue
        cp = sfloat(row.get("close"))
        op = sfloat(row.get("open"))
        hp = sfloat(row.get("max"))
        lp = sfloat(row.get("min"))
        spread = sfloat(row.get("spread"))
        shares = sfloat(row.get("Trading_Volume"))
        val_ntd = sfloat(row.get("Trading_money"))
        if cp <= 0:
            continue
        vol_lots = sint(shares / 1000.0)
        amt_yi = round(val_ntd / 1e8, 2)
        avg_p = round(val_ntd / shares, 2) if shares > 0 else cp
        prev_p = cp - spread
        chg_pct = round(spread / prev_p * 100, 2) if prev_p > 0 else 0.0
        mkt = mkt_map.get(code, "twse")
        if mkt == "twse":
            twse_amt_sum += amt_yi
        else:
            tpex_amt_sum += amt_yi

        stocks_map[code] = {
            "c": code, "n": name_map.get(code, code), "mkt": mkt,
            "p": cp, "o": op, "h": hp, "l": lp, "prev_p": prev_p,
            "avg_p": avg_p, "chg": chg_pct,
            "v": vol_lots, "amt_yi": amt_yi
        }

    print(f"✅ 成功載入全市場 {latest_date} 收盤個股: {len(stocks_map)} 檔")

    tot_cnt = len(stocks_map)
    red_k = sum(1 for s in stocks_map.values() if s["p"] > s["o"])
    black_k = sum(1 for s in stocks_map.values() if s["p"] < s["o"])
    up_cnt = sum(1 for s in stocks_map.values() if s["chg"] > 0)
    dn_cnt = sum(1 for s in stocks_map.values() if s["chg"] < 0)
    market_summary["breadth"] = [
        {"name": "個股總數", "count": tot_cnt, "pct": 100.0},
        {"name": "當日紅K", "count": red_k, "pct": round(red_k / tot_cnt * 100, 2)},
        {"name": "當日黑K", "count": black_k, "pct": round(black_k / tot_cnt * 100, 2)},
        {"name": "當日上漲", "count": up_cnt, "pct": round(up_cnt / tot_cnt * 100, 2)},
        {"name": "當日下跌", "count": dn_cnt, "pct": round(dn_cnt / tot_cnt * 100, 2)},
    ]

    # 3. 加權指數 (TAIEX)
    taiex_df = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=prev_trade_date, end_date=latest_date, ignore_budget=True)
    if not taiex_df.empty and latest_date in taiex_df["date"].values:
        t_row = taiex_df[taiex_df["date"] == latest_date].iloc[-1]
        idx_val = round(sfloat(t_row.get("close")), 2)
        pts_val = round(sfloat(t_row.get("spread")), 2)
        prev_idx = idx_val - pts_val
        chg_val = round(pts_val / prev_idx * 100, 2) if prev_idx > 0 else 0.0
        if idx_val > 0:
            market_summary["twse_index"] = idx_val
            market_summary["twse_pts"] = pts_val
            market_summary["twse_chg"] = chg_val
            market_summary["twse_amt"] = round(twse_amt_sum, 1)

    # 4. 櫃買指數 (TPEx)
    tpex_updated = False
    tpex_df = fetch_finmind("TaiwanStockPrice", data_id="TPEx", start_date=prev_trade_date, end_date=latest_date, ignore_budget=True)
    if not tpex_df.empty and latest_date in tpex_df["date"].values:
        o_row = tpex_df[tpex_df["date"] == latest_date].iloc[-1]
        o_idx = round(sfloat(o_row.get("close")), 2)
        o_pts = round(sfloat(o_row.get("spread")), 2)
        o_prev = o_idx - o_pts
        o_chg = round(o_pts / o_prev * 100, 2) if o_prev > 0 else 0.0
        if o_idx > 0:
            market_summary["tpex_index"] = o_idx
            market_summary["tpex_pts"] = o_pts
            market_summary["tpex_chg"] = o_chg
            tpex_updated = True

    if not tpex_updated:
        tpex_api = get_json("https://www.tpex.org.tw/openapi/v1/tpex_index")
        if isinstance(tpex_api, list) and len(tpex_api) > 0:
            last_rec = tpex_api[-1]
            o_idx = round(sfloat(last_rec.get("Close") or last_rec.get("Index")), 2)
            o_pts = round(sfloat(last_rec.get("Change")), 2)
            o_prev = o_idx - o_pts
            o_chg = round(o_pts / o_prev * 100, 2) if o_prev > 0 else 0.0
            if o_idx > 0:
                market_summary["tpex_index"] = o_idx
                market_summary["tpex_pts"] = o_pts
                market_summary["tpex_chg"] = o_chg

    if tpex_amt_sum > 50:
        market_summary["tpex_amt"] = round(tpex_amt_sum, 1)

    # 5. 台指期（TX 日盤近月主力，排除含 / 之跨月價差合約）
    tx_df = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=prev_trade_date, end_date=latest_date, ignore_budget=True)
    if not tx_df.empty:
        day_tx = tx_df[tx_df["date"] == latest_date].copy()
        if "contract_date" in day_tx.columns:
            c_ser = day_tx["contract_date"].astype(str).str.strip()
            day_tx = day_tx[~c_ser.str.contains("/") & (c_ser.str.len() <= 6)].copy()
        if "trading_session" in day_tx.columns:
            reg_tx = day_tx[day_tx["trading_session"] == "position"]
            if not reg_tx.empty:
                day_tx = reg_tx
        if not day_tx.empty:
            if "volume" in day_tx.columns:
                day_tx["vol_num"] = day_tx["volume"].apply(sfloat)
                day_tx = day_tx.sort_values("vol_num", ascending=False)
            tx_row = day_tx.iloc[0]
            tx_close = sfloat(tx_row.get("close"))
            tx_spread = sfloat(tx_row.get("spread"))
            tx_pct = sfloat(tx_row.get("spread_per"))
            if tx_pct == 0.0 and (tx_close - tx_spread) > 0:
                tx_pct = round(tx_spread / (tx_close - tx_spread) * 100, 2)
            if tx_close > 0:
                market_summary["tx_index"] = round(tx_close, 0)
                market_summary["tx_pts"] = round(tx_spread, 0)
                market_summary["tx_chg"] = round(tx_pct, 2)
                if market_summary.get("twse_index", 0) > 0:
                    market_summary["tx_basis"] = round(tx_close - market_summary["twse_index"], 1)

    # 6. 大盤三大法人買賣超金額
    inst_mkt_df = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=latest_date, end_date=latest_date, ignore_budget=True)
    if not inst_mkt_df.empty:
        f_net, t_net, d_net = 0.0, 0.0, 0.0
        for _, r in inst_mkt_df.iterrows():
            nm = str(r.get("name", ""))
            diff_yi = (sfloat(r.get("buy")) - sfloat(r.get("sell"))) / 1e8
            if "Foreign_Investor" in nm or "Foreign_Dealer_Self" in nm:
                f_net += diff_yi
            elif "Investment_Trust" in nm:
                t_net += diff_yi
            elif "Dealer" in nm:
                d_net += diff_yi
        market_summary["foreign_net"] = round(f_net, 2)
        market_summary["trust_net"] = round(t_net, 2)
        market_summary["dealer_net"] = round(d_net, 2)
        market_summary["inst_total"] = round(f_net + t_net + d_net, 2)

    # 7. 近 5 日成交量與當沖比（按日期精確索引，避免未結算時錯拿昨日當沖比）
    dt_daily_map = {}
    dt_avg5_map = {}
    vr5_map = {}
    vr1_map = {}
    p_5d_df = fetch_finmind("TaiwanStockPrice", start_date=recent_5_days[0], end_date=latest_date, ignore_budget=True)
    dt_5d_df = fetch_finmind("TaiwanStockDayTrading", start_date=recent_5_days[0], end_date=latest_date, ignore_budget=True)
    if not p_5d_df.empty:
        vol_lookup = {}
        for code, grp in p_5d_df.groupby("stock_id"):
            code = str(code).strip()
            if code not in stocks_map:
                continue
            grp = grp.sort_values("date").drop_duplicates("date", keep="last")
            vols_lots = [sfloat(v) / 1000.0 for v in grp["Trading_Volume"].tolist() if sfloat(v) > 0]
            if vols_lots:
                avg_v5 = sum(vols_lots) / len(vols_lots)
                vr5_map[code] = round(stocks_map[code]["v"] / avg_v5, 2) if avg_v5 > 0 else 1.0
                if len(vols_lots) >= 2 and vols_lots[-2] > 0:
                    vr1_map[code] = round(vols_lots[-1] / vols_lots[-2], 2)
                else:
                    vr1_map[code] = 1.0
            for _, r in grp.iterrows():
                vol_lookup[(code, str(r.get("date", "")))] = sfloat(r.get("Trading_Volume"))

        if not dt_5d_df.empty:
            for code, grp in dt_5d_df.groupby("stock_id"):
                code = str(code).strip()
                if code not in stocks_map:
                    continue
                grp = grp.sort_values("date").drop_duplicates("date", keep="last")
                ratios = []
                for _, r in grp.iterrows():
                    d_str = str(r.get("date", ""))
                    tot_sh = vol_lookup.get((code, d_str), 0.0)
                    dt_sh = sfloat(r.get("Volume"))
                    rt = round(dt_sh / tot_sh * 100, 2) if tot_sh > 0 else 0.0
                    ratios.append(rt)
                    dt_daily_map[(code, d_str)] = rt
                if ratios:
                    dt_avg5_map[code] = round(sum(ratios) / len(ratios), 2)

    # 8. 官方真實「投信持股比率%」
    hold_map = fetch_official_it_holding_pct()
    old_hold_map = {str(x.get("c", "")).strip(): sfloat(x.get("hold")) for x in existing_data.get("it_streak", []) if sfloat(x.get("hold")) > 0}

    # 9. 單日全市場查詢三大法人買賣超（同時保留近 5 日外資張數索引）
    inst_top = existing_data.get("inst_top", {"foreign_buy": [], "foreign_sell": [], "trust_buy": [], "trust_sell": []})
    twse_f_amt, twse_t_amt, tpex_f_amt, tpex_t_amt = [], [], [], []
    today_it_buyers = []
    foreign_lots_by_date = {}

    df_today_inst = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", start_date=latest_date, end_date=latest_date, ignore_budget=True)
    if not df_today_inst.empty:
        df_today_inst["net_shares"] = df_today_inst["buy"].apply(sfloat) - df_today_inst["sell"].apply(sfloat)
        for code, grp in df_today_inst.groupby("stock_id"):
            code = str(code).strip()
            if code not in stocks_map:
                continue
            st = stocks_map[code]
            f_sh = float(grp[grp["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])]["net_shares"].sum())
            t_sh = float(grp[grp["name"] == "Investment_Trust"]["net_shares"].sum())
            foreign_lots_by_date[(code, latest_date)] = round(f_sh / 1000.0, 1)
            f_yi = round(f_sh * st["p"] / 1e8, 2)
            t_yi = round(t_sh * st["p"] / 1e8, 2)
            if st["mkt"] == "twse":
                twse_f_amt.append((st["n"], f_yi))
                twse_t_amt.append((st["n"], t_yi))
            else:
                tpex_f_amt.append((st["n"], f_yi))
                tpex_t_amt.append((st["n"], t_yi))

            if t_sh >= 1000:
                today_it_buyers.append((code, round(t_sh / 1000.0, 1)))

    if twse_f_amt and tpex_f_amt:
        def zip_top10_amt(a, b):
            return [
                {
                    "twse_n": a[i][0] if i < len(a) else "-",
                    "twse_v": a[i][1] if i < len(a) else 0.0,
                    "tpex_n": b[i][0] if i < len(b) else "-",
                    "tpex_v": b[i][1] if i < len(b) else 0.0,
                }
                for i in range(10)
            ]
        inst_top["foreign_buy"] = zip_top10_amt(sorted(twse_f_amt, key=lambda x: x[1], reverse=True)[:10], sorted(tpex_f_amt, key=lambda x: x[1], reverse=True)[:10])
        inst_top["foreign_sell"] = zip_top10_amt(sorted(twse_f_amt, key=lambda x: x[1])[:10], sorted(tpex_f_amt, key=lambda x: x[1])[:10])
        inst_top["trust_buy"] = zip_top10_amt(sorted(twse_t_amt, key=lambda x: x[1], reverse=True)[:10], sorted(tpex_t_amt, key=lambda x: x[1], reverse=True)[:10])
        inst_top["trust_sell"] = zip_top10_amt(sorted(twse_t_amt, key=lambda x: x[1])[:10], sorted(tpex_t_amt, key=lambda x: x[1])[:10])

    # 10. 投信連買認養清單 & 投信剛買
    fresh_candidates = []
    streak_candidates = []
    sorted_it_buyers = sorted(today_it_buyers, key=lambda x: x[1], reverse=True)[:80]

    for code, today_lots in sorted_it_buyers:
        st = stocks_map[code]
        hist_df = fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", data_id=code, start_date=recent_60_days[0], end_date=latest_date)
        if hist_df.empty:
            continue
        t_hist = hist_df[hist_df["name"] == "Investment_Trust"].copy()
        if t_hist.empty:
            continue
        t_hist["net_lots"] = (t_hist["buy"].apply(sfloat) - t_hist["sell"].apply(sfloat)) / 1000.0
        daily_t = t_hist.groupby("date")["net_lots"].sum().sort_index()

        past_s = daily_t[daily_t.index < latest_date]
        past_any_trade = bool((past_s.abs() >= 0.5).any()) if not past_s.empty else False

        streak_days = 0
        for v in reversed(daily_t.tolist()):
            if v > 0:
                streak_days += 1
            else:
                break

        it_hold_pct = hold_map.get(code, old_hold_map.get(code, 0.0))
        vr5_val = vr5_map.get(code, 1.0)
        item_obj = {
            "c": code, "n": st["n"], "p": st["p"], "chg": st["chg"],
            "days": max(streak_days, 1), "lots": today_lots, "hold": it_hold_pct,
            "cap_r": round(today_lots / max(st["v"], 1) * 100, 2),
            "v": st["v"], "vr5": vr5_val
        }

        if not past_any_trade and streak_days == 1:
            fresh_candidates.append(item_obj)
        elif streak_days >= 2:
            streak_candidates.append(item_obj)

    it_fresh = sorted(fresh_candidates, key=lambda x: x["c"])[:35]
    it_streak = sorted(
        streak_candidates,
        key=lambda x: (x["days"], x["hold"], x["chg"]),
        reverse=True
    )[:30] if streak_candidates else existing_data.get("it_streak", [])

    # 11. 近 5 日全市場投信淨買賣超金額與外資每日張數
    trust_5d_amt_map = {}
    for d in recent_5_days:
        df_d_inst = df_today_inst if d == latest_date else fetch_finmind("TaiwanStockInstitutionalInvestorsBuySell", start_date=d, end_date=d, ignore_budget=True)
        if df_d_inst.empty:
            continue
        if "net_shares" not in df_d_inst.columns:
            df_d_inst["net_shares"] = df_d_inst["buy"].apply(sfloat) - df_d_inst["sell"].apply(sfloat)
        if d != latest_date:
            f_only = df_d_inst[df_d_inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])]
            for code, grp in f_only.groupby("stock_id"):
                foreign_lots_by_date[(str(code).strip(), d)] = round(float(grp["net_shares"].sum()) / 1000.0, 1)
        t_only = df_d_inst[df_d_inst["name"] == "Investment_Trust"]
        for code, grp in t_only.groupby("stock_id"):
            code = str(code).strip()
            if code in stocks_map:
                lots_d = float(grp["net_shares"].sum()) / 1000.0
                trust_5d_amt_map[code] = trust_5d_amt_map.get(code, 0) + int(round(lots_d * stocks_map[code]["p"]))

    # 12. 融資融券（按日期精確紀錄 mc，防止 16:15/19:30 未出爐時誤把昨日資增當今日資增）
    margin_daily_map = {}
    margin_m5_map = {}
    margin_latest_m1_map = {}
    sd_short_live = []
    mg_5d_df = fetch_finmind("TaiwanStockMarginPurchaseShortSale", start_date=recent_5_days[0], end_date=latest_date, ignore_budget=True)
    if not mg_5d_df.empty:
        for code, grp in mg_5d_df.groupby("stock_id"):
            code = str(code).strip()
            if len(code) != 4 or not code.isdigit() or code.startswith("00"):
                continue
            grp = grp.sort_values("date").drop_duplicates("date", keep="last")
            ur_list = []
            for _, r in grp.iterrows():
                d_str = str(r.get("date", ""))
                cb = sfloat(r.get("MarginPurchaseTodayBalance"))
                pb = sfloat(r.get("MarginPurchaseYesterdayBalance"))
                lb = sfloat(r.get("MarginPurchaseLimit"))
                m1_d = round(cb / lb * 100.0, 2) if lb > 0 else 0.0
                if lb > 0:
                    ur_list.append(m1_d)
                margin_daily_map[(code, d_str)] = {"m1": m1_d, "mc": sint(cb - pb)}

            last_r = grp.iloc[-1]
            curr_b = sfloat(last_r.get("MarginPurchaseTodayBalance"))
            lim_b = sfloat(last_r.get("MarginPurchaseLimit"))
            short_b = sfloat(last_r.get("ShortSaleTodayBalance"))
            last_m1 = round(curr_b / lim_b * 100, 2) if lim_b > 0 else 0.0
            margin_latest_m1_map[code] = last_m1
            margin_m5_map[code] = round(sum(ur_list) / len(ur_list), 2) if ur_list else last_m1

            if curr_b >= 500 and short_b > 0 and code in stocks_map:
                sr_ratio = round(short_b / curr_b * 100, 1)
                if sr_ratio > 30.0:
                    st = stocks_map[code]
                    dt_val = dt_daily_map.get((code, latest_date), dt_avg5_map.get(code, 0.0)) / 100.0
                    sd_short_live.append({
                        "c": code, "n": st["n"], "ratio": sr_ratio,
                        "dt": round(dt_val, 3), "chg": st["chg"]
                    })

    sd_short_final = sorted(sd_short_live, key=lambda x: x["ratio"], reverse=True)[:25]
    if not sd_short_final:
        sd_short_final = [x for x in existing_data.get("sd_short", []) if str(x.get("c", "")).strip().isdigit()]

    mg_tot_df = fetch_finmind("TaiwanStockTotalMarginPurchaseShortSale", start_date=latest_date, end_date=latest_date, ignore_budget=True)
    if not mg_tot_df.empty:
        for _, r in mg_tot_df.iterrows():
            nm = str(r.get("name", ""))
            if "MarginPurchaseMoney" in nm:
                curr_m = sfloat(r.get("TodayBalance")) / 1e8
                prev_m = sfloat(r.get("YesBalance")) / 1e8
                if curr_m > 500:
                    market_summary["margin_bal"] = round(curr_m, 1)
                    market_summary["margin_chg"] = round(curr_m - prev_m, 1)
            elif "ShortSale" in nm and "Money" not in nm:
                curr_s = sfloat(r.get("TodayBalance")) / 1e4
                prev_s = sfloat(r.get("YesBalance")) / 1e4
                if curr_s > 0:
                    market_summary["short_bal"] = round(curr_s, 2)
                    market_summary["short_chg"] = round(curr_s - prev_s, 2)

    # 13. 當月漲跌幅排行
    m_top_liq = existing_data.get("m_top_liq", [])
    m_bot_liq = existing_data.get("m_bot_liq", [])

    cur_ym = latest_date[:7]
    prev_ym_dates = [d for d in all_dates if d[:7] < cur_ym]
    if prev_ym_dates:
        prev_month_end = prev_ym_dates[-1]
        prev_ym = prev_month_end[:7]
        prev2_dates = [d for d in all_dates if d[:7] < prev_ym]
        prev2_month_end = prev2_dates[-1] if prev2_dates else ""
        prev3_ym = prev2_month_end[:7] if prev2_month_end else ""
        prev3_dates = [d for d in all_dates if prev3_ym and d[:7] < prev3_ym]
        prev3_month_end = prev3_dates[-1] if prev3_dates else ""

        df_m0 = fetch_finmind("TaiwanStockPrice", start_date=prev_month_end, end_date=prev_month_end, ignore_budget=True)
        df_m1 = fetch_finmind("TaiwanStockPrice", start_date=prev2_month_end, end_date=prev2_month_end, ignore_budget=True) if prev2_month_end else pd.DataFrame()
        df_m2 = fetch_finmind("TaiwanStockPrice", start_date=prev3_month_end, end_date=prev3_month_end, ignore_budget=True) if prev3_month_end else pd.DataFrame()

        if not df_m0.empty:
            p_m0 = dict(zip(df_m0["stock_id"], df_m0["close"]))
            p_m1 = dict(zip(df_m1["stock_id"], df_m1["close"])) if not df_m1.empty else {}
            p_m2 = dict(zip(df_m2["stock_id"], df_m2["close"])) if not df_m2.empty else {}

            month_calc_all = []
            for s in stocks_map.values():
                if s["amt_yi"] < 0.5:
                    continue
                c0 = sfloat(p_m0.get(s["c"], 0))
                if c0 <= 0:
                    continue
                m_curr_ret = round((s["p"] - c0) / c0 * 100, 2)
                c1 = sfloat(p_m1.get(s["c"], 0))
                c2 = sfloat(p_m2.get(s["c"], 0))
                m_prev1_ret = round((c0 - c1) / c1 * 100, 2) if c1 > 0 else 0.0
                m_prev2_ret = round((c1 - c2) / c2 * 100, 2) if (c1 > 0 and c2 > 0) else 0.0
                month_calc_all.append({
                    "c": s["c"], "n": s["n"],
                    "m_prev2": m_prev2_ret, "m_prev1": m_prev1_ret,
                    "m_curr": m_curr_ret, "p": s["p"], "amt_yi": s["amt_yi"]
                })

            if len(month_calc_all) >= 20:
                gainers = [x for x in month_calc_all if x["m_curr"] > 0]
                losers = [x for x in month_calc_all if x["m_curr"] < 0]
                m_top_liq = sorted(gainers, key=lambda x: x["m_curr"], reverse=True)[:25]
                m_bot_liq = sorted(losers, key=lambda x: x["m_curr"])[:25]

    # 14. 主力分點深度掃描（防止 16:15 分點未結算時跨日錯位拼接）
    candidate_list = sorted(
        [
            s for s in stocks_map.values()
            if s["v"] > 1000 and s["amt_yi"] >= 0.5
            and not s["c"].startswith(("28", "58", "60", "00"))
        ],
        key=lambda x: x["amt_yi"],
        reverse=True
    )
    scan_targets = candidate_list[:SCAN_TOP_N_STOCKS]
    print(f"📊 流動性合格共 {len(candidate_list)} 檔，準備檢查前 {len(scan_targets)} 檔分點結算進度...")

    actual_chip_date = ""
    for d_test in reversed(recent_5_days):
        valid_probe_cnt = 0
        for test_st in scan_targets[:8]:
            probe_br = fetch_finmind("TaiwanStockTradingDailyReport", data_id=test_st["c"], start_date=d_test, ignore_budget=True)
            if not probe_br.empty and "date" in probe_br.columns:
                day_rows = probe_br[probe_br["date"] == d_test]
                if len(day_rows) >= 5:
                    valid_probe_cnt += 1
        if valid_probe_cnt >= 3:
            actual_chip_date = d_test
            print(f"✅ 分點明細完整驗證通過（{valid_probe_cnt}/8 樣本完整）！最新分點結算日: {actual_chip_date}")
            break
        else:
            print(f"⏳ {d_test} 分點明細尚未完全更新（僅 {valid_probe_cnt}/8 樣本有資料），檢查前一交易日...")

    v7_stocks = []
    event_sniper_picks = []
    existing_v7 = existing_data.get("v7_stocks", [])
    existing_v7_date = str(existing_data.get("v7_trade_date", "")).strip()

    reuse_clean_prev_chip = (
        bool(actual_chip_date)
        and (actual_chip_date != latest_date)
        and (existing_v7_date == actual_chip_date)
        and (len(existing_v7) >= 100)
    )

    if reuse_clean_prev_chip:
        print(
            f"⏭️ 今日 ({latest_date}) 券商分點尚未出爐，直接沿用既有 {actual_chip_date} 乾淨分點庫"
            f"（共 {len(existing_v7)} 檔），避免跨日價量錯位拼接並節省約 2,400 次 API 請求。"
        )
        active_v7 = existing_v7
        v7_trade_date = actual_chip_date
        if str(existing_data.get("sniper_trade_date", "")) == latest_date:
            event_sniper_picks = existing_data.get("event_sniper_picks", [])
    elif actual_chip_date:
        target_5_days = [d for d in recent_5_days if d <= actual_chip_date][-5:]

        def _scan_one_stock(st):
            with API_LOCK:
                if API_CALL_COUNT >= MAX_API_CALLS_PER_RUN:
                    return None, []

            code = st["c"]
            p_hist = fetch_finmind("TaiwanStockPrice", data_id=code, start_date=d60_start, end_date=actual_chip_date)
            if not p_hist.empty:
                p_hist = p_hist.sort_values("date").drop_duplicates("date", keep="last").copy()
                for c_num in ["open", "max", "min", "close", "spread", "Trading_Volume"]:
                    if c_num in p_hist.columns:
                        p_hist[c_num] = p_hist[c_num].apply(sfloat)
                p_hist = p_hist[p_hist["close"] > 0].copy()

            if actual_chip_date == latest_date or p_hist.empty:
                vol = st["v"]
                close_p = st["p"]
                open_p = st["o"]
                high_p = st.get("h", max(close_p, open_p))
                prev_p = st.get("prev_p", close_p)
                chg_pct = st["chg"]
            else:
                last_p_row = p_hist.iloc[-1]
                close_p = float(last_p_row["close"])
                open_p = float(last_p_row["open"])
                high_p = float(last_p_row["max"])
                sp_p = float(last_p_row.get("spread", 0.0))
                prev_p = (close_p - sp_p) if (close_p - sp_p) > 0 else close_p
                chg_pct = round(sp_p / prev_p * 100.0, 2) if prev_p > 0 else 0.0
                vol = max(1, sint(float(last_p_row["Trading_Volume"]) / 1000.0))

            ma20, high20, high60 = close_p, close_p, close_p
            vr5, vr1, ma_cnt = vr5_map.get(code, 1.0), vr1_map.get(code, 1.0), 1
            vol_5d_sum = float(vol * len(target_5_days))

            if not p_hist.empty and len(p_hist) >= 5:
                ma5 = float(p_hist["close"].tail(5).mean())
                ma20 = float(p_hist["close"].tail(20).mean())
                ma60 = float(p_hist["close"].tail(60).mean())
                high20 = float(p_hist["max"].tail(21).iloc[:-1].max()) if len(p_hist) >= 21 else float(p_hist["max"].max())
                high60 = float(p_hist["close"].tail(60).max())
                v_5_series = p_hist[p_hist["date"].isin(target_5_days)]["Trading_Volume"] / 1000.0
                if not v_5_series.empty and float(v_5_series.sum()) > 0:
                    vol_5d_sum = float(v_5_series.sum())
                v5_avg = float(p_hist["Trading_Volume"].tail(5).mean()) / 1000.0
                vr5 = round(vol / v5_avg, 2) if v5_avg > 0 else 1.0
                if len(p_hist) >= 2:
                    prev_v_lots = float(p_hist["Trading_Volume"].iloc[-2]) / 1000.0
                    vr1 = round(vol / prev_v_lots, 2) if prev_v_lots > 0 else 1.0
                ma_cnt = int(close_p > ma5) + int(close_p > ma20) + int(close_p > ma60)

            d60 = round((close_p - high60) / high60 * 100, 2) if high60 > 0 else 0.0
            dist_high20 = round((close_p - high20) / high20 * 100, 2) if high20 > 0 else 0.0
            bias_ma20 = round((close_p - ma20) / ma20 * 100, 2) if ma20 > 0 else 0.0
            upper_shadow_pct = round((high_p - max(open_p, close_p)) / prev_p * 100, 2) if prev_p > 0 else 0.0

            f_lots = foreign_lots_by_date.get((code, actual_chip_date), 0.0)
            mg_exact = margin_daily_map.get((code, actual_chip_date))
            m1 = mg_exact["m1"] if mg_exact is not None else margin_latest_m1_map.get(code, 0.0)
            m5 = margin_m5_map.get(code, m1)
            mc = mg_exact["mc"] if mg_exact is not None else 0

            local_snipers = []
            if actual_chip_date == latest_date:
                if (
                    dist_high20 >= -3.0
                    and bias_ma20 > 8.0
                    and vr5 >= 2.0
                    and upper_shadow_pct >= 2.0
                    and f_lots < -300.0
                ):
                    local_snipers.append({
                        "c": code, "n": st["n"], "p": close_p, "chg": chg_pct,
                        "bias_ma20": bias_ma20, "vr5": vr5, "upper_shadow_pct": upper_shadow_pct,
                        "foreign_lots": int(round(f_lots)), "margin_chg": mc,
                        "hold_tag": "抱3日波段空",
                        "strategy": "高檔爆量長影主力倒貨空 (勝率61.3% / PF 2.01)"
                    })

                if (
                    mg_exact is not None
                    and dist_high20 >= -3.0
                    and bias_ma20 > 5.0
                    and f_lots < -300.0
                    and mc >= 200
                ):
                    local_snipers.append({
                        "c": code, "n": st["n"], "p": close_p, "chg": chg_pct,
                        "bias_ma20": bias_ma20, "vr5": vr5, "upper_shadow_pct": upper_shadow_pct,
                        "foreign_lots": int(round(f_lots)), "margin_chg": mc,
                        "hold_tag": "隔日當沖空(開盤空尾盤補)",
                        "strategy": "融資爆增高檔反轉短空 (勝率60.0% / PF 1.51)"
                    })

            vin = 1 if (vol > 500 and vr5 >= 2.0) else 0
            pin = 1 if (vr5 >= 1.5 and close_p > open_p and d60 >= -2.0) else 0

            br_frames = []
            for d_req in target_5_days:
                df_d = fetch_finmind("TaiwanStockTradingDailyReport", data_id=code, start_date=d_req)
                if not df_d.empty:
                    br_frames.append(df_d)
            if not br_frames:
                return None, local_snipers
            br_df = pd.concat(br_frames, ignore_index=True)
            br_df = br_df[br_df["date"].isin(target_5_days)].copy()
            if br_df.empty:
                return None, local_snipers
            br_df["net_lots"] = (br_df["buy"].apply(sfloat) - br_df["sell"].apply(sfloat)) / 1000.0

            br_1d = br_df[br_df["date"] == actual_chip_date].groupby("securities_trader_id")["net_lots"].sum()
            bb1, sb1 = int((br_1d > 0).sum()), int((br_1d < 0).sum())
            bd = bb1 - sb1
            d1 = round(bd / (bb1 + sb1) * 100, 2) if (bb1 + sb1) > 0 else 0.0

            sum_diff, sum_tot, mf_5d_sum, mfd = 0, 0, 0.0, 0.0
            for d in target_5_days:
                dbr = br_df[br_df["date"] == d].groupby("securities_trader_id")["net_lots"].sum()
                if dbr.empty:
                    continue
                bb, sb = int((dbr > 0).sum()), int((dbr < 0).sum())
                sum_diff += (bb - sb)
                sum_tot += (bb + sb)
                dmf = dbr[dbr > 0].nlargest(10).sum() + dbr[dbr < 0].nsmallest(10).sum()
                mf_5d_sum += dmf
                if d == actual_chip_date:
                    mfd = dmf
            d5 = round(sum_diff / sum_tot * 100, 2) if sum_tot > 0 else 0.0
            dd = round(d1 - d5, 2)
            mf1 = round(mfd / max(vol, 1) * 100, 2)
            mf5 = round(mf_5d_sum / max(vol_5d_sum, 1.0) * 100, 2)

            dt1 = dt_daily_map.get((code, actual_chip_date), 0.0)
            dt5 = dt_avg5_map.get(code, dt1)
            it5_amt = trust_5d_amt_map.get(code, 0)

            sd = 1 if (d1 > 20 and dd > 10) else 0
            sdt = 1 if (dt1 > 40 and dt1 >= dt5) else 0
            sm = 1 if (m1 > 25 and m1 >= m5 and mc > 0) else 0
            smf = 1 if (mf1 < -5 and mf5 < -3) else 0
            sit = 1 if (it5_amt < -30000) else 0
            bs = sd + sdt + sm + smf + sit

            sg = 1 if (mf5 > 3 and d1 < -15 and dd < -10 and 15 <= dt1 <= 40) else 0
            sit_buy = 1 if (it5_amt > 20000 and close_p >= ma20) else 0
            sms = 1 if (mc < 0 and close_p >= ma20) else 0
            sc = round(mf1 * 1.5 + mf5 * 2.0 - d1 * 0.5 - dd * 0.5 + (it5_amt / 50000.0), 2)

            not_concentrated = d1 > -15.0
            is_excluded_bk = (code in HEAVY_EXCLUDE) or code.startswith(("28", "58", "60", "00"))
            has_chip = (abs(d1) > 0.001 or abs(mf1) > 0.001 or abs(mf5) > 0.001)
            is_surge_weak = (not is_excluded_bk) and has_chip and not_concentrated and chg_pct >= -2.0 and bs in (1, 2) and vr1 >= 1.5
            is_early_crack = (not is_excluded_bk) and has_chip and not_concentrated and chg_pct >= -2.0 and bs == 1 and (chg_pct >= 1.0 or dt1 >= 18.0)
            is_bk_prime = (not is_excluded_bk) and has_chip and not_concentrated and chg_pct >= -2.0 and (1 <= bs <= 3) and (
                is_surge_weak or bs in (2, 3) or is_early_crack
            )

            if is_bk_prime:
                if is_surge_weak:
                    bk_priority = round(100.0 + vr1 * 10.0, 2)
                elif bs in (2, 3):
                    bk_priority = round(60.0 + (4 - bs) * 5.0 + (10.0 if chg_pct >= 1.0 else 0.0), 2)
                else:
                    bk_priority = round(40.0 + chg_pct, 2)
            else:
                bk_priority = 0.0

            if (sg == 1 or sit_buy == 1) and sms == 1:
                adv = "★波段首選：主力/投信轉佳+資減價穩（開盤打大）"
            elif sit_buy == 1:
                adv = "🏦投信真金認養：機構連買守成本（開盤可進場）"
            elif sg == 1:
                adv = "▲主力吸籌集中：分點籌碼轉佳（開盤可進場）"
            elif bs >= 4:
                adv = "⚠️極端惡化(4~5分防軋空)：禁空警戒 / 波段避開"
            elif is_surge_weak:
                adv = "🔥爆量轉弱(量縮空首選)：隔日預估量≤0.75x狙擊"
            elif not_concentrated and chg_pct >= -2.0 and bs in (2, 3):
                adv = "▼高檔籌碼惡化：打黑K首選 / 隔日量縮才空"
            elif is_early_crack:
                adv = "⚡初期裂痕(量縮觀察)：1分轉弱＋誘多波動"
            elif bs >= 1 and not not_concentrated:
                adv = "🛡️分點高度集中(防主力軋空)：不列入打黑K首選"
            elif bs >= 2 and chg_pct < -2.0:
                adv = "▽籌碼惡化(已跌)：波段避開 / 勿追低空"
            elif bs == 1:
                adv = "△籌碼微幅轉差：波段延後尾盤觀察"
            elif sms == 1:
                adv = "◇資減價穩：浮額沉澱偏多觀察"
            else:
                adv = "－中性觀望"

            stock_obj = {
                "c": code, "n": st["n"], "p": close_p, "chg": chg_pct, "v": vol,
                "vr1": vr1, "vr5": vr5, "vin": vin, "vtag": "🔥爆量點火" if vin else "－",
                "pin": pin, "ptag": "🏆帶量創高" if pin else "－",
                "ma_cnt": ma_cnt, "d60": d60,
                "bd": bd, "d1": d1, "d5": d5, "dd": dd, "sd": sd,
                "dt1": dt1, "dt5": dt5, "sdt": sdt,
                "m1": m1, "m5": m5, "sm": sm, "mc": mc,
                "mf1": mf1, "mf5": mf5, "smf": smf,
                "it5_amt": it5_amt, "sit": sit,
                "bs": bs, "sg": sg, "sit_buy": sit_buy, "sms": sms,
                "sc": sc, "adv": adv,
                "isBlackKPrime": bool(is_bk_prime),
                "bk_priority": bk_priority,
                "news_risk": []
            }
            return stock_obj, local_snipers

        print(f"⚡ 啟動 6 執行緒並行掃描 {len(scan_targets)} 檔近 5 日分點明細...")
        with ThreadPoolExecutor(max_workers=6) as ex:
            futures = {ex.submit(_scan_one_stock, st): st for st in scan_targets}
            for fut in as_completed(futures):
                try:
                    s_obj, snipers = fut.result()
                    if s_obj:
                        v7_stocks.append(s_obj)
                    if snipers:
                        event_sniper_picks.extend(snipers)
                except Exception:
                    pass
        print(f"✅ 並行分點掃描完成：共取得 {len(v7_stocks)} 檔完整籌碼（API 累計：{API_CALL_COUNT}）")

        black_k_top = sorted(
            [x for x in v7_stocks if x.get("isBlackKPrime")],
            key=lambda x: (-float(x.get("bk_priority", 0)), float(x.get("sc", 0)))
        )[:35]
        for item in black_k_top:
            risks = check_news_anti_trap(item["c"], item["n"])
            if item["chg"] >= 9.4 and "漲停" not in risks:
                risks.append("漲停")
            if risks:
                item["news_risk"] = risks
                item["isBlackKPrime"] = False
                print(f"🚨 新聞/漲停防雷標記：{item['c']} {item['n']} -> {risks}")

        event_sniper_picks.sort(key=lambda x: x["foreign_lots"])

        valid_chip_cnt = sum(1 for x in v7_stocks if abs(float(x.get("d1", 0))) > 0.001)
        is_v7_complete = len(v7_stocks) > 0 and (valid_chip_cnt / len(v7_stocks) >= 0.50)
        if is_v7_complete:
            active_v7 = v7_stocks
            v7_trade_date = actual_chip_date
        else:
            print(f"⚠️ 本次分點有效覆蓋率不足（{valid_chip_cnt}/{len(v7_stocks)}），保留前次完整籌碼資料不覆蓋。")
            active_v7 = existing_v7
            v7_trade_date = existing_v7_date or latest_date
    else:
        active_v7 = existing_v7
        v7_trade_date = existing_v7_date or latest_date

    # 15. 107 個自訂細產業類股強弱輪動 ＋ 建立個股細產業對照表 (供 S1/S2 強勢族群防軋空使用)
    sectors = existing_data.get("sectors", [])
    code_to_secs = existing_data.get("stock_sectors", {}) if isinstance(existing_data.get("stock_sectors"), dict) else {}
    rev_name_map = {v["n"]: k for k, v in stocks_map.items()}
    if os.path.exists(SECTOR_MAP_PATH):
        try:
            df_w_base = fetch_finmind("TaiwanStockPrice", start_date=week_ago_date, end_date=week_ago_date, ignore_budget=True)
            df_m_base = fetch_finmind("TaiwanStockPrice", start_date=month_ago_date, end_date=month_ago_date, ignore_budget=True)
            p_w_map = dict(zip(df_w_base["stock_id"], df_w_base["close"])) if not df_w_base.empty else {}
            p_m_map = dict(zip(df_m_base["stock_id"], df_m_base["close"])) if not df_m_base.empty else {}

            with open(SECTOR_MAP_PATH, "r", encoding="utf-8") as f:
                s_map = json.load(f)
            new_sectors = []
            raw_code_secs = {}
            sector_ret_map = {}

            for sec in s_map:
                sec_name = str(sec.get("name", "")).strip()
                d_rets, w_rets, m_rets = [], [], []
                for m in sec.get("members", []):
                    mc_code = str(m.get("c") or rev_name_map.get(m.get("n"), "") or "").strip()
                    if mc_code and sec_name:
                        lst = raw_code_secs.setdefault(mc_code, [])
                        if sec_name not in lst:
                            lst.append(sec_name)
                    if mc_code not in stocks_map:
                        continue
                    cur_p = stocks_map[mc_code]["p"]
                    d_rets.append(stocks_map[mc_code]["chg"])
                    wp = sfloat(p_w_map.get(mc_code))
                    if wp > 0:
                        w_rets.append((cur_p - wp) / wp * 100.0)
                    mp = sfloat(p_m_map.get(mc_code))
                    if mp > 0:
                        m_rets.append((cur_p - mp) / mp * 100.0)

                if d_rets:
                    avg_d = round(sum(d_rets) / len(d_rets), 2)
                    avg_w = round(sum(w_rets) / len(w_rets), 2) if w_rets else avg_d
                    avg_m = round(sum(m_rets) / len(m_rets), 2) if m_rets else None
                    new_sectors.append({"g": sec["g"], "n": sec_name, "d": avg_d, "w": avg_w, "m": avg_m, "q": None})
                    sector_ret_map[sec_name] = avg_d

            if new_sectors:
                sectors = new_sectors
            else:
                for s_it in sectors:
                    if s_it.get("n") and s_it.get("d") is not None:
                        sector_ret_map[str(s_it["n"]).strip()] = float(s_it["d"])

            # 若一檔個股橫跨多個細產業，依當日細產業漲幅由高到低排序，讓 sec 直接指向當日最強勢所屬族群
            if raw_code_secs:
                code_to_secs = {
                    c: sorted(s_list, key=lambda sn: sector_ret_map.get(sn, -999.0), reverse=True)
                    for c, s_list in raw_code_secs.items()
                }
        except Exception as e:
            print(f"⚠️ 細產業週月報酬計算警告: {e}")

    # 將細產業標籤補寫回 active_v7 與 event_sniper_picks（含沿用前日乾淨分點庫之情境）
    tagged_v7_cnt = 0
    for item in active_v7:
        c = str(item.get("c", "")).strip()
        secs = code_to_secs.get(c, [])
        item["secs"] = secs
        item["sec"] = secs[0] if secs else ""
        if secs:
            tagged_v7_cnt += 1
    for sp in event_sniper_picks:
        c = str(sp.get("c", "")).strip()
        secs = code_to_secs.get(c, [])
        sp["secs"] = secs
        sp["sec"] = secs[0] if secs else ""
    if code_to_secs:
        print(f"🏷️ 已完成細產業標籤對齊：全對照表 {len(code_to_secs)} 檔｜v7_stocks 已掛載 {tagged_v7_cnt}/{len(active_v7)} 檔")

    # 16. 單月營收全市場追蹤
    existing_rev = existing_data.get("monthly_revenue", {
        "target_ym": "",
        "latest_ann_date": "",
        "is_before_10th": now_tw.day <= 11,
        "total_reported": 0,
        "daily_new_ath": [],
        "daily_new_mom": [],
        "daily_new_yoy": [],
        "top_mom": [],
        "top_yoy": [],
        "stock_map": {}
    })
    monthly_revenue = fetch_sponsor_monthly_revenue(stocks_map, now_tw, existing_rev)

    # 17. 更新歷史選股 T+1 / T+3 真實績效自動追蹤榜
    pick_tracker = update_pick_performance_tracker(latest_date, stocks_map, active_v7, v7_trade_date)

    sd_breakout = sorted(
        [
            {"c": x["c"], "n": x["n"], "vol_chg": round((x["vr5"] - 1) * 100, 1), "p": x["p"], "ma5": x["p"], "amt_k": int(x["v"] * x["p"]), "ma20": x["p"]}
            for x in active_v7 if x.get("pin") == 1 and x.get("vr5", 1.0) > 1.5
        ],
        key=lambda item: item["vol_chg"],
        reverse=True
    )[:25] or existing_data.get("sd_breakout", [])

    sd_vol_red = sorted(
        [
            {"c": x["c"], "n": x["n"], "v": x["v"], "vol_chg": round((x["vr5"] - 1) * 100, 1), "open": x["p"], "p": x["p"], "amt_k": int(x["v"] * x["p"])}
            for x in active_v7 if x.get("vin") == 1 and x.get("chg", 0) > 3.0
        ],
        key=lambda item: item["vol_chg"],
        reverse=True
    )[:25] or existing_data.get("sd_vol_red", [])

    all_quotes = {
        k: {"n": v["n"], "p": v["p"], "chg": v["chg"], "v": v["v"], "vr1": vr1_map.get(k, 1.0), "vr5": vr5_map.get(k, 1.0)}
        for k, v in stocks_map.items()
    }

    payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "trade_date": latest_date,
        "v7_trade_date": v7_trade_date,
        "sniper_trade_date": latest_date if (actual_chip_date == latest_date) else existing_data.get("sniper_trade_date", ""),
        "market_summary": market_summary,
        "all_quotes": all_quotes,
        "v7_stocks": active_v7,
        "pick_tracker": pick_tracker,
        "event_sniper_picks": event_sniper_picks,
        "monthly_revenue": monthly_revenue,
        "m_top_all": m_top_liq,
        "m_top_liq": m_top_liq,
        "m_bot_liq": m_bot_liq,
        "sectors": sectors,
        "stock_sectors": code_to_secs,
        "inst_top": inst_top,
        "it_streak": it_streak,
        "it_fresh": it_fresh,
        "sd_breakout": sd_breakout,
        "sd_vol_red": sd_vol_red,
        "sd_high3m": existing_data.get("sd_high3m", []),
        "sd_vol_drop": existing_data.get("sd_vol_drop", []),
        "sd_short": sd_short_final
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"🎉 更新完成！大盤基準日: {latest_date} | 籌碼基準日: {v7_trade_date} | API總請求: {API_CALL_COUNT} / {FINMIND_HOURLY_QUOTA}")


if __name__ == "__main__":
    main()
