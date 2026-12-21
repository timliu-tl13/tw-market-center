import os
import sys
import json
import time
from glob import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
DASHBOARD_DATA_PATH = "public/market_dashboard_data.json"

BASE_5M_DIR = "data/stock_5m"
DAILY_DIR = os.path.join(BASE_5M_DIR, "daily")
MONTHLY_DIR = os.path.join(BASE_5M_DIR, "monthly")
UNIVERSE_CACHE_PATH = os.path.join(BASE_5M_DIR, "universe_meta.json")
PROGRESS_PATH = os.path.join(BASE_5M_DIR, "backfill_1y_progress.json")

CORE_PASSIVE_ETFS = {"0050", "0056", "006208", "00878", "00919", "00929", "00940", "00713"}


def _is_target_security(code):
    """收錄全市場 4 碼上市櫃普通股 ＋ 主動式 ETF (00xxxA / 004xxA) ＋ 核心市值/高息 ETF"""
    c = str(code or "").strip().upper()
    if len(c) == 4 and c.isdigit() and not c.startswith("00"):
        return True
    if c in CORE_PASSIVE_ETFS:
        return True
    if len(c) == 6 and c.startswith("00") and c.endswith("A") and c[2:5].isdigit():
        return True
    return False


def get_full_market_universe():
    """取得全市場標的與上市/上櫃 (twse/tpex) 屬性，避免 Yahoo 嘗試錯誤後綴浪費一半時間"""
    os.makedirs(BASE_5M_DIR, exist_ok=True)
    universe = {}

    try:
        params = {"dataset": "TaiwanStockInfo"}
        if FINMIND_TOKEN:
            params["token"] = FINMIND_TOKEN
        r = requests.get(FINMIND_URL, params=params, timeout=20).json()
        if r.get("msg") == "success" and r.get("data"):
            for row in r["data"]:
                cid = str(row.get("stock_id", "")).strip().upper()
                mtype = str(row.get("type", "")).strip().lower()
                if _is_target_security(cid) and mtype in ("twse", "tpex"):
                    universe[cid] = mtype
            if len(universe) >= 1500:
                with open(UNIVERSE_CACHE_PATH, "w", encoding="utf-8") as f:
                    json.dump(universe, f, ensure_ascii=False)
                return universe
    except Exception as e:
        print(f"⚠️ TaiwanStockInfo 查詢警告，改讀本地快取：{e}")

    if os.path.exists(UNIVERSE_CACHE_PATH):
        try:
            with open(UNIVERSE_CACHE_PATH, "r", encoding="utf-8") as f:
                universe = json.load(f)
            if universe:
                return universe
        except Exception:
            pass

    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            for cid, info in d.get("all_quotes", {}).items():
                c_up = str(cid).strip().upper()
                if _is_target_security(c_up):
                    mkt = "tpex" if str(info.get("m", "")).lower() in ("tpex", "otc", "two") else "both"
                    universe[c_up] = mkt
        except Exception:
            pass

    return universe


def _write_compact_parquet(df, out_path):
    if df.empty:
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    work = df[["code", "date", "time", "open", "high", "low", "close", "volume"]].copy()
    work = work.drop_duplicates(subset=["code", "date", "time"], keep="last").sort_values(["date", "code", "time"])
    work["code"] = work["code"].astype(str)
    work["date"] = work["date"].astype(str).str.slice(0, 10)
    work["time"] = work["time"].astype(str).str.slice(0, 5)
    for col in ["open", "high", "low", "close"]:
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float32")
    work["volume"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0).clip(lower=0).astype("int32")
    work = work.dropna(subset=["open", "high", "low", "close"])

    try:
        work.to_parquet(out_path, index=False, engine="pyarrow", compression="zstd")
    except Exception:
        work.to_parquet(out_path, index=False, compression="snappy")


def fetch_yahoo_5m_for_stock(code, mkt_type, range_str="5d"):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0"}
    if mkt_type == "twse":
        suffixes = [".TW"]
    elif mkt_type == "tpex":
        suffixes = [".TWO"]
    else:
        suffixes = [".TW", ".TWO"]

    for sfx in suffixes:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{code}{sfx}?interval=5m&range={range_str}"
        for attempt in range(2):
            try:
                r = requests.get(url, headers=headers, timeout=10)
                if r.status_code == 404:
                    break
                if r.status_code != 200:
                    time.sleep(0.4)
                    continue
                res = r.json().get("chart", {}).get("result", [])
                if not res:
                    break
                ts_list = res[0].get("timestamp") or []
                q_list = (res[0].get("indicators", {}).get("quote") or [{}])[0]
                if not ts_list or not q_list:
                    break

                dt_tw = pd.to_datetime(ts_list, unit="s") + pd.Timedelta(hours=8)
                sub = pd.DataFrame({
                    "code": code,
                    "date": dt_tw.strftime("%Y-%m-%d"),
                    "time": dt_tw.strftime("%H:%M"),
                    "open": q_list.get("open"),
                    "high": q_list.get("high"),
                    "low": q_list.get("low"),
                    "close": q_list.get("close"),
                    "volume": q_list.get("volume"),
                })
                sub = sub[(sub["time"] >= "09:00") & (sub["time"] <= "13:30")].dropna(subset=["close"])
                sub = sub[pd.to_numeric(sub["close"], errors="coerce") > 0]
                if not sub.empty:
                    return sub
            except Exception:
                time.sleep(0.3)
    return None


def compact_completed_months(now_tw):
    """每月 5 號過後，自動將上月以前的 daily 日檔合併封存為單一 monthly/YYYY-MM.parquet 並移除舊日檔"""
    os.makedirs(DAILY_DIR, exist_ok=True)
    os.makedirs(MONTHLY_DIR, exist_ok=True)
    curr_ym = now_tw.strftime("%Y-%m")
    prev_month_dt = (now_tw.replace(day=1) - timedelta(days=1))
    prev_ym = prev_month_dt.strftime("%Y-%m")

    daily_files = sorted(glob(os.path.join(DAILY_DIR, "*.parquet")))
    by_ym = {}
    for fp in daily_files:
        d_name = os.path.basename(fp).replace(".parquet", "")
        ym = d_name[:7]
        if ym == curr_ym:
            continue
        if ym == prev_ym and now_tw.day <= 5:
            continue
        by_ym.setdefault(ym, []).append(fp)

    for ym, f_list in by_ym.items():
        month_path = os.path.join(MONTHLY_DIR, f"{ym}.parquet")
        frames = []
        if os.path.exists(month_path):
            try:
                frames.append(pd.read_parquet(month_path))
            except Exception:
                pass
        for fp in f_list:
            try:
                frames.append(pd.read_parquet(fp))
            except Exception:
                pass
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            _write_compact_parquet(merged, month_path)
            size_mb = os.path.getsize(month_path) / (1024 * 1024)
            for fp in f_list:
                os.remove(fp)
            print(f"📦 已封存月檔 {month_path}（{len(merged):,} 列｜{size_mb:.2f} MB），並清理 {len(f_list)} 個零散日檔。")


def get_existing_dates():
    os.makedirs(DAILY_DIR, exist_ok=True)
    os.makedirs(MONTHLY_DIR, exist_ok=True)
    dates = {os.path.basename(p).replace(".parquet", "") for p in glob(os.path.join(DAILY_DIR, "*.parquet"))}
    for mp in glob(os.path.join(MONTHLY_DIR, "*.parquet")):
        try:
            mdf = pd.read_parquet(mp, columns=["date"])
            dates.update(mdf["date"].astype(str).unique().tolist())
        except Exception:
            pass
    return dates


def run_yahoo_collection(range_str="5d", force_overwrite_today=True):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    universe = get_full_market_universe()
    if not universe:
        print("⚠️ 無法取得全市場標的清單，中止 5m 收集。")
        return

    existing_dates = get_existing_dates()
    print(f"🚀 啟動全市場 {len(universe)} 檔個股＋主動式ETF 5分K收集 (range={range_str})...")

    frames = []
    ok_cnt = 0
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_yahoo_5m_for_stock, c, m, range_str): c for c, m in universe.items()}
        for idx, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            if res is not None and not res.empty:
                frames.append(res)
                ok_cnt += 1
            if idx % 400 == 0:
                print(f"  ⏳ 進度：{idx}/{len(universe)} 檔（成功取得 {ok_cnt} 檔）...")

    if not frames:
        print("⚠️ 本次未抓到任何有效 5 分 K 資料（可能逢休市或盤前）。")
        return

    all_df = pd.concat(frames, ignore_index=True)
    curr_ym = now_tw.strftime("%Y-%m")
    saved_days = 0

    for d_str, grp in all_df.groupby("date", sort=True):
        # 避免跨市場時區殘留少數異常列（全市場單日至少需有 300 檔有交易才視為正式交易日）
        if grp["code"].nunique() < 300:
            continue
        if (d_str in existing_dates) and not (force_overwrite_today and d_str == today_str):
            continue

        ym = str(d_str)[:7]
        if range_str == "60d" and ym < curr_ym:
            # 60天回補時，過去月份直接併入月檔，避免產生幾十個舊日檔
            m_path = os.path.join(MONTHLY_DIR, f"{ym}.parquet")
            if os.path.exists(m_path):
                old_m = pd.read_parquet(m_path)
                _write_compact_parquet(pd.concat([old_m, grp], ignore_index=True), m_path)
            else:
                _write_compact_parquet(grp, m_path)
        else:
            d_path = os.path.join(DAILY_DIR, f"{d_str}.parquet")
            _write_compact_parquet(grp, d_path)
        saved_days += 1
        print(f"  ✅ 已寫入 {d_str} 全市場 5分K：{grp['code'].nunique()} 檔 / {len(grp):,} 列")

    compact_completed_months(now_tw)
    print(f"🎉 收集完成！成功抓取 {ok_cnt} 檔，新增/更新 {saved_days} 個交易日。")


def run_finmind_1y_batch_backfill(batch_stocks=120):
    """選配：透過 FinMind TaiwanStockKBar (1分K聚合為5分K) 分批往前補齊 60 天前～過去 1 年資料"""
    if not FINMIND_TOKEN:
        print("⚠️ 未設定 FINMIND_TOKEN，無法執行 1 年分批回補。")
        return

    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_1y = (now_tw - timedelta(days=370)).strftime("%Y-%m-%d")
    end_cutoff = (now_tw - timedelta(days=55)).strftime("%Y-%m-%d")

    universe = get_full_market_universe()
    priority_codes = []
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                q_map = json.load(f).get("all_quotes", {})
            ranked = sorted(
                [c for c in universe if c in q_map],
                key=lambda k: float(q_map[k].get("p", 0) or 0) * float(q_map[k].get("v", 0) or 0),
                reverse=True
            )
            priority_codes.extend(ranked)
        except Exception:
            pass
    for c in sorted(universe.keys()):
        if c not in priority_codes:
            priority_codes.append(c)

    done_set = set()
    if os.path.exists(PROGRESS_PATH):
        try:
            with open(PROGRESS_PATH, "r", encoding="utf-8") as f:
                done_set = set(json.load(f).get("completed_codes", []))
        except Exception:
            done_set = set()

    todo = [c for c in priority_codes if c not in done_set][:batch_stocks]
    if not todo:
        print("🎉 全市場 1 年期 FinMind 5分K 回補已全數完成！")
        return

    print(f"📥 啟動 FinMind 1年5分K斷點回補（區間 {start_1y} ~ {end_cutoff}，本批 {len(todo)} 檔，已完成 {len(done_set)}/{len(priority_codes)}）...")
    month_buckets = {}
    quota_hit = False

    for code in todo:
        params = {
            "dataset": "TaiwanStockKBar",
            "data_id": code,
            "start_date": start_1y,
            "end_date": end_cutoff,
            "token": FINMIND_TOKEN
        }
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=30).json()
            msg = str(r.get("msg", ""))
            if "limit" in msg.lower():
                print("⏸️ 觸及 FinMind 每小時配額上限，先將已抓資料安全封存，下次自動接續！")
                quota_hit = True
                break
            rows = r.get("data") or []
            if rows:
                kdf = pd.DataFrame(rows)
                t_col = "minute" if "minute" in kdf.columns else "time"
                v_col = "Trading_Volume" if "Trading_Volume" in kdf.columns else "volume"
                if {"date", t_col, "open", "high", "low", "close"}.issubset(set(kdf.columns)) or {"date", t_col, "open", "max", "min", "close"}.issubset(set(kdf.columns)):
                    kdf = kdf.rename(columns={"max": "high", "min": "low", t_col: "time", v_col: "volume"})
                    kdf["dt"] = pd.to_datetime(kdf["date"].astype(str) + " " + kdf["time"].astype(str).str.slice(0, 5))
                    kdf = kdf.sort_values("dt")
                    for col in ["open", "high", "low", "close", "volume"]:
                        kdf[col] = pd.to_numeric(kdf.get(col, 0), errors="coerce")
                    # 將 1 分 K 對齊為 5 分 K
                    kdf["dt5"] = kdf["dt"].dt.floor("5min")
                    g5 = kdf.groupby("dt5", as_index=False).agg(
                        open=("open", "first"), high=("high", "max"),
                        low=("low", "min"), close=("close", "last"), volume=("volume", "sum")
                    )
                    g5["code"] = code
                    g5["date"] = g5["dt5"].dt.strftime("%Y-%m-%d")
                    g5["time"] = g5["dt5"].dt.strftime("%H:%M")
                    g5 = g5[(g5["time"] >= "09:00") & (g5["time"] <= "13:30")]
                    for ym, m_grp in g5.groupby(g5["date"].str.slice(0, 7)):
                        month_buckets.setdefault(ym, []).append(m_grp)
            done_set.add(code)
        except Exception as e:
            print(f"⚠️ {code} 回補異常略過：{e}")

    for ym, b_list in month_buckets.items():
        m_path = os.path.join(MONTHLY_DIR, f"{ym}.parquet")
        new_part = pd.concat(b_list, ignore_index=True)
        if os.path.exists(m_path):
            old_m = pd.read_parquet(m_path)
            _write_compact_parquet(pd.concat([old_m, new_part], ignore_index=True), m_path)
        else:
            _write_compact_parquet(new_part, m_path)

    with open(PROGRESS_PATH, "w", encoding="utf-8") as f:
        json.dump({"updated_at": now_tw.strftime("%Y-%m-%d %H:%M"), "completed_codes": sorted(list(done_set))}, f)
    print(f"✅ 本批回補存檔完成（累計完成 {len(done_set)}/{len(priority_codes)} 檔，配額中斷={quota_hit}）。")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "daily"
    if mode == "backfill_60d":
        run_yahoo_collection(range_str="60d", force_overwrite_today=True)
    elif mode == "backfill_1y_finmind":
        run_finmind_1y_batch_backfill(batch_stocks=120)
    else:
        run_yahoo_collection(range_str="5d", force_overwrite_today=True)
