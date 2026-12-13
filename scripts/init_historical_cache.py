import os
import time
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

DATA_DIR = "data"
REV_CACHE_PATH = os.path.join(DATA_DIR, "monthly_revenue_5y.parquet")
TX_1M_CACHE_PATH = os.path.join(DATA_DIR, "tx_1m_5y.parquet")
STOCK_INTRA_CACHE_PATH = os.path.join(DATA_DIR, "stock_intraday_2y.parquet")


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


def sint(val, default=0):
    return int(round(sfloat(val, default)))


def fetch_finmind(dataset, data_id="", start_date="", end_date=""):
    params = {"dataset": dataset, "start_date": start_date}
    if data_id:
        params["data_id"] = data_id
    if end_date:
        params["end_date"] = end_date
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for attempt in range(5):
        try:
            resp = requests.get(FINMIND_URL, params=params, timeout=50)
            data = resp.json()
            if data.get("msg") == "success":
                return pd.DataFrame(data.get("data", []))
            msg = str(data.get("msg", ""))
            if "limit" in msg.lower() or resp.status_code == 429:
                print("⏳ 觸及 FinMind 每小時請求上限，自動休眠 65 秒後無縫續傳...")
                time.sleep(65)
            else:
                return pd.DataFrame()
        except Exception as e:
            print(f"⚠️ 連線重試 ({attempt+1}/5): {e}")
            time.sleep(3)
    return pd.DataFrame()


def month_ranges(start_dt, end_dt):
    ranges = []
    cur = datetime(start_dt.year, start_dt.month, 1)
    while cur <= end_dt:
        nxt = datetime(cur.year + 1, 1, 1) if cur.month == 12 else datetime(cur.year, cur.month + 1, 1)
        seg_end = min(nxt - timedelta(days=1), end_dt)
        ranges.append((cur.strftime("%Y-%m-%d"), seg_end.strftime("%Y-%m-%d")))
        cur = nxt
    return ranges


def build_5y_monthly_revenue_cache(start_dt, end_dt):
    """1. 全量下載並快取過去 5 年全市場單月營收數據"""
    print("==========================================")
    print("💰 [1/3] 開始建置【全市場 5 年單月營收】本地快取庫...")
    os.makedirs(DATA_DIR, exist_ok=True)

    existing_df = pd.DataFrame()
    if os.path.exists(REV_CACHE_PATH):
        try:
            existing_df = pd.read_parquet(REV_CACHE_PATH)
            print(f"📂 讀取到既有營收快取：{len(existing_df):,} 筆")
        except Exception:
            existing_df = pd.DataFrame()

    if not existing_df.empty and "date" in existing_df.columns:
        max_d = str(existing_df["date"].max())
        fetch_start = (datetime.strptime(max_d, "%Y-%m-%d") - timedelta(days=45)).strftime("%Y-%m-%d")
        print(f"🔄 增量補抓營收區間：{fetch_start} ～ {end_dt.strftime('%Y-%m-%d')}")
        new_df = fetch_finmind("TaiwanStockMonthRevenue", start_date=fetch_start, end_date=end_dt.strftime("%Y-%m-%d"))
        frames = [existing_df, new_df] if not new_df.empty else [existing_df]
    else:
        frames = []
        cur = start_dt
        while cur <= end_dt:
            seg_end = min(cur + timedelta(days=180), end_dt)
            s_str, e_str = cur.strftime("%Y-%m-%d"), seg_end.strftime("%Y-%m-%d")
            print(f"📥 下載全市場單月營收：{s_str} ～ {e_str} ...")
            part = fetch_finmind("TaiwanStockMonthRevenue", start_date=s_str, end_date=e_str)
            if not part.empty:
                frames.append(part)
            cur = seg_end + timedelta(days=1)
            time.sleep(0.4)

    if not frames:
        print("❌ 未取得任何單月營收資料。")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined["stock_id"] = combined["stock_id"].astype(str).str.strip()
    combined["revenue"] = combined["revenue"].apply(sfloat)
    combined["revenue_year"] = combined["revenue_year"].apply(sint)
    combined["revenue_month"] = combined["revenue_month"].apply(sint)
    combined["date"] = combined["date"].astype(str).str.strip()
    combined = combined[combined["revenue"] > 0].copy()
    combined = combined.sort_values("date").drop_duplicates(
        subset=["stock_id", "revenue_year", "revenue_month"], keep="last"
    ).reset_index(drop=True)

    keep_cols = ["stock_id", "date", "revenue", "revenue_year", "revenue_month"]
    combined = combined[[c for c in keep_cols if c in combined.columns]]
    combined.to_parquet(REV_CACHE_PATH, index=False, compression="snappy")
    size_mb = os.path.getsize(REV_CACHE_PATH) / (1024 * 1024)
    print(f"✅ 【全市場 5 年單月營收】快取完成！共 {len(combined):,} 筆（{size_mb:.2f} MB）")


def build_5y_tx_1m_cache(start_dt, end_dt):
    """2. 全量下載並快取過去 5 年台指期（TX）1 分 K 數據"""
    print("==========================================")
    print("⚡ [2/3] 開始建置【台指期 TX 5 年 1 分 K】本地快取庫...")
    os.makedirs(DATA_DIR, exist_ok=True)

    existing_df = pd.DataFrame()
    cached_months = set()
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            existing_df = pd.read_parquet(TX_1M_CACHE_PATH)
            if not existing_df.empty and "date" in existing_df.columns:
                existing_df["ym"] = existing_df["date"].astype(str).str[:7]
                latest_ym = existing_df["ym"].max()
                cached_months = set(existing_df["ym"].unique()) - {latest_ym}
                print(f"📂 讀取到既有台指期 1 分 K 快取：{len(existing_df):,} 根（已完成 {len(cached_months)} 個完整月份）")
        except Exception:
            existing_df = pd.DataFrame()

    all_months = month_ranges(start_dt, end_dt)
    frames = [existing_df] if not existing_df.empty else []

    for idx, (m_start, m_end) in enumerate(all_months, 1):
        ym_tag = m_start[:7]
        if ym_tag in cached_months:
            continue

        print(f"📥 [{idx}/{len(all_months)}] 下載台指期 TX 1 分 K：{m_start} ～ {m_end} ...")
        part = fetch_finmind("TaiwanFuturesMinute", data_id="TX", start_date=m_start, end_date=m_end)
        if not part.empty:
            for col in ["open", "max", "min", "close", "volume"]:
                if col in part.columns:
                    part[col] = part[col].apply(sfloat)
            part = part[part["close"] > 0].copy()
            frames.append(part)

            if idx % 3 == 0:
                temp_df = pd.concat(frames, ignore_index=True)
                dedup_cols = [c for c in ["date", "time", "contract_date", "trading_session"] if c in temp_df.columns]
                if dedup_cols:
                    temp_df = temp_df.drop_duplicates(subset=dedup_cols, keep="last")
                temp_df.to_parquet(TX_1M_CACHE_PATH, index=False, compression="snappy")
        time.sleep(0.35)

    if not frames:
        print("❌ 未取得任何台指期 1 分 K 資料。")
        return

    combined = pd.concat(frames, ignore_index=True)
    if "ym" in combined.columns:
        combined = combined.drop(columns=["ym"])
    dedup_cols = [c for c in ["date", "time", "contract_date", "trading_session"] if c in combined.columns]
    if dedup_cols:
        combined = combined.sort_values(dedup_cols).drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)

    combined.to_parquet(TX_1M_CACHE_PATH, index=False, compression="snappy")
    size_mb = os.path.getsize(TX_1M_CACHE_PATH) / (1024 * 1024)
    print(f"✅ 【台指期 TX 5 年 1 分 K】快取完成！共 {len(combined):,} 根 K 棒（{size_mb:.2f} MB）")


def compress_1m_bars_to_snapshots(raw_1m_df, min_daily_lots=300):
    """將原始 1 分 K 濃縮為每日每檔 1 筆「日內微結構關鍵切面」，大幅壓縮體積並保留完整盤中路徑"""
    if raw_1m_df.empty:
        return pd.DataFrame()

    df = raw_1m_df.copy()
    df["code"] = df["stock_id"].astype(str).str.strip()
    df = df[(df["code"].str.len() == 4) & (~df["code"].str.startswith("00"))].copy()
    if df.empty:
        return pd.DataFrame()

    for col in ["open", "max", "min", "close", "volume"]:
        df[col] = df[col].apply(sfloat)
    df = df[df["close"] > 0].copy()
    df["t_str"] = df["time"].astype(str).str.slice(0, 5)

    rows = []
    for (d_str, code), grp in df.groupby(["date", "code"]):
        grp = grp.sort_values("t_str")
        tot_lots = float(grp["volume"].sum()) / 1000.0
        if tot_lots < min_daily_lots:
            continue

        open_p = float(grp["open"].iloc[0])
        close_p = float(grp["close"].iloc[-1])

        # 09:00 ~ 09:15 關鍵量價切面（用於驗證 09:15 預估量縮）
        g_0915 = grp[grp["t_str"] <= "09:15"]
        vol_0915_lots = round(float(g_0915["volume"].sum()) / 1000.0, 1) if not g_0915.empty else 0.0
        p_0915 = float(g_0915["close"].iloc[-1]) if not g_0915.empty else open_p

        g_0930 = grp[grp["t_str"] <= "09:30"]
        p_0930 = float(g_0930["close"].iloc[-1]) if not g_0930.empty else p_0915
        h_0930 = float(g_0930["max"].max()) if not g_0930.empty else open_p

        g_1000 = grp[grp["t_str"] <= "10:00"]
        p_1000 = float(g_1000["close"].iloc[-1]) if not g_1000.empty else p_0930

        g_1325 = grp[grp["t_str"] <= "13:25"]
        p_1325 = float(g_1325["close"].iloc[-1]) if not g_1325.empty else close_p

        # 09:15 進場後的盤中最高/最低（判斷是否先碰硬停損）
        g_after = grp[grp["t_str"] > "09:15"]
        if not g_after.empty:
            high_after_0915 = float(g_after["max"].max())
            low_after_0915 = float(g_after["min"].min())
        else:
            high_after_0915 = p_0915
            low_after_0915 = p_0915

        peak_idx = grp["max"].idxmax()
        peak_time = str(grp.loc[peak_idx, "t_str"])

        rows.append({
            "date": str(d_str),
            "code": code,
            "open": open_p,
            "p_0915": p_0915,
            "p_0930": p_0930,
            "p_1000": p_1000,
            "p_1325": p_1325,
            "close": close_p,
            "h_0930": h_0930,
            "high_after_0915": high_after_0915,
            "low_after_0915": low_after_0915,
            "peak_time": peak_time,
            "vol_0915_lots": vol_0915_lots,
            "vol_tot_lots": round(tot_lots, 1)
        })

    return pd.DataFrame(rows)


def build_2y_all_stocks_intraday_cache(start_2y_dt, end_dt, max_runtime_sec=5400):
    """3. 全市場活躍個股（日量>300張）近 2 年日內關鍵切面建庫（按日抓取全市場，支援斷點續傳）"""
    print("==========================================")
    print("🎯 [3/3] 開始建置【全市場活躍個股 2 年日內關鍵切面】本地快取庫...")
    os.makedirs(DATA_DIR, exist_ok=True)
    t_begin = time.time()

    existing_df = pd.DataFrame()
    done_dates = set()
    if os.path.exists(STOCK_INTRA_CACHE_PATH):
        try:
            existing_df = pd.read_parquet(STOCK_INTRA_CACHE_PATH)
            if not existing_df.empty and "date" in existing_df.columns:
                done_dates = set(existing_df["date"].astype(str).unique())
                print(f"📂 讀取到既有個股日內切面快取：{len(existing_df):,} 筆（已完成 {len(done_dates)} 個交易日）")
        except Exception:
            existing_df = pd.DataFrame()

    # 取得近 2 年所有真實交易日清單
    cal_df = fetch_finmind(
        "TaiwanStockPrice",
        data_id="2330",
        start_date=start_2y_dt.strftime("%Y-%m-%d"),
        end_date=end_dt.strftime("%Y-%m-%d")
    )
    if cal_df.empty:
        print("❌ 無法取得近 2 年交易日曆。")
        return

    trade_days = sorted(cal_df["date"].astype(str).unique().tolist())
    todo_days = [d for d in trade_days if d not in done_dates]
    print(f"📅 近 2 年共 {len(trade_days)} 個交易日，尚待處理 {len(todo_days)} 個交易日...")

    if not todo_days:
        print("✅ 所有交易日均已快取完成！")
        return

    # 先測試單日全市場 1 分 K 端點（TaiwanStockKBar 不帶 data_id）是否可用
    probe_df = fetch_finmind("TaiwanStockKBar", start_date=todo_days[-1], end_date=todo_days[-1])
    bulk_supported = not probe_df.empty and "stock_id" in probe_df.columns and probe_df["stock_id"].nunique() > 100

    frames = [existing_df] if not existing_df.empty else []

    if bulk_supported:
        print("🚀 偵測到支援「單日全市場 1 分 K 批次查詢」，將以高速模式全市場建庫！")
        for idx, d_str in enumerate(todo_days, 1):
            if time.time() - t_begin > max_runtime_sec:
                print("⏰ 接近單次執行時間安全上限，先儲存目前進度（下次執行自動從斷點接續）...")
                break

            raw_d = probe_df if d_str == todo_days[-1] else fetch_finmind("TaiwanStockKBar", start_date=d_str, end_date=d_str)
            snap_d = compress_1m_bars_to_snapshots(raw_d, min_daily_lots=300)
            if not snap_d.empty:
                frames.append(snap_d)

            if idx % 20 == 0 or idx == len(todo_days):
                print(f"📊 進度 [{idx}/{len(todo_days)}] 已完成至 {d_str}，正在寫入斷點快取...")
                temp_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="last")
                temp_df.to_parquet(STOCK_INTRA_CACHE_PATH, index=False, compression="snappy")
            time.sleep(0.25)
    else:
        # 若端點要求指定 data_id，自動切換為「全市場流動性 Top 800 活躍股」逐檔建庫（同樣支援斷點續傳）
        print("ℹ️ 切換為「流動性 Top 800 活躍股」逐檔建庫模式（支援自動斷點續傳）...")
        latest_d = trade_days[-1]
        p_all = fetch_finmind("TaiwanStockPrice", start_date=latest_d, end_date=latest_d)
        p_all["code"] = p_all["stock_id"].astype(str).str.strip()
        p_all["vol"] = p_all["Trading_Volume"].apply(sfloat)
        p_all = p_all[(p_all["code"].str.len() == 4) & (~p_all["code"].str.startswith("00"))].sort_values("vol", ascending=False)
        top_codes = p_all["code"].head(800).tolist()

        done_codes = set(existing_df["code"].unique()) if (not existing_df.empty and "code" in existing_df.columns) else set()
        todo_codes = [c for c in top_codes if c not in done_codes]
        print(f"📋 Top 800 活躍股尚待建庫：{len(todo_codes)} 檔")

        s_str, e_str = trade_days[0], trade_days[-1]
        for idx, code in enumerate(todo_codes, 1):
            if time.time() - t_begin > max_runtime_sec:
                print("⏰ 接近單次執行時間安全上限，先儲存目前進度（下次執行自動從斷點接續）...")
                break
            raw_c = fetch_finmind("TaiwanStockKBar", data_id=code, start_date=s_str, end_date=e_str)
            snap_c = compress_1m_bars_to_snapshots(raw_c, min_daily_lots=200)
            if not snap_c.empty:
                frames.append(snap_c)

            if idx % 25 == 0 or idx == len(todo_codes):
                print(f"📊 進度 [{idx}/{len(todo_codes)}] 已完成個股 {code}，寫入斷點快取...")
                temp_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="last")
                temp_df.to_parquet(STOCK_INTRA_CACHE_PATH, index=False, compression="snappy")
            time.sleep(0.2)

    if frames:
        final_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["date", "code"], keep="last")
        final_df = final_df.sort_values(["date", "code"]).reset_index(drop=True)
        final_df.to_parquet(STOCK_INTRA_CACHE_PATH, index=False, compression="snappy")
        size_mb = os.path.getsize(STOCK_INTRA_CACHE_PATH) / (1024 * 1024)
        print(f"✅ 【全市場活躍個股 2 年日內關鍵切面】快取完成！共 {len(final_df):,} 筆（{size_mb:.2f} MB）")


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = now_tw - timedelta(days=1850)
    start_2y = now_tw - timedelta(days=740)

    build_5y_monthly_revenue_cache(start_5y, now_tw)
    build_5y_tx_1m_cache(start_5y, now_tw)
    build_2y_all_stocks_intraday_cache(start_2y, now_tw, max_runtime_sec=5400)
    print("🎉 歷史冷資料快取任務執行完畢！")


if __name__ == "__main__":
    main()
