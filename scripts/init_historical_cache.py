import os
import time
from datetime import datetime, timedelta
import requests
import pandas as pd

FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"

DATA_DIR = "data"
REV_CACHE_PATH = os.path.join(DATA_DIR, "monthly_revenue_5y.parquet")
TX_1M_CACHE_PATH = os.path.join(DATA_DIR, "tx_1m_5y.parquet")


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
            resp = requests.get(FINMIND_URL, params=params, timeout=45)
            data = resp.json()
            if data.get("msg") == "success":
                return pd.DataFrame(data.get("data", []))
            msg = str(data.get("msg", ""))
            if "limit" in msg.lower() or resp.status_code == 429:
                print("⏳ 觸及 FinMind 每小時請求上限，自動休眠 65 秒後無縫續傳...")
                time.sleep(65)
            else:
                print(f"⚠️ API 回傳訊息 ({dataset} {start_date}~{end_date}): {msg}")
                time.sleep(2)
        except Exception as e:
            print(f"⚠️ 連線重試 ({attempt+1}/5): {e}")
            time.sleep(3)
    return pd.DataFrame()


def month_ranges(start_dt, end_dt):
    """將起訖日期切分為逐月區間列表，支援斷點續傳"""
    ranges = []
    cur = datetime(start_dt.year, start_dt.month, 1)
    while cur <= end_dt:
        if cur.month == 12:
            nxt = datetime(cur.year + 1, 1, 1)
        else:
            nxt = datetime(cur.year, cur.month + 1, 1)
        seg_end = min(nxt - timedelta(days=1), end_dt)
        ranges.append((cur.strftime("%Y-%m-%d"), seg_end.strftime("%Y-%m-%d")))
        cur = nxt
    return ranges


def build_5y_monthly_revenue_cache(start_dt, end_dt):
    """全量下載並快取過去 5 年全市場單月營收數據"""
    print("==========================================")
    print("💰 開始建置【全市場 5 年單月營收】本地快取庫...")
    os.makedirs(DATA_DIR, exist_ok=True)

    existing_df = pd.DataFrame()
    if os.path.exists(REV_CACHE_PATH):
        try:
            existing_df = pd.read_parquet(REV_CACHE_PATH)
            print(f"📂 讀取到既有營收快取：{len(existing_df):,} 筆")
        except Exception:
            existing_df = pd.DataFrame()

    # 若已有快取，僅需從最後一筆公告日前 45 天開始補抓；否則從 5 年前開始逐季抓
    if not existing_df.empty and "date" in existing_df.columns:
        max_d = str(existing_df["date"].max())
        fetch_start = (datetime.strptime(max_d, "%Y-%m-%d") - timedelta(days=45)).strftime("%Y-%m-%d")
        print(f"🔄 增量補抓營收區間：{fetch_start} ～ {end_dt.strftime('%Y-%m-%d')}")
        new_df = fetch_finmind("TaiwanStockMonthRevenue", start_date=fetch_start, end_date=end_dt.strftime("%Y-%m-%d"))
        frames = [existing_df, new_df] if not new_df.empty else [existing_df]
    else:
        frames = []
        # 每次抓 6 個月，避免單次請求過大
        cur = start_dt
        while cur <= end_dt:
            seg_end = min(cur + timedelta(days=180), end_dt)
            s_str, e_str = cur.strftime("%Y-%m-%d"), seg_end.strftime("%Y-%m-%d")
            print(f"📥 下載全市場單月營收：{s_str} ～ {e_str} ...")
            part = fetch_finmind("TaiwanStockMonthRevenue", start_date=s_str, end_date=e_str)
            if not part.empty:
                frames.append(part)
            cur = seg_end + timedelta(days=1)
            time.sleep(0.5)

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
    print(f"✅ 【全市場 5 年單月營收】快取完成！共 {len(combined):,} 筆（檔案大小：{size_mb:.2f} MB）")


def build_5y_tx_1m_cache(start_dt, end_dt):
    """全量下載並快取過去 5 年台指期（TX）1 分 K 數據（逐月抓＋斷點續傳）"""
    print("==========================================")
    print("⚡ 開始建置【台指期 TX 5 年 1 分 K】本地快取庫...")
    os.makedirs(DATA_DIR, exist_ok=True)

    existing_df = pd.DataFrame()
    cached_months = set()
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            existing_df = pd.read_parquet(TX_1M_CACHE_PATH)
            if not existing_df.empty and "date" in existing_df.columns:
                existing_df["ym"] = existing_df["date"].astype(str).str[:7]
                # 排除最新一個月，確保當月未抓完的交易日會自動重抓補齊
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

            # 每抓完 3 個月就存檔一次，實現斷點續傳保護
            if idx % 3 == 0:
                temp_df = pd.concat(frames, ignore_index=True)
                dedup_cols = [c for c in ["date", "time", "contract_date", "trading_session"] if c in temp_df.columns]
                if dedup_cols:
                    temp_df = temp_df.drop_duplicates(subset=dedup_cols, keep="last")
                temp_df.to_parquet(TX_1M_CACHE_PATH, index=False, compression="snappy")
        time.sleep(0.4)

    if not frames:
        print("❌ 未取得任何台指期 1 分 K 資料（請確認 FinMind 帳號權限）。")
        return

    combined = pd.concat(frames, ignore_index=True)
    if "ym" in combined.columns:
        combined = combined.drop(columns=["ym"])
    dedup_cols = [c for c in ["date", "time", "contract_date", "trading_session"] if c in combined.columns]
    if dedup_cols:
        combined = combined.sort_values(dedup_cols).drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)

    combined.to_parquet(TX_1M_CACHE_PATH, index=False, compression="snappy")
    size_mb = os.path.getsize(TX_1M_CACHE_PATH) / (1024 * 1024)
    print(f"✅ 【台指期 TX 5 年 1 分 K】快取完成！共 {len(combined):,} 根 K 棒（檔案大小：{size_mb:.2f} MB）")


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = now_tw - timedelta(days=1850)
    build_5y_monthly_revenue_cache(start_5y, now_tw)
    build_5y_tx_1m_cache(start_5y, now_tw)
    print("🎉 所有 5 年期歷史冷資料快取建置完畢！")


if __name__ == "__main__":
    main()
