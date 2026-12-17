import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import pandas as pd
import requests

PARQUET_1M_PATH = "data/tx_1m_5y.parquet"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()

START_YM = "2022-01"
END_DATE_STR = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")
MAX_WORKERS = 6


def fetch_kbar_one_day(date_str, data_id="TX"):
    """TaiwanFuturesKBar 一次只能抓單日，不可帶 end_date"""
    params = {
        "dataset": "TaiwanFuturesKBar",
        "data_id": data_id,
        "start_date": date_str,
    }
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for attempt in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=30)
            data = r.json()
            if data.get("msg") == "success":
                return pd.DataFrame(data.get("data", []))
            msg = str(data.get("msg", ""))
            if "limit" in msg.lower():
                print(f"⏳ {date_str} 觸發頻率保護，暫停 15 秒後重試（第 {attempt+1} 次）...")
                time.sleep(15)
                continue
            return pd.DataFrame()
        except Exception:
            time.sleep(2)
    return pd.DataFrame()


def generate_month_weekdays(start_ym, end_date_str):
    """回傳 [(ym, [weekday_str, ...]), ...]"""
    y, m = map(int, start_ym.split("-"))
    end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
    result = []
    while True:
        first_day = datetime(y, m, 1)
        if first_day > end_dt:
            break
        next_month = datetime(y + 1, 1, 1) if m == 12 else datetime(y, m + 1, 1)
        last_day = min(next_month - timedelta(days=1), end_dt)

        days = []
        cur = first_day
        while cur <= last_day:
            if cur.weekday() < 5:  # 跳過六日
                days.append(cur.strftime("%Y-%m-%d"))
            cur += timedelta(days=1)

        result.append((first_day.strftime("%Y-%m"), days))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return result


def main():
    os.makedirs(os.path.dirname(PARQUET_1M_PATH), exist_ok=True)
    if os.path.exists(PARQUET_1M_PATH):
        base_df = pd.read_parquet(PARQUET_1M_PATH)
        date_series = base_df["date"].astype(str).str.slice(0, 10)
        existing_dates = set(date_series.unique())
        existing_ym = set(date_series.str.slice(0, 7).unique())
        print(f"📂 載入現有快取：{len(base_df):,} 筆（區間 {date_series.min()} ~ {date_series.max()}）")
    else:
        base_df = pd.DataFrame()
        existing_dates = set()
        existing_ym = set()
        print("📂 尚未有本地快取，將從頭建立 data/tx_1m_5y.parquet")

    month_groups = generate_month_weekdays(START_YM, END_DATE_STR)
    dedup_cols = ["date", "minute", "futures_id", "contract_date"]

    updated_any = False
    for ym, weekdays in month_groups:
        # 舊月份只要已有資料就跳過；最新月份只補缺的日期
        if ym in existing_ym and ym != END_DATE_STR[:7]:
            print(f"⏭️ {ym} 已存在，跳過。")
            continue

        todo_days = [d for d in weekdays if d not in existing_dates]
        if not todo_days:
            continue

        print(f"📡 並行抓取 {ym} TX 1分K（共 {len(todo_days)} 個平日）...")
        frames = []
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(fetch_kbar_one_day, d): d for d in todo_days}
            for fut in as_completed(futures):
                df_d = fut.result()
                if df_d is not None and not df_d.empty:
                    frames.append(df_d)

        if not frames:
            print(f"   └ {ym} 無新資料，略過。")
            continue

        df_m = pd.concat(frames, ignore_index=True)
        print(f"   └ 取得 {len(df_m):,} 筆，合併寫入快取...")
        base_df = pd.concat([base_df, df_m], ignore_index=True) if not base_df.empty else df_m
        use_dedup = [c for c in dedup_cols if c in base_df.columns]
        if use_dedup:
            base_df = base_df.drop_duplicates(subset=use_dedup, keep="last")
        sort_cols = [c for c in ["date", "minute", "contract_date"] if c in base_df.columns]
        if sort_cols:
            base_df = base_df.sort_values(sort_cols).reset_index(drop=True)
        base_df.to_parquet(PARQUET_1M_PATH, index=False)

        new_dates = df_m["date"].astype(str).str.slice(0, 10).unique()
        existing_dates.update(new_dates)
        existing_ym.add(ym)
        updated_any = True

    if updated_any or not base_df.empty:
        d_series = base_df["date"].astype(str).str.slice(0, 10)
        print(f"🎉 補齊完成！總筆數：{len(base_df):,} 筆｜涵蓋區間：{d_series.min()} ~ {d_series.max()}")


if __name__ == "__main__":
    main()
