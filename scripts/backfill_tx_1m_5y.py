import os
import time
from datetime import datetime, timedelta
import pandas as pd
import requests

PARQUET_1M_PATH = "data/tx_1m_5y.parquet"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
FINMIND_TOKEN = os.environ.get("FINMIND_TOKEN", "").strip()

START_YM = "2021-01"
END_DATE_FALLBACK = (datetime.utcnow() + timedelta(hours=8)).strftime("%Y-%m-%d")


def fetch_kbar_range(start_date, end_date, data_id="TX"):
    params = {
        "dataset": "TaiwanFuturesKBar",
        "data_id": data_id,
        "start_date": start_date,
        "end_date": end_date,
    }
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for attempt in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=60)
            data = r.json()
            if data.get("msg") == "success":
                return pd.DataFrame(data.get("data", []))
            msg = str(data.get("msg", ""))
            if "limit" in msg.lower():
                print(f"⏳ 觸發頻率保護，暫停 20 秒後重試（第 {attempt+1} 次）...")
                time.sleep(20)
                continue
            print(f"⚠️ {start_date}~{end_date} 回傳訊息: {msg}")
            return pd.DataFrame()
        except Exception as e:
            print(f"⚠️ {start_date}~{end_date} 請求異常 ({e})，2 秒後重試...")
            time.sleep(2)
    return pd.DataFrame()


def generate_month_ranges(start_ym, end_date_str):
    y, m = map(int, start_ym.split("-"))
    end_dt = datetime.strptime(end_date_str, "%Y-%m-%d")
    ranges = []
    while True:
        first_day = datetime(y, m, 1)
        if first_day > end_dt:
            break
        if m == 12:
            next_month = datetime(y + 1, 1, 1)
        else:
            next_month = datetime(y, m + 1, 1)
        last_day = min(next_month - timedelta(days=1), end_dt)
        ranges.append((first_day.strftime("%Y-%m-%d"), last_day.strftime("%Y-%m-%d")))
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return ranges


def main():
    os.makedirs(os.path.dirname(PARQUET_1M_PATH), exist_ok=True)
    if os.path.exists(PARQUET_1M_PATH):
        base_df = pd.read_parquet(PARQUET_1M_PATH)
        base_df["date_str"] = base_df["date"].astype(str).str.slice(0, 10)
        existing_ym = set(base_df["date_str"].str.slice(0, 7).unique())
        print(f"📂 載入現有快取：{len(base_df):,} 筆（區間 {base_df['date_str'].min()} ~ {base_df['date_str'].max()}）")
        base_df = base_df.drop(columns=["date_str"])
    else:
        base_df = pd.DataFrame()
        existing_ym = set()
        print("📂 尚未有本地快取，將從頭建立 data/tx_1m_5y.parquet")

    ranges = generate_month_ranges(START_YM, END_DATE_FALLBACK)
    dedup_cols = [c for c in ["date", "minute", "futures_id", "contract_date"] if c in base_df.columns] if not base_df.empty else ["date", "minute", "futures_id", "contract_date"]

    updated_any = False
    for s_date, e_date in ranges:
        ym = s_date[:7]
        # 若該月份已存在且不是最新月份，直接跳過（斷點續傳）
        if ym in existing_ym and ym != END_DATE_FALLBACK[:7]:
            print(f"⏭️ {ym} 已存在，跳過。")
            continue

        print(f"📡 抓取 TX 1分K：{s_date} ~ {e_date} ...")
        df_m = fetch_kbar_range(s_date, e_date, data_id="TX")
        if df_m.empty:
            print(f"   └ 無新資料，略過。")
            continue

        print(f"   └ 取得 {len(df_m):,} 筆，合併寫入快取...")
        base_df = pd.concat([base_df, df_m], ignore_index=True) if not base_df.empty else df_m
        use_dedup = [c for c in dedup_cols if c in base_df.columns]
        if use_dedup:
            base_df = base_df.drop_duplicates(subset=use_dedup, keep="last")
        base_df = base_df.sort_values([c for c in ["date", "minute", "contract_date"] if c in base_df.columns]).reset_index(drop=True)
        base_df.to_parquet(PARQUET_1M_PATH, index=False)
        existing_ym.add(ym)
        updated_any = True
        time.sleep(1.2)

    if updated_any or not base_df.empty:
        d_min = base_df["date"].astype(str).str.slice(0, 10).min()
        d_max = base_df["date"].astype(str).str.slice(0, 10).max()
        print(f"🎉 補齊完成！總筆數：{len(base_df):,} 筆｜涵蓋區間：{d_min} ~ {d_max}")


if __name__ == "__main__":
    main()
