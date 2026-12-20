import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    FINMIND_TOKEN,
    FINMIND_URL,
    TX_1M_CACHE_PATH,
    sfloat,
    fetch_finmind,
    calc_risk_metrics,
    evaluate_strategy_tier,
    send_telegram_text
)

TSMC_CODE = "2330"
TECH_EX_TSMC = ["2317", "2454", "2308", "2382", "3711", "3231"]
FIN_CORE = ["2881", "2882", "2891"]
CORE_10_CODES = [TSMC_CODE] + TECH_EX_TSMC + FIN_CORE

KBAR5M_DIR = "data/kbar5m"
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"

# Sponsor 方案 6,000 次/小時：單輪上限 3,200 次（TX 1m 已補滿，此後每輪可專心補 ~320 個交易日）
MAX_API_CALLS_PER_RUN = 3200
DEFAULT_LOOKBACK_YEARS = 3  # 優先補滿近 3 年 (2024~2026) 電金權值 5 分 K

API_CALLS = 0
QUOTA_EXHAUSTED = False
LAST_API_ERROR = ""
API_LOCK = threading.Lock()


def fetch_finmind_kbar(dataset, data_id, trade_date, period=None, include_end_date=False):
    """單日分 K 查詢（含詳細錯誤紀錄、執行緒安全計次與 402 限流熔斷）"""
    global API_CALLS, QUOTA_EXHAUSTED, LAST_API_ERROR
    with API_LOCK:
        if QUOTA_EXHAUSTED or API_CALLS >= MAX_API_CALLS_PER_RUN:
            return pd.DataFrame(), True
        API_CALLS += 1

    params = {
        "dataset": dataset,
        "data_id": data_id,
        "start_date": trade_date,
    }
    if include_end_date:
        params["end_date"] = trade_date
    if period is not None:
        params["period"] = period
    if FINMIND_TOKEN:
        params["token"] = FINMIND_TOKEN

    for attempt in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, timeout=30)
            if r.status_code == 402:
                with API_LOCK:
                    QUOTA_EXHAUSTED = True
                    LAST_API_ERROR = f"HTTP 402: {r.text[:160]}"
                print("⛔ FinMind 回應 HTTP 402（每小時配額已達上限），立即停止抓取並保存目前進度。")
                return pd.DataFrame(), True
            js = r.json()
            if js.get("msg") == "success":
                return pd.DataFrame(js.get("data", [])), False
            msg = str(js.get("msg", ""))
            low_msg = msg.lower()
            with API_LOCK:
                LAST_API_ERROR = f"HTTP {r.status_code} | msg={msg[:160]}"
            if "sponsor" in low_msg or "level" in low_msg or "permission" in low_msg:
                with API_LOCK:
                    QUOTA_EXHAUSTED = True
                print(f"⛔ FinMind 權限提示：{msg}")
                return pd.DataFrame(), True
            if "limit" in low_msg or "quota" in low_msg or r.status_code == 429:
                print(f"⚠️ FinMind 暫時限流 ({msg})，暫停 15 秒後重試...")
                time.sleep(15)
                continue
            return pd.DataFrame(), False
        except Exception as e:
            with API_LOCK:
                LAST_API_ERROR = str(e)
            time.sleep(2 * (attempt + 1))
    return pd.DataFrame(), False


def _clean_tx_1m_frame(raw_df):
    """標準化台指期 1 分 K 欄位，過濾跨月價差單，每日僅保留單一近月主力合約並壓縮資料型別"""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["date", "time", "contract_date", "open", "max", "min", "close", "volume"])

    df = raw_df.copy()
    rename_map = {}
    for c in df.columns:
        cl = str(c).lower().strip()
        if cl in ("minute", "kbar_time") and "time" not in df.columns:
            rename_map[c] = "time"
        elif cl == "high" and "max" not in df.columns:
            rename_map[c] = "max"
        elif cl == "low" and "min" not in df.columns:
            rename_map[c] = "min"
        elif cl == "trading_volume" and "volume" not in df.columns:
            rename_map[c] = "volume"
    if rename_map:
        df = df.rename(columns=rename_map)

    if "max" not in df.columns and "high" in df.columns:
        df["max"] = df["high"]
    if "min" not in df.columns and "low" in df.columns:
        df["min"] = df["low"]

    req = {"date", "time", "open", "max", "min", "close"}
    if not req.issubset(set(df.columns)):
        return pd.DataFrame(columns=["date", "time", "contract_date", "open", "max", "min", "close", "volume"])

    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["time"] = df["time"].astype(str).str.strip().str.slice(0, 8)
    if "volume" not in df.columns:
        df["volume"] = 0
    if "contract_date" not in df.columns:
        df["contract_date"] = ""
    else:
        df["contract_date"] = df["contract_date"].astype(str).str.strip()
        df = df[~df["contract_date"].str.contains("/") & (df["contract_date"].str.len() <= 6)].copy()

    for col in ["open", "max", "min", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["open", "max", "min", "close"])
    df = df[df["close"] > 0].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "time", "contract_date", "open", "max", "min", "close", "volume"])

    if df["contract_date"].nunique() > 1:
        t5 = df["time"].str.slice(0, 5)
        day_mask = (t5 >= "08:45") & (t5 <= "13:45")
        vol_base = df[day_mask] if day_mask.any() else df
        dom_map = (
            vol_base.groupby(["date", "contract_date"])["volume"].sum()
            .reset_index()
            .sort_values(["date", "volume", "contract_date"], ascending=[True, False, True])
            .drop_duplicates("date", keep="first")
            .set_index("date")["contract_date"]
        )
        missing_dates = set(df["date"].unique()) - set(dom_map.index)
        if missing_dates:
            sub_m = df[df["date"].isin(missing_dates)]
            dom_extra = (
                sub_m.groupby(["date", "contract_date"])["volume"].sum()
                .reset_index()
                .sort_values(["date", "volume", "contract_date"], ascending=[True, False, True])
                .drop_duplicates("date", keep="first")
                .set_index("date")["contract_date"]
            )
            dom_map = pd.concat([dom_map, dom_extra])
        df = df[df["contract_date"] == df["date"].map(dom_map)].copy()

    df = df.sort_values(["date", "time"]).drop_duplicates(["date", "time"], keep="last")
    df["open"] = df["open"].astype(np.float32)
    df["max"] = df["max"].astype(np.float32)
    df["min"] = df["min"].astype(np.float32)
    df["close"] = df["close"].astype(np.float32)
    df["volume"] = df["volume"].fillna(0).clip(lower=0).astype(np.int32)
    return df[["date", "time", "contract_date", "open", "max", "min", "close", "volume"]].reset_index(drop=True)


def sync_tx_1m_cache(trade_dates_5y):
    """載入並增量補齊 tx_1m_5y.parquet 至最新交易日"""
    existing = pd.DataFrame()
    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            raw_old = pd.read_parquet(TX_1M_CACHE_PATH)
            old_mb = os.path.getsize(TX_1M_CACHE_PATH) / (1024 * 1024)
            existing = _clean_tx_1m_frame(raw_old)
            print(
                f"📂 載入既有台指期 1 分 K：{existing['date'].nunique()} 日 / {len(existing):,} 筆"
                f"（{existing['date'].min()} ~ {existing['date'].max()}，{old_mb:.2f} MB）"
            )
        except Exception as e:
            print(f"⚠️ 讀取既有 {TX_1M_CACHE_PATH} 失敗，將重建：{e}")

    have_dates = set(existing["date"].unique()) if not existing.empty else set()
    missing_dates = [d for d in reversed(trade_dates_5y) if d not in have_dates]
    print(f"📥 台指期 1 分 K 待補日期：{len(missing_dates)} 個交易日...")

    new_chunks = []
    if missing_dates:
        def _fetch_tx_day(d_str):
            df_d, stopped = fetch_finmind_kbar("TaiwanFuturesKBar", "TX", d_str, period=None, include_end_date=True)
            if df_d.empty:
                return None, stopped
            return _clean_tx_1m_frame(df_d), stopped

        with ThreadPoolExecutor(max_workers=6) as ex:
            batch_size = 60
            for i in range(0, len(missing_dates), batch_size):
                if QUOTA_EXHAUSTED or API_CALLS >= MAX_API_CALLS_PER_RUN:
                    break
                batch = missing_dates[i:i + batch_size]
                futs = {ex.submit(_fetch_tx_day, d): d for d in batch}
                got_cnt = 0
                for fut in as_completed(futs):
                    try:
                        res_df, _ = fut.result()
                        if res_df is not None and not res_df.empty:
                            new_chunks.append(res_df)
                            got_cnt += 1
                    except Exception:
                        pass
                print(f"   ✓ TX 1m 批次 {i+1}~{min(i+batch_size, len(missing_dates))}：補得 {got_cnt} 日（API 累計 {API_CALLS}）")

    if new_chunks:
        add_df = pd.concat(new_chunks, ignore_index=True)
        merged = pd.concat([existing, add_df], ignore_index=True) if not existing.empty else add_df
        merged = merged.sort_values(["date", "time"]).drop_duplicates(["date", "time"], keep="last").reset_index(drop=True)
        os.makedirs(os.path.dirname(TX_1M_CACHE_PATH), exist_ok=True)
        merged.to_parquet(TX_1M_CACHE_PATH, index=False, compression="snappy")
        new_mb = os.path.getsize(TX_1M_CACHE_PATH) / (1024 * 1024)
        print(
            f"✅ 台指期 1 分 K 快取已更新：{TX_1M_CACHE_PATH}"
            f"（共 {merged['date'].nunique()} 日 / {len(merged):,} 筆 / {new_mb:.2f} MB）"
        )
        return merged

    return existing


def _clean_stock_5m_day(raw_df, code, trade_date):
    """清洗單檔單日個股分 K 並無損合成標準 5 分 K（相容 minute/time/datetime 欄位，僅保留 09:00~13:30）"""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=["date", "time", "code", "open", "max", "min", "close", "volume"])

    df = raw_df.copy()
    col_lower_map = {str(c).lower().strip(): c for c in df.columns}
    if "time" not in df.columns:
        if "minute" in col_lower_map:
            df = df.rename(columns={col_lower_map["minute"]: "time"})
        elif "kbar_time" in col_lower_map:
            df = df.rename(columns={col_lower_map["kbar_time"]: "time"})
        elif "date" in col_lower_map:
            d_sample = str(df[col_lower_map["date"]].iloc[0])
            if " " in d_sample:
                df["time"] = df[col_lower_map["date"]].astype(str).str.split(" ").str[-1]

    if "max" not in df.columns and "high" in col_lower_map:
        df = df.rename(columns={col_lower_map["high"]: "max"})
    if "min" not in df.columns and "low" in col_lower_map:
        df = df.rename(columns={col_lower_map["low"]: "min"})
    if "volume" not in df.columns and "trading_volume" in col_lower_map:
        df = df.rename(columns={col_lower_map["trading_volume"]: "volume"})

    req = {"time", "open", "max", "min", "close"}
    if not req.issubset(set(df.columns)):
        return pd.DataFrame(columns=["date", "time", "code", "open", "max", "min", "close", "volume"])

    df["time"] = df["time"].astype(str).str.strip().str.slice(0, 5)
    df = df[(df["time"] >= "09:00") & (df["time"] <= "13:30")].copy()
    if df.empty:
        return pd.DataFrame(columns=["date", "time", "code", "open", "max", "min", "close", "volume"])

    for col in ["open", "max", "min", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0) if "volume" in df.columns else 0
    df = df.dropna(subset=["open", "max", "min", "close"])
    df = df[df["close"] > 0].sort_values("time").drop_duplicates("time", keep="last")
    if df.empty:
        return pd.DataFrame(columns=["date", "time", "code", "open", "max", "min", "close", "volume"])

    # 統一以每 5 分鐘起點 (09:00, 09:05, ...) 聚合，確保原生 1 分 K 或 5 分 K 結構完全一致
    hh = df["time"].str.slice(0, 2).astype(int)
    mm = (df["time"].str.slice(3, 5).astype(int) // 5) * 5
    df["bucket"] = hh.astype(str).str.zfill(2) + ":" + mm.astype(str).str.zfill(2)
    df = df.groupby("bucket", as_index=False).agg(
        open=("open", "first"),
        max=("max", "max"),
        min=("min", "min"),
        close=("close", "last"),
        volume=("volume", "sum")
    ).rename(columns={"bucket": "time"})

    df["date"] = str(trade_date)
    df["code"] = str(code)
    df["open"] = df["open"].astype(np.float32)
    df["max"] = df["max"].astype(np.float32)
    df["min"] = df["min"].astype(np.float32)
    df["close"] = df["close"].astype(np.float32)
    df["volume"] = df["volume"].fillna(0).clip(lower=0).astype(np.int32)
    return df[["date", "time", "code", "open", "max", "min", "close", "volume"]].reset_index(drop=True)


def probe_stock_kbar_params(probe_date):
    """啟動前以 2330 實測 1 次，確認 TaiwanStockKBar 有效參數組合，失敗即印出診斷並中止，絕不空轉浪費額度"""
    candidates = [
        ("原生1m(無period/無end_date)", None, False),
        ("原生1m(帶end_date)", None, True),
        ("period='5m'(無end_date)", "5m", False),
    ]
    for label, p_val, inc_end in candidates:
        raw_df, stopped = fetch_finmind_kbar("TaiwanStockKBar", TSMC_CODE, probe_date, period=p_val, include_end_date=inc_end)
        if not raw_df.empty:
            cleaned = _clean_stock_5m_day(raw_df, TSMC_CODE, probe_date)
            print(
                f"🔍 [探測成功] TaiwanStockKBar {label} ({probe_date})：原始 {len(raw_df)} 筆"
                f"｜欄位 {list(raw_df.columns)} ➔ 合成 5m 共 {len(cleaned)} 棒"
            )
            if not cleaned.empty:
                return p_val, inc_end, True
            else:
                print(f"⚠️ 原始資料非空但清洗後為 0 筆，首筆範例：{raw_df.iloc[0].to_dict()}")
        else:
            print(f"⚠️ [探測失敗] TaiwanStockKBar {label} ({probe_date})：{LAST_API_ERROR or '回傳空陣列'}")
        if stopped:
            break
    return None, False, False


def sync_core_5m_cache(target_dates):
    """按年份分檔增量建置 10 大電金權值 5 分 K（內建啟動探測＋連續失敗熔斷，滿額即安全存檔）"""
    os.makedirs(KBAR5M_DIR, exist_ok=True)
    years = sorted({d[:4] for d in target_dates}, reverse=True)

    year_frames = {}
    existing_pairs = set()
    for yr in years:
        p = os.path.join(KBAR5M_DIR, f"core_5m_{yr}.parquet")
        if os.path.exists(p):
            try:
                ydf = pd.read_parquet(p)
                if not ydf.empty:
                    year_frames[yr] = ydf
                    pairs = set(zip(ydf["date"].astype(str), ydf["code"].astype(str)))
                    existing_pairs.update(pairs)
                    print(f"📂 載入 {yr} 年權值 5 分 K：{ydf['date'].nunique()} 日 / {len(ydf):,} 筆")
            except Exception as e:
                print(f"⚠️ 讀取 {p} 失敗：{e}")

    pending_days = []
    for d in reversed(target_dates):
        missing_codes = [c for c in CORE_10_CODES if (d, c) not in existing_pairs]
        if missing_codes:
            pending_days.append((d, missing_codes))

    total_missing_calls = sum(len(cs) for _, cs in pending_days)
    print(f"📥 10 大電金權值 5 分 K 待補：{len(pending_days)} 個交易日（共 {total_missing_calls} 次請求，本輪剩餘額度 {max(0, MAX_API_CALLS_PER_RUN - API_CALLS)}）")

    new_by_year = {yr: [] for yr in years}
    completed_days_this_run = 0

    if pending_days and (not QUOTA_EXHAUSTED) and (MAX_API_CALLS_PER_RUN - API_CALLS >= 15):
        probe_date = pending_days[0][0]
        use_period, use_end_date, probe_ok = probe_stock_kbar_params(probe_date)
        if not probe_ok:
            print(f"❌ TaiwanStockKBar 探測未通過（最後訊息：{LAST_API_ERROR}），立即中止抓取以保護 API 額度。")
        else:
            consec_empty_days = 0
            for d_str, miss_codes in pending_days:
                with API_LOCK:
                    remain = MAX_API_CALLS_PER_RUN - API_CALLS
                    if QUOTA_EXHAUSTED or remain < len(miss_codes):
                        print(f"⏸️ 本輪 API 額度已達安全上限 ({API_CALLS}/{MAX_API_CALLS_PER_RUN})，暫停抓取並進入現有年份回測。")
                        break

                yr = d_str[:4]
                day_parts = []
                with ThreadPoolExecutor(max_workers=5) as ex:
                    futs = {
                        ex.submit(fetch_finmind_kbar, "TaiwanStockKBar", c, d_str, use_period, use_end_date): c
                        for c in miss_codes
                    }
                    for fut in as_completed(futs):
                        c = futs[fut]
                        try:
                            raw_c, _ = fut.result()
                            cleaned_c = _clean_stock_5m_day(raw_c, c, d_str)
                            if not cleaned_c.empty:
                                day_parts.append(cleaned_c)
                        except Exception:
                            pass

                if day_parts:
                    consec_empty_days = 0
                    new_by_year.setdefault(yr, []).extend(day_parts)
                    completed_days_this_run += 1
                    if completed_days_this_run % 20 == 0 or completed_days_this_run == 1:
                        print(f"   ✓ 本輪已補齊 {completed_days_this_run} 個交易日（最新完成：{d_str}，取得 {len(day_parts)}/10 檔｜API 累計 {API_CALLS}）")
                else:
                    consec_empty_days += 1
                    print(f"   ⚠️ {d_str} 未取得任何 5m 資料（連續 {consec_empty_days} 日空值｜最後錯誤：{LAST_API_ERROR}）")
                    if consec_empty_days >= 5:
                        print("⛔ 連續 5 個交易日皆無回傳資料，觸發保護熔斷並提前存檔。")
                        break

                if QUOTA_EXHAUSTED:
                    break

    all_frames = []
    for yr in sorted(set(list(year_frames.keys()) + list(new_by_year.keys()))):
        parts = []
        if yr in year_frames and not year_frames[yr].empty:
            parts.append(year_frames[yr])
        if yr in new_by_year and new_by_year[yr]:
            parts.append(pd.concat(new_by_year[yr], ignore_index=True))
        if not parts:
            continue
        merged_y = pd.concat(parts, ignore_index=True)
        merged_y = merged_y.sort_values(["date", "code", "time"]).drop_duplicates(["date", "code", "time"], keep="last").reset_index(drop=True)
        out_p = os.path.join(KBAR5M_DIR, f"core_5m_{yr}.parquet")
        if yr in new_by_year and new_by_year[yr]:
            merged_y.to_parquet(out_p, index=False, compression="snappy")
            mb = os.path.getsize(out_p) / (1024 * 1024)
            print(f"💾 已存檔 {out_p}：{merged_y['date'].nunique()} 日 / {len(merged_y):,} 筆 / {mb:.2f} MB")
        all_frames.append(merged_y)

    if not all_frames:
        return pd.DataFrame()
    return pd.concat(all_frames, ignore_index=True).sort_values(["date", "code", "time"]).reset_index(drop=True)


def simulate_tx_1m_intraday_trade(day_tx_1m, entry_time_str, direction, sl_pts, be_trig, trail_trig, trail_back, cost_pts=6.0):
    """嚴格無未來函數之台指期 1 分 K 逐棒撮合引擎（09:16/09:31 開盤進，13:30 平倉）"""
    sub = day_tx_1m[(day_tx_1m["t5"] >= entry_time_str) & (day_tx_1m["t5"] <= "13:30")]
    if len(sub) < 10:
        return None

    is_long = (direction == "long")
    opens = sub["open"].to_numpy(dtype=float)
    highs = sub["max"].to_numpy(dtype=float)
    lows = sub["min"].to_numpy(dtype=float)
    closes = sub["close"].to_numpy(dtype=float)

    entry_p = float(opens[0])
    cur_sl = float(sl_pts)
    best_prof = 0.0
    exit_raw = None

    for idx in range(len(opens)):
        op_pnl = (opens[idx] - entry_p) if is_long else (entry_p - opens[idx])
        if idx > 0 and op_pnl <= -cur_sl:
            exit_raw = op_pnl
            break

        worst_pnl = (lows[idx] - entry_p) if is_long else (entry_p - highs[idx])
        if worst_pnl <= -cur_sl:
            exit_raw = -cur_sl
            break

        best_pnl = (highs[idx] - entry_p) if is_long else (entry_p - lows[idx])
        if best_pnl > best_prof:
            best_prof = best_pnl
            if be_trig is not None and best_prof >= be_trig:
                cur_sl = min(cur_sl, -15.0)
            if trail_trig is not None and trail_back is not None and best_prof >= trail_trig:
                locked = best_prof - trail_back
                cur_sl = min(cur_sl, -locked)

    if exit_raw is None:
        exit_raw = (closes[-1] - entry_p) if is_long else (entry_p - closes[-1])

    return round(float(exit_raw - cost_pts), 1)


def build_intraday_feature_table(tx_1m_df, core_5m_df):
    """嚴格因果組裝 09:15 (採用 <09:15 完棒) 與 09:30 (採用 <09:30 完棒) 電金權值微結構特徵表"""
    tx = tx_1m_df.copy()
    tx["t5"] = tx["time"].astype(str).str.slice(0, 5)
    tx_day = tx[(tx["t5"] >= "08:45") & (tx["t5"] <= "13:45")].sort_values(["date", "t5"]).copy()

    tx_daily = tx_day.groupby("date", as_index=False).agg(
        day_open=("open", "first"),
        day_max=("max", "max"),
        day_min=("min", "min"),
        day_close=("close", "last")
    ).sort_values("date").reset_index(drop=True)
    tx_daily["prev_tx_close"] = tx_daily["day_close"].shift(1)
    tx_daily["tx_gap_pct"] = (tx_daily["day_open"] - tx_daily["prev_tx_close"]) / tx_daily["prev_tx_close"] * 100.0
    tx_daily["day_range"] = tx_daily["day_max"] - tx_daily["day_min"]
    tx_daily["prev_atr3_pts"] = tx_daily["day_range"].rolling(3, min_periods=1).mean().shift(1).fillna(220.0)
    tx_daily_map = tx_daily.set_index("date").to_dict("index")

    tx_day_groups = {d: grp for d, grp in tx_day.groupby("date", sort=False)}
    s5 = core_5m_df.copy()
    s5["t5"] = s5["time"].astype(str).str.slice(0, 5)
    s5_groups = {d: grp for d, grp in s5.groupby("date", sort=False)}

    common_dates = sorted(set(tx_day_groups.keys()) & set(s5_groups.keys()))
    rows = []

    for d in common_dates:
        td_info = tx_daily_map.get(d)
        if not td_info or pd.isna(td_info.get("prev_tx_close")):
            continue
        tx_g = tx_day_groups[d]
        st_g = s5_groups[d]
        if st_g["code"].nunique() < 8:
            continue

        tx_pre15 = tx_g[tx_g["t5"] < "09:15"]
        tx_pre30 = tx_g[tx_g["t5"] < "09:30"]
        if len(tx_pre15) < 15 or len(tx_pre30) < 30:
            continue

        tx_0845_op = float(tx_pre15["open"].iloc[0])
        tx_0914_cl = float(tx_pre15["close"].iloc[-1])
        tx_0929_cl = float(tx_pre30["close"].iloc[-1])
        orb15_lo = float(tx_pre15["min"].min())
        orb15_hi = float(tx_pre15["max"].max())

        def _calc_stock_snap(cutoff_t):
            sub_s = st_g[st_g["t5"] < cutoff_t]
            if sub_s.empty:
                return None
            agg_s = sub_s.groupby("code").agg(
                op=("open", "first"),
                cl=("close", "last"),
                vol=("volume", "sum")
            )
            agg_s = agg_s[agg_s["op"] > 0].copy()
            if TSMC_CODE not in agg_s.index or len(agg_s) < 8:
                return None
            agg_s["ret_op"] = (agg_s["cl"] - agg_s["op"]) / agg_s["op"] * 100.0
            agg_s["below_op"] = (agg_s["cl"] < agg_s["op"]).astype(float)

            tsmc_ret = float(agg_s.loc[TSMC_CODE, "ret_op"])
            tech_sub = agg_s[agg_s.index.isin(TECH_EX_TSMC)]
            fin_sub = agg_s[agg_s.index.isin(FIN_CORE)]
            if tech_sub.empty or fin_sub.empty:
                return None

            tech_ret = float(tech_sub["ret_op"].mean())
            tech_bk = float(tech_sub["below_op"].mean())
            tech_vol = float(tech_sub["vol"].sum())
            fin_ret = float(fin_sub["ret_op"].mean())
            fin_bk = float(fin_sub["below_op"].mean())
            core_bk = float(agg_s["below_op"].mean())

            return {
                "tsmc_ret": round(tsmc_ret, 3),
                "tech_ret": round(tech_ret, 3),
                "tech_bk": round(tech_bk, 3),
                "tech_vol": tech_vol,
                "fin_ret": round(fin_ret, 3),
                "fin_bk": round(fin_bk, 3),
                "core_bk": round(core_bk, 3),
                "tsmc_tech_div": round(tsmc_ret - tech_ret, 3),
                "fin_tech_div": round(fin_ret - tech_ret, 3),
            }

        snap15 = _calc_stock_snap("09:15")
        snap30 = _calc_stock_snap("09:30")
        if snap15 is None or snap30 is None:
            continue

        rows.append({
            "date": d,
            "tx_gap_pct": round(float(td_info["tx_gap_pct"]), 3),
            "prev_atr3_pts": round(float(td_info["prev_atr3_pts"]), 1),
            "tx_ret_0915": round((tx_0914_cl - tx_0845_op) / tx_0845_op * 100.0, 3),
            "tx_ret_0930": round((tx_0929_cl - tx_0845_op) / tx_0845_op * 100.0, 3),
            "orb15_pts": round(orb15_hi - orb15_lo, 1),
            "tx_broke_orb15_lo": int(tx_0929_cl < orb15_lo),
            "tx_broke_orb15_hi": int(tx_0929_cl > orb15_hi),
            "tx_0930_below_open": int(tx_0929_cl < tx_0845_op),
            "s15_tsmc_ret": snap15["tsmc_ret"],
            "s15_tech_ret": snap15["tech_ret"],
            "s15_tech_bk": snap15["tech_bk"],
            "s15_tech_vol": snap15["tech_vol"],
            "s15_fin_ret": snap15["fin_ret"],
            "s15_core_bk": snap15["core_bk"],
            "s15_tsmc_tech_div": snap15["tsmc_tech_div"],
            "s15_fin_tech_div": snap15["fin_tech_div"],
            "s30_tsmc_ret": snap30["tsmc_ret"],
            "s30_tech_ret": snap30["tech_ret"],
            "s30_tech_bk": snap30["tech_bk"],
            "s30_tech_vol": snap30["tech_vol"],
            "s30_fin_ret": snap30["fin_ret"],
            "s30_core_bk": snap30["core_bk"],
            "s30_tsmc_tech_div": snap30["tsmc_tech_div"],
            "s30_fin_tech_div": snap30["fin_tech_div"],
        })

    if not rows:
        return pd.DataFrame(), tx_day_groups

    feat_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    feat_df["s15_tech_vr5"] = (
        feat_df["s15_tech_vol"] / feat_df["s15_tech_vol"].shift(1).rolling(5, min_periods=2).mean().replace(0, np.nan)
    ).fillna(1.0).round(2)
    feat_df["s30_tech_vr5"] = (
        feat_df["s30_tech_vol"] / feat_df["s30_tech_vol"].shift(1).rolling(5, min_periods=2).mean().replace(0, np.nan)
    ).fillna(1.0).round(2)

    os.makedirs(os.path.dirname(INTRADAY_FEAT_PATH), exist_ok=True)
    feat_df.to_parquet(INTRADAY_FEAT_PATH, index=False, compression="snappy")
    print(f"✅ 日內電金權值微結構特徵表建立完成：{len(feat_df)} 個完整交易日（{feat_df['date'].min()} ~ {feat_df['date'].max()}）")
    return feat_df, tx_day_groups


def run_intraday_breadth_pipeline(lookback_years=DEFAULT_LOOKBACK_YEARS):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    start_stock_5m = (now_tw - timedelta(days=int(lookback_years * 370))).strftime("%Y-%m-%d")

    print(f"🚀 啟動【台指期 1m × 10大電金權值 5m 增量建庫與日內當沖回測引擎】({today_str})...")
    cal_df = fetch_finmind("TaiwanStockPrice", data_id="2330", start_date=start_5y, end_date=today_str)
    if cal_df.empty:
        print("❌ 無法取得台股交易日曆，結束。")
        return

    all_trade_dates = sorted(cal_df["date"].astype(str).unique().tolist())
    stock_5m_dates = [d for d in all_trade_dates if d >= start_stock_5m]

    tx_1m_df = sync_tx_1m_cache(all_trade_dates)
    if tx_1m_df.empty:
        print("❌ 無法取得台指期 1 分 K 資料。")
        return

    core_5m_df = sync_core_5m_cache(stock_5m_dates)
    if core_5m_df.empty:
        print(f"⚠️ 目前尚無任何 10 大權值 5 分 K 資料可供回測（最後錯誤：{LAST_API_ERROR}）。")
        return

    feat_df, tx_day_groups = build_intraday_feature_table(tx_1m_df, core_5m_df)
    if feat_df.empty or len(feat_df) < 20:
        print(f"⚠️ 可供回測之重疊完整交易日不足（僅 {len(feat_df)} 日）。")
        return

    all_eval_dates = sorted(feat_df["date"].unique().tolist())
    span_str = f"{all_eval_dates[0]} ~ {all_eval_dates[-1]}（共 {len(all_eval_dates)} 日）"

    hypotheses = [
        {
            "id": "I1",
            "name": "09:15 拉積出電子・早盤廣度背離空",
            "entry_time": "09:16",
            "direction": "short",
            "expr": "(s15_tsmc_ret >= 0.0) & (s15_tsmc_tech_div >= 0.45) & (s15_tech_bk >= 0.65)"
        },
        {
            "id": "I2",
            "name": "09:15 開高誘多・次權值電子轉黑空",
            "entry_time": "09:16",
            "direction": "short",
            "expr": "(tx_gap_pct >= 0.15) & (s15_tech_bk >= 0.65) & (s15_tech_ret <= -0.35)"
        },
        {
            "id": "I3",
            "name": "09:30 金強電弱・護盤掩護轉弱空",
            "entry_time": "09:31",
            "direction": "short",
            "expr": "(s30_fin_tech_div >= 0.50) & (s30_tech_bk >= 0.65) & (tx_0930_below_open == 1)"
        },
        {
            "id": "I4",
            "name": "09:30 電金齊殺・放量破早盤低空",
            "entry_time": "09:31",
            "direction": "short",
            "expr": "(s30_core_bk >= 0.70) & (tx_broke_orb15_lo == 1) & (s30_tech_vr5 >= 1.10)"
        },
        {
            "id": "I5",
            "name": "09:30 開低止穩・電金翻紅軋空多",
            "entry_time": "09:31",
            "direction": "long",
            "expr": "(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.40) & (s30_tsmc_ret >= 0.20)"
        }
    ]

    tg_lines = [
        f"⚡ <b>【台指期 1m × 電金權值 5m 日內當沖回測報告】</b>（{today_str}）",
        f"📅 已建置樣本：{span_str}",
        "⏱️ 撮合：09:16/09:31 開盤進場｜1分K逐棒動態ATR停損＋保本移動停利｜13:30平倉（扣6點）",
        f"📡 本輪 API 耗用：{API_CALLS} / {MAX_API_CALLS_PER_RUN}",
        "━━━━━━━━━━━━━━━━━━"
    ]

    for h in hypotheses:
        mask = feat_df.eval(h["expr"], engine="python").fillna(False).astype(bool)
        cand = feat_df[mask].copy()
        print(f"\n========================================\n🧪 [{h['id']}] {h['name']}（{h['direction']}｜觸發 {len(cand)} 日）")
        if len(cand) < 10:
            print(f"  ⚠️ 觸發樣本不足（{len(cand)} 次 < 10）")
            tg_lines.append(f"• <b>[{h['id']}] {h['name']}</b>：僅觸發 {len(cand)} 次（待補齊更多年份）")
            continue

        pnl_rows = []
        for _, r in cand.iterrows():
            d = str(r["date"])
            tx_g = tx_day_groups.get(d)
            if tx_g is None:
                continue
            atr3 = float(r["prev_atr3_pts"])
            sl_pts = float(np.clip(atr3 * 0.45, 55.0, 220.0))
            be_trig = float(np.clip(atr3 * 0.35, 45.0, 150.0))
            tr_trig = float(np.clip(atr3 * 0.65, 80.0, 280.0))
            tr_back = float(np.clip(atr3 * 0.30, 40.0, 130.0))
            pnl = simulate_tx_1m_intraday_trade(
                tx_g, h["entry_time"], h["direction"],
                sl_pts=sl_pts, be_trig=be_trig, trail_trig=tr_trig, trail_back=tr_back, cost_pts=6.0
            )
            if pnl is not None:
                pnl_rows.append({"date": d, "year": d[:4], "net_pts": pnl})

        if len(pnl_rows) < 10:
            tg_lines.append(f"• <b>[{h['id']}] {h['name']}</b>：有效撮合不足 10 次")
            continue

        res_df = pd.DataFrame(pnl_rows).sort_values("date")
        daily_s = res_df.set_index("date")["net_pts"]
        mdd, worst_t, pf, sharpe, payoff = calc_risk_metrics(daily_s, all_eval_dates, hold_days=1)
        wr = round(float((res_df["net_pts"] > 0).mean() * 100), 1)
        avg_pts = round(float(res_df["net_pts"].mean()), 1)
        tot_pts = int(round(float(res_df["net_pts"].sum()), 0))
        mdd_pts = int(round(mdd, 0))

        _, _, _, _, tier_label = evaluate_strategy_tier(
            is_futures=True, win_rate=wr, payoff_ratio=payoff,
            profit_factor=pf, sharpe=sharpe, avg_val=avg_pts,
            total_val=tot_pts, max_dd=mdd_pts
        )

        yr_parts = []
        print(f"📊 統計：{len(res_df)} 次｜勝率 {wr}%｜賺賠比 {payoff}:1｜均 {avg_pts:+.1f} 點｜合計 {tot_pts:+} 點｜PF {pf}｜夏普 {sharpe}｜MDD -{mdd_pts} 點")
        for yr, grp in res_df.groupby("year"):
            y_wr = float((grp["net_pts"] > 0).mean() * 100)
            y_tot = int(round(float(grp["net_pts"].sum()), 0))
            print(f"  {yr}：{len(grp):>3} 筆｜勝率 {y_wr:>5.1f}%｜合計 {y_tot:>+6}點")
            yr_parts.append(f"{yr}:{len(grp)}筆/{y_tot:+}點")

        dir_zh = "做多" if h["direction"] == "long" else "放空"
        tg_lines.append(
            f"<b>[{h['id']}] {h['name']}</b>（{dir_zh}）\n"
            f"├ 樣本：<b>{len(res_df)}次</b>｜勝率 <b>{wr}%</b>｜賺賠比 <b>{payoff}:1</b>｜均 <b>{avg_pts:+.1f}點</b>\n"
            f"├ 風控：PF <b>{pf}</b>｜夏普 <b>{sharpe}</b>｜MDD <b>-{mdd_pts}點</b>（{' / '.join(yr_parts)}）\n"
            f"└ 判定：{tier_label}"
        )
        tg_lines.append("──────────────────")

    covered_days = core_5m_df["date"].nunique() if not core_5m_df.empty else 0
    remain_days = max(0, len(stock_5m_dates) - covered_days)
    if remain_days > 0:
        tg_lines.append(
            f"ℹ️ 進度提醒：近 {lookback_years} 年權值 5 分 K 已建置 <b>{covered_days}/{len(stock_5m_dates)}</b> 個交易日（尚餘 {remain_days} 日）。"
            f"約 1 小時後再手動執行一次 <code>intraday_breadth</code> 即可無縫續傳補齊！"
        )
    else:
        tg_lines.append(f"🎉 近 {lookback_years} 年權值 5 分 K 與台指期 1 分 K 均已 100% 補齊，後續每日增量僅需 11 次 API！")

    send_telegram_text("\n".join(tg_lines), label="台指期日內電金廣度背離回測")


if __name__ == "__main__":
    yr_arg = DEFAULT_LOOKBACK_YEARS
    if len(sys.argv) >= 2 and sys.argv[1].isdigit():
        yr_arg = max(1, min(5, int(sys.argv[1])))
    run_intraday_breadth_pipeline(lookback_years=yr_arg)
