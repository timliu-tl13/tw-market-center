import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import sfloat, fetch_finmind

TXO_RAW_CACHE_PATH = "data/txo_daily_raw_5y.parquet"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"
FINMIND_VIX_START_DATE = "2026-03-01"


def _extract_daily_vix_from_chunk(df):
    """從 TaiwanOptionVix 單批資料（可能為分鐘級）提取每日日盤 13:45 收盤 VIX"""
    if df.empty or "date" not in df.columns:
        return pd.DataFrame(columns=["date", "txo_vix"])

    work = df.copy()
    work["date"] = work["date"].astype(str).str.slice(0, 10)

    if "time" in work.columns:
        work["t_str"] = work["time"].astype(str).str.strip().str.slice(0, 8)
        day_only = work[(work["t_str"] >= "08:45") & (work["t_str"] <= "13:45:59")].copy()
        if not day_only.empty:
            work = day_only
        work = work.sort_values(["date", "t_str"])
    else:
        work = work.sort_values("date")

    ignore_cols = {"date", "time", "t_str", "data_id", "option_id", "trading_session"}
    candidate_cols = [c for c in work.columns if c not in ignore_cols]
    val_col = None
    for preferred in ["close", "vix", "tail", "value", "price", "index"]:
        if preferred in candidate_cols:
            val_col = preferred
            break
    if val_col is None and candidate_cols:
        val_col = candidate_cols[0]

    if val_col is None:
        return pd.DataFrame(columns=["date", "txo_vix"])

    work["txo_vix"] = work[val_col].apply(sfloat)
    work = work[work["txo_vix"] > 0].drop_duplicates("date", keep="last").sort_values("date")
    return work[["date", "txo_vix"]].reset_index(drop=True)


def fetch_txo_vix(start_date, end_date, chunk_days=30):
    """分批抓取臺指選擇權波動率指數（FinMind TaiwanOptionVix 資料起點為 2026-03-01）"""
    eff_start = max(str(start_date), FINMIND_VIX_START_DATE)
    if eff_start > str(end_date):
        return pd.DataFrame(columns=["date", "txo_vix"])

    dt_cur = datetime.strptime(eff_start, "%Y-%m-%d")
    dt_end = datetime.strptime(str(end_date), "%Y-%m-%d")
    chunks = []

    while dt_cur <= dt_end:
        dt_next = min(dt_cur + timedelta(days=chunk_days - 1), dt_end)
        s_i = dt_cur.strftime("%Y-%m-%d")
        e_i = dt_next.strftime("%Y-%m-%d")
        raw_vix = fetch_finmind("TaiwanOptionVix", start_date=s_i, end_date=e_i)
        if not raw_vix.empty:
            parsed = _extract_daily_vix_from_chunk(raw_vix)
            if not parsed.empty:
                chunks.append(parsed)
        dt_cur = dt_next + timedelta(days=1)

    if not chunks:
        print(f"⚠️ 未取得 {eff_start} ~ {end_date} 之 TaiwanOptionVix 資料（權限或區間無資料）。")
        return pd.DataFrame(columns=["date", "txo_vix"])

    out = pd.concat(chunks, ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")
    return out.reset_index(drop=True)


def clean_txo_daily_raw(raw_df):
    """清理並精簡 TaiwanOptionDaily 原始履約價明細（保留日盤有效合約，供離線算 Greeks/GEX）"""
    if raw_df.empty:
        return pd.DataFrame()

    df = raw_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df["call_put"] = df["call_put"].astype(str).str.lower().str.strip()

    if "trading_session" in df.columns:
        df = df[df["trading_session"].astype(str).str.lower() == "position"].copy()

    for col in ["strike_price", "open_interest", "volume", "close", "settlement_price"]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)

    df = df[(df["open_interest"] > 0) & (df["strike_price"] > 0)].copy()
    if df.empty:
        return pd.DataFrame()

    keep_cols = [
        c for c in [
            "date", "contract_date", "strike_price", "call_put",
            "open_interest", "volume", "close", "settlement_price"
        ]
        if c in df.columns
    ]
    df = df[keep_cols].copy()
    if "contract_date" in df.columns:
        df["contract_date"] = df["contract_date"].astype(str).str.strip()
        df = df.drop_duplicates(["date", "contract_date", "strike_price", "call_put"], keep="last")
    else:
        df = df.drop_duplicates(["date", "strike_price", "call_put"], keep="last")

    return df.sort_values(keep_cols[:4] if len(keep_cols) >= 4 else ["date"]).reset_index(drop=True)


def aggregate_txo_daily_oi(cleaned_df):
    """將清理後的 TaiwanOptionDaily 聚合成每日 P/C Ratio 與最大 Call/Put OI 履約價"""
    if cleaned_df.empty:
        return pd.DataFrame()

    rows = []
    for d_str, grp in cleaned_df.groupby("date"):
        calls = grp[grp["call_put"] == "call"]
        puts = grp[grp["call_put"] == "put"]
        call_oi_sum = float(calls["open_interest"].sum())
        put_oi_sum = float(puts["open_interest"].sum())
        pc_ratio = round(put_oi_sum / call_oi_sum * 100.0, 2) if call_oi_sum > 0 else np.nan

        max_call_strike = (
            float(calls.groupby("strike_price")["open_interest"].sum().idxmax())
            if not calls.empty else np.nan
        )
        max_put_strike = (
            float(puts.groupby("strike_price")["open_interest"].sum().idxmax())
            if not puts.empty else np.nan
        )

        rows.append({
            "date": d_str,
            "txo_call_oi": call_oi_sum,
            "txo_put_oi": put_oi_sum,
            "txo_pc_ratio": pc_ratio,
            "txo_max_call_oi_strike": max_call_strike,
            "txo_max_put_oi_strike": max_put_strike,
        })

    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def build_txo_features_cache(start_date=None, end_date=None, chunk_days=60):
    """建立或增量更新原始明細快取 (txo_daily_raw_5y.parquet) 與特徵快取 (txo_features_5y.parquet)"""
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = end_date or now_tw.strftime("%Y-%m-%d")
    start_str = start_date or (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    cached_raw = pd.DataFrame()
    if os.path.exists(TXO_RAW_CACHE_PATH):
        try:
            cached_raw = pd.read_parquet(TXO_RAW_CACHE_PATH)
            print(f"📂 載入既有 TXO 原始明細快取：{len(cached_raw):,} 筆")
        except Exception:
            cached_raw = pd.DataFrame()

    cached_feat = pd.DataFrame()
    if os.path.exists(TXO_CACHE_PATH):
        try:
            cached_feat = pd.read_parquet(TXO_CACHE_PATH)
            print(f"📂 載入既有 TXO 特徵快取：{len(cached_feat)} 個交易日")
        except Exception:
            cached_feat = pd.DataFrame()

    fetch_start = start_str
    if not cached_feat.empty and "date" in cached_feat.columns:
        max_d = str(cached_feat["date"].max())
        dt_m = datetime.strptime(max_d, "%Y-%m-%d") - timedelta(days=3)
        fetch_start = max(start_str, dt_m.strftime("%Y-%m-%d"))

    dt_cur = datetime.strptime(fetch_start, "%Y-%m-%d")
    dt_end = datetime.strptime(end_str, "%Y-%m-%d")

    raw_chunks = []
    oi_chunks = []
    if dt_cur <= dt_end:
        print(f"📥 分批抓取 TaiwanOptionDaily (TXO)：{fetch_start} ~ {end_str} ...")
        while dt_cur <= dt_end:
            dt_next = min(dt_cur + timedelta(days=chunk_days - 1), dt_end)
            s_i = dt_cur.strftime("%Y-%m-%d")
            e_i = dt_next.strftime("%Y-%m-%d")
            raw = fetch_finmind("TaiwanOptionDaily", data_id="TXO", start_date=s_i, end_date=e_i)
            cleaned = clean_txo_daily_raw(raw)
            if not cleaned.empty:
                raw_chunks.append(cleaned)
                agg = aggregate_txo_daily_oi(cleaned)
                if not agg.empty:
                    oi_chunks.append(agg)
                    print(f"   ✓ {s_i} ~ {e_i}：{len(agg)} 個交易日（明細 {len(cleaned):,} 筆）")
            dt_cur = dt_next + timedelta(days=1)

    os.makedirs(os.path.dirname(TXO_RAW_CACHE_PATH), exist_ok=True)

    # 1. 增量合併並儲存履約價明細原始表
    if raw_chunks:
        new_raw = pd.concat(raw_chunks, ignore_index=True)
        merged_raw = pd.concat([cached_raw, new_raw], ignore_index=True) if not cached_raw.empty else new_raw
        dedup_cols = [c for c in ["date", "contract_date", "strike_price", "call_put"] if c in merged_raw.columns]
        merged_raw = merged_raw.drop_duplicates(dedup_cols, keep="last").sort_values(dedup_cols).reset_index(drop=True)
        merged_raw.to_parquet(TXO_RAW_CACHE_PATH, index=False, compression="snappy")
        print(f"✅ TXO 原始明細快取已更新：{TXO_RAW_CACHE_PATH}（共 {len(merged_raw):,} 筆，區間 {merged_raw['date'].min()} ~ {merged_raw['date'].max()}）")

    # 2. 增量合併每日 OI 特徵表
    new_oi = pd.concat(oi_chunks, ignore_index=True) if oi_chunks else pd.DataFrame()
    if not cached_feat.empty and not new_oi.empty:
        # 保留舊快取既有的 txo_vix 欄位以便後續增量更新
        old_vix_map = (
            cached_feat.dropna(subset=["txo_vix"]).set_index("date")["txo_vix"].to_dict()
            if "txo_vix" in cached_feat.columns else {}
        )
        base_cols = ["date", "txo_call_oi", "txo_put_oi", "txo_pc_ratio", "txo_max_call_oi_strike", "txo_max_put_oi_strike"]
        old_base = cached_feat[[c for c in base_cols if c in cached_feat.columns]].copy()
        merged = pd.concat([old_base, new_oi], ignore_index=True)
        merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        merged["txo_vix"] = merged["date"].map(old_vix_map)
    elif not new_oi.empty:
        merged = new_oi.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        merged["txo_vix"] = np.nan
    else:
        merged = cached_feat.copy()
        if "txo_vix" not in merged.columns:
            merged["txo_vix"] = np.nan

    if merged.empty:
        print("⚠️ 無任何 TXO 特徵資料可儲存。")
        return merged

    # 3. 檢查 2026-03-01 後是否有缺漏的 txo_vix，若有缺漏則從 2026-03-01 自動分批回補
    post_vix_mask = merged["date"] >= FINMIND_VIX_START_DATE
    missing_vix_cnt = int(merged.loc[post_vix_mask, "txo_vix"].isna().sum())
    vix_query_start = FINMIND_VIX_START_DATE if missing_vix_cnt > 5 else max(fetch_start, FINMIND_VIX_START_DATE)
    vix_df = fetch_txo_vix(vix_query_start, end_str, chunk_days=30)
    if not vix_df.empty:
        new_vix_map = vix_df.set_index("date")["txo_vix"].to_dict()
        merged["txo_vix"] = merged["date"].map(new_vix_map).combine_first(merged["txo_vix"])

    merged["txo_pc_ma20"] = merged["txo_pc_ratio"].rolling(20, min_periods=5).mean()
    merged["txo_pc_bias20"] = (merged["txo_pc_ratio"] - merged["txo_pc_ma20"]).round(2)
    merged["txo_vix_chg"] = merged["txo_vix"].diff().round(2)

    merged.to_parquet(TXO_CACHE_PATH, index=False, compression="snappy")
    vix_valid_cnt = int(merged["txo_vix"].notna().sum())
    print(
        f"✅ TXO 特徵快取已更新：{TXO_CACHE_PATH}"
        f"（共 {len(merged)} 個交易日｜VIX有效日數 {vix_valid_cnt} 日｜區間 {merged['date'].min()} ~ {merged['date'].max()}）"
    )
    return merged


if __name__ == "__main__":
    build_txo_features_cache()
