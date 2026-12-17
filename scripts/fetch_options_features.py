import os
import sys
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import sfloat, fetch_finmind

TXO_RAW_CACHE_PATH = "data/txo_daily_raw_5y.parquet"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"


def fetch_txo_vix(start_date, end_date):
    """抓取臺指選擇權波動率指數（TaiwanOptionVix，僅限 backer/sponsor 會員）"""
    df = fetch_finmind("TaiwanOptionVix", start_date=start_date, end_date=end_date)
    if df.empty or "date" not in df.columns:
        print("⚠️ 未取得 TaiwanOptionVix 資料（可能是權限不足或區間無資料），將跳過 VIX 欄位。")
        return pd.DataFrame(columns=["date", "txo_vix"])

    candidate_cols = [c for c in df.columns if c != "date"]
    val_col = None
    for preferred in ["close", "vix", "value", "price", "index"]:
        if preferred in candidate_cols:
            val_col = preferred
            break
    if val_col is None and candidate_cols:
        val_col = candidate_cols[0]

    if val_col is None:
        return pd.DataFrame(columns=["date", "txo_vix"])

    out = df[["date", val_col]].copy()
    out["date"] = out["date"].astype(str).str.slice(0, 10)
    out["txo_vix"] = out[val_col].apply(sfloat)
    out = out[out["txo_vix"] > 0].drop_duplicates("date", keep="last").sort_values("date")
    return out[["date", "txo_vix"]].reset_index(drop=True)


def clean_txo_daily_raw(raw_df):
    """清理並精簡 TaiwanOptionDaily 原始履約價明細（保留日盤有效合約，供未來離線算 Greeks/GEX）"""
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

    # 2. 增量合併並儲存每日彙總特徵表
    new_oi = pd.concat(oi_chunks, ignore_index=True) if oi_chunks else pd.DataFrame()
    vix_df = fetch_txo_vix(fetch_start, end_str)

    if not new_oi.empty and not vix_df.empty:
        new_merged = new_oi.merge(vix_df, on="date", how="left")
    elif not new_oi.empty:
        new_merged = new_oi.copy()
        new_merged["txo_vix"] = np.nan
    elif not vix_df.empty:
        new_merged = vix_df.copy()
    else:
        new_merged = pd.DataFrame()

    if not cached_feat.empty and not new_merged.empty:
        merged = pd.concat([cached_feat, new_merged], ignore_index=True)
        merged = merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    elif not new_merged.empty:
        merged = new_merged.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    else:
        merged = cached_feat.copy()

    if merged.empty:
        print("⚠️ 無任何 TXO 特徵資料可儲存。")
        return merged

    merged["txo_pc_ma20"] = merged["txo_pc_ratio"].rolling(20, min_periods=5).mean()
    merged["txo_pc_bias20"] = (merged["txo_pc_ratio"] - merged["txo_pc_ma20"]).round(2)
    if "txo_vix" in merged.columns:
        merged["txo_vix_chg"] = merged["txo_vix"].diff().round(2)

    merged.to_parquet(TXO_CACHE_PATH, index=False, compression="snappy")
    print(f"✅ TXO 特徵快取已更新：{TXO_CACHE_PATH}（共 {len(merged)} 個交易日，區間 {merged['date'].min()} ~ {merged['date'].max()}）")
    return merged


if __name__ == "__main__":
    build_txo_features_cache()
