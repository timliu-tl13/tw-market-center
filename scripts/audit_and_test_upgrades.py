import os
import re
import sys
import time
import warnings
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

try:
    import lightgbm as lgb
except ImportError:
    print("📦 自動補裝 lightgbm / scikit-learn / scipy...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "scikit-learn", "scipy"])
    import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import daily_alpha_lab as dal
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text,
    STOCK_CACHE_PATH,
    TX_1M_CACHE_PATH
)

DEALER_HEDGE_PATH = "data/dealer_hedging_5y.parquet"
MARGIN_CACHE_PATH = "data/chip_margin_5y.parquet"
TDCC_CACHE_PATH = "data/chip_tdcc_5y.parquet"
CB_CACHE_PATH = "data/chip_cb_5y.parquet"
CBAS_CACHE_PATH = "data/chip_cbas_5y.parquet"
TXO_CACHE_PATH = "data/txo_features_5y.parquet"
FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"


def _resolve_finmind_token():
    for k in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "FINMIND_KEY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    for attr in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "TOKEN"):
        v = str(getattr(dal, attr, "") or "").strip()
        if v:
            return v
    return ""


FINMIND_TOKEN = _resolve_finmind_token()


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    if gl > 1e-9:
        return round(gw / gl, 2)
    return 9.99 if gw > 0 else 0.0


def _calc_mdd(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _time_decay_weights(dates_series, ref_date_str, half_life_days=365.0, floor_w=0.30):
    ref_dt = pd.to_datetime(ref_date_str)
    days_ago = (ref_dt - pd.to_datetime(dates_series)).dt.days.clip(lower=0).to_numpy(float)
    return floor_w + (1.0 - floor_w) * np.exp(-np.log(2.0) * days_ago / half_life_days)


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3400 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"Sponsor籌碼與夜盤實測({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"Sponsor籌碼與夜盤實測({part})")


def _finmind_raw_query(dataset, data_id=None, start_date=None, end_date=None, timeout=20):
    params = {"dataset": dataset}
    if data_id:
        params["data_id"] = str(data_id)
    if start_date:
        params["start_date"] = str(start_date)
    if end_date:
        params["end_date"] = str(end_date)
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    try:
        r = requests.get(FINMIND_URL, params=params, headers=headers, timeout=timeout)
        js = r.json()
        status = int(js.get("status", r.status_code))
        if status != 200 and FINMIND_TOKEN:
            # 備援改用 query parameter 傳遞 token
            params["token"] = FINMIND_TOKEN
            r = requests.get(FINMIND_URL, params=params, timeout=timeout)
            js = r.json()
            status = int(js.get("status", r.status_code))
        msg = str(js.get("msg", ""))
        data = js.get("data", [])
        return status, msg, (pd.DataFrame(data) if data else pd.DataFrame())
    except Exception as e:
        return 500, str(e), pd.DataFrame()


# ==============================================================================
# Sponsor 四大籌碼資料抓取與本地快取建立：融資融券 / 集保大戶 / 可轉債CB / CBAS選擇權
# ==============================================================================
def fetch_or_load_margin_5y(codes, start_5y, today_str):
    if os.path.exists(MARGIN_CACHE_PATH):
        try:
            mdf = pd.read_parquet(MARGIN_CACHE_PATH)
            if not mdf.empty and mdf["code"].nunique() >= max(10, len(codes) // 2):
                return mdf, f"✅ 本地快取已就緒 ({mdf['code'].nunique()}檔)"
        except Exception:
            pass

    st, msg, probe_df = _finmind_raw_query("TaiwanStockMarginPurchaseShortSale", "2330", start_5y, today_str)
    if st != 200 or probe_df.empty:
        return pd.DataFrame(), f"⚠️ API異常({st}: {msg[:40]})"

    print(f"📥 [Sponsor高速通道] 併發抓取 {len(codes)} 檔 5 年融資融券...")

    def _job(c):
        _, _, d = _finmind_raw_query("TaiwanStockMarginPurchaseShortSale", c, start_5y, today_str)
        if d.empty or "MarginPurchaseTodayBalance" not in d.columns:
            return pd.DataFrame()
        s_col = "ShortSaleTodayBalance" if "ShortSaleTodayBalance" in d.columns else None
        out = pd.DataFrame({
            "code": str(c),
            "date": d["date"].astype(str).str.slice(0, 10),
            "margin_bal": pd.to_numeric(d["MarginPurchaseTodayBalance"], errors="coerce").fillna(0.0),
            "short_bal": pd.to_numeric(d[s_col], errors="coerce").fillna(0.0) if s_col else 0.0,
        })
        return out.drop_duplicates(["code", "date"], keep="last")

    frames = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for f in as_completed([ex.submit(_job, c) for c in codes]):
            res = f.result()
            if not res.empty:
                frames.append(res)

    if not frames:
        return pd.DataFrame(), "⚠️ 無有效回傳"
    mdf = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(MARGIN_CACHE_PATH), exist_ok=True)
    mdf.to_parquet(MARGIN_CACHE_PATH, index=False)
    return mdf, f"✅ 成功抓取 {mdf['code'].nunique()} 檔 ({len(mdf):,} 筆)"


def _parse_tdcc_large_holder(raw_df, code):
    if raw_df.empty or "HoldingSharesLevel" not in raw_df.columns:
        return pd.DataFrame()
    d = raw_df.copy()
    d["date"] = d["date"].astype(str).str.slice(0, 10)
    d["pct"] = pd.to_numeric(d.get("percent", 0), errors="coerce").fillna(0.0)
    d["ppl"] = pd.to_numeric(d.get("people", 0), errors="coerce").fillna(0.0)
    lvl_str = d["HoldingSharesLevel"].astype(str).str.replace(",", "").str.strip()

    is_total = lvl_str.str.lower().str.contains("total|合計")

    def _is_big400(s):
        s_low = s.lower()
        if "total" in s_low or "合計" in s_low:
            return False
        nums = [int(x) for x in re.findall(r"\d+", s_low)]
        if not nums:
            return False
        if "more" in s_low or "以上" in s_low or "超過" in s_low:
            return any(n >= 400000 for n in nums)
        return nums[0] >= 400000

    big_mask = lvl_str.apply(_is_big400)
    big_grp = d[big_mask].groupby("date", as_index=False)["pct"].sum().rename(columns={"pct": "tdcc_big400_pct"})
    if is_total.any():
        tot_grp = d[is_total].groupby("date", as_index=False)["ppl"].sum().rename(columns={"ppl": "tdcc_holders"})
    else:
        tot_grp = d.groupby("date", as_index=False)["ppl"].sum().rename(columns={"ppl": "tdcc_holders"})

    res = big_grp.merge(tot_grp, on="date", how="outer").sort_values("date").reset_index(drop=True)
    res["code"] = str(code)
    return res


def fetch_or_load_tdcc_5y(codes, start_5y, today_str):
    if os.path.exists(TDCC_CACHE_PATH):
        try:
            tdf = pd.read_parquet(TDCC_CACHE_PATH)
            if not tdf.empty and tdf["code"].nunique() >= max(10, len(codes) // 2):
                return tdf, f"✅ 本地快取已就緒 ({tdf['code'].nunique()}檔)"
        except Exception:
            pass

    st, msg, probe_df = _finmind_raw_query("TaiwanStockHoldingSharesPer", "2330", start_5y, today_str)
    if st != 200 or probe_df.empty:
        return pd.DataFrame(), f"⚠️ 集保API異常({st}: {msg[:40]})"

    print(f"📥 [Sponsor高速通道] 併發抓取 {len(codes)} 檔 5 年集保大戶股權分散表...")

    def _job(c):
        _, _, d = _finmind_raw_query("TaiwanStockHoldingSharesPer", c, start_5y, today_str)
        return _parse_tdcc_large_holder(d, c)

    frames = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        for f in as_completed([ex.submit(_job, c) for c in codes]):
            res = f.result()
            if not res.empty:
                frames.append(res)

    if not frames:
        return pd.DataFrame(), "⚠️ 解析為空"
    tdf = pd.concat(frames, ignore_index=True).sort_values(["code", "date"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(TDCC_CACHE_PATH), exist_ok=True)
    tdf.to_parquet(TDCC_CACHE_PATH, index=False)
    return tdf, f"✅ 成功抓取 {tdf['code'].nunique()} 檔週頻集保大戶 ({len(tdf):,} 筆)"


def fetch_or_load_cb_and_cbas_5y(codes_set, start_5y, today_str):
    """利用 Sponsor 權限抓取 5 年可轉債日成交 (TaiwanStockConvertibleBondDaily) 與 CBAS 選擇權拆解量 (TaiwanAssetSwapOptionDaily)"""
    cb_df, cbas_df = pd.DataFrame(), pd.DataFrame()
    cb_note, cbas_note = "", ""

    if os.path.exists(CB_CACHE_PATH):
        try:
            cb_df = pd.read_parquet(CB_CACHE_PATH)
            if not cb_df.empty:
                cb_note = f"✅ 本地快取已就緒 ({cb_df['code'].nunique()}檔發債母股)"
        except Exception:
            cb_df = pd.DataFrame()

    if os.path.exists(CBAS_CACHE_PATH):
        try:
            cbas_df = pd.read_parquet(CBAS_CACHE_PATH)
            if not cbas_df.empty:
                cbas_note = f"✅ 本地快取已就緒 ({cbas_df['code'].nunique()}檔CBAS標的)"
        except Exception:
            cbas_df = pd.DataFrame()

    if not cb_df.empty and (not cbas_df.empty or os.path.exists(CBAS_CACHE_PATH)):
        return cb_df, cbas_df, set(cb_df["code"].unique()), cb_note, (cbas_note or "ℹ️ 無額外CBAS快取")

    st_info, msg_info, info_df = _finmind_raw_query("TaiwanStockConvertibleBondInfo")
    if st_info != 200 or info_df.empty or "cb_id" not in info_df.columns:
        return pd.DataFrame(), pd.DataFrame(), set(), f"⚠️ CB總覽查詢失敗({st_info}: {msg_info[:35]})", "⚠️ 略過"

    info_df["cb_id"] = info_df["cb_id"].astype(str).str.strip()
    info_df["under_code"] = info_df["cb_id"].str.slice(0, 4)
    # 過濾掉在 start_5y 之前早已到期下市的老舊 CB，節省無謂 API 請求
    if "DueDateOfConversion" in info_df.columns:
        due_s = info_df["DueDateOfConversion"].astype(str).str.slice(0, 10)
        alive_mask = (due_s == "") | (due_s == "None") | (due_s == "nan") | (due_s >= start_5y)
        info_df = info_df[alive_mask].copy()

    matched_cbs = sorted(info_df[info_df["under_code"].isin(codes_set)]["cb_id"].unique().tolist())
    matched_stocks = sorted(info_df[info_df["under_code"].isin(codes_set)]["under_code"].unique().tolist())

    if not matched_cbs:
        return pd.DataFrame(), pd.DataFrame(), set(), "ℹ️ 核心池內近5年無對應發行CB", "ℹ️ 無對應CBAS"

    # 1. 抓取可轉債日成交資訊 TaiwanStockConvertibleBondDaily
    if cb_df.empty:
        print(f"📥 [Sponsor高速通道] 併發抓取 {len(matched_cbs)} 檔近 5 年活絡可轉債日線...")

        def _cb_job(cb_code):
            st, _, d = _finmind_raw_query("TaiwanStockConvertibleBondDaily", cb_code, start_5y, today_str)
            if st != 200 or d.empty:
                return pd.DataFrame()
            cl_c = "close" if "close" in d.columns else ("Close" if "Close" in d.columns else None)
            vl_c = "unit" if "unit" in d.columns else ("Trading_Volume" if "Trading_Volume" in d.columns else ("volume" if "volume" in d.columns else None))
            val_c = "trading_value" if "trading_value" in d.columns else None
            if not cl_c:
                return pd.DataFrame()
            sub = pd.DataFrame({
                "cb_id": str(cb_code),
                "code": str(cb_code)[:4],
                "date": d["date"].astype(str).str.slice(0, 10),
                "cb_close": pd.to_numeric(d[cl_c], errors="coerce").fillna(0.0),
                "cb_vol": pd.to_numeric(d[vl_c], errors="coerce").fillna(0.0) if vl_c else 0.0,
                "cb_val": pd.to_numeric(d[val_c], errors="coerce").fillna(0.0) if val_c else 0.0,
            })
            sub = sub[sub["cb_close"] > 0]
            if sub.empty:
                return pd.DataFrame()
            # 同一檔 CB 同日若有等價與議價多列，合併成交量並取有效收盤價
            return sub.groupby(["cb_id", "code", "date"], as_index=False).agg(
                cb_close=("cb_close", "last"),
                cb_vol=("cb_vol", "sum"),
                cb_val=("cb_val", "sum"),
            )

        cb_frames = []
        with ThreadPoolExecutor(max_workers=10) as ex:
            for f in as_completed([ex.submit(_cb_job, c) for c in matched_cbs]):
                r = f.result()
                if not r.empty:
                    cb_frames.append(r)

        if cb_frames:
            raw_cb = pd.concat(cb_frames, ignore_index=True)
            # 若同一母股同時有 CB1、CB2 流通，取當日成交量最大之主力 CB 收盤價，並加總總成交張數
            raw_cb = raw_cb.sort_values(["code", "date", "cb_vol"], ascending=[True, True, False])
            cb_df = raw_cb.groupby(["code", "date"], as_index=False).agg(
                cb_close=("cb_close", "first"),
                cb_vol=("cb_vol", "sum"),
                cb_val=("cb_val", "sum"),
            ).sort_values(["code", "date"]).reset_index(drop=True)
            os.makedirs(os.path.dirname(CB_CACHE_PATH), exist_ok=True)
            cb_df.to_parquet(CB_CACHE_PATH, index=False)
            cb_note = f"✅ 成功抓取 {len(cb_frames)} 檔CB ➔ 對應 {cb_df['code'].nunique()} 檔母股 ({len(cb_df):,} 筆)"
        else:
            cb_note = "⚠️ CB日線回傳為空"

    # 2. 自動探測並抓取 CBAS 選擇權日成交資訊 TaiwanAssetSwapOptionDaily
    if cbas_df.empty:
        query_targets = []
        # 探測 API 的 data_id 接受 5 碼 cb_id 還是 4 碼母股代碼
        for test_id, target_list in [(matched_cbs[0], matched_cbs), (matched_stocks[0], matched_stocks)]:
            st_as, _, p_as = _finmind_raw_query("TaiwanAssetSwapOptionDaily", test_id, start_5y, today_str)
            if st_as == 200 and not p_as.empty:
                query_targets = target_list
                break
        # 若首檔剛好無 CBAS 交易，再抽測前 5 檔活絡 CB
        if not query_targets:
            for extra_cb in matched_cbs[1:6]:
                st_as, _, p_as = _finmind_raw_query("TaiwanAssetSwapOptionDaily", extra_cb, start_5y, today_str)
                if st_as == 200 and not p_as.empty:
                    query_targets = matched_cbs
                    break

        if query_targets:
            print(f"📥 [Sponsor高速通道] 併發抓取 {len(query_targets)} 檔 CBAS 資產交換選擇權拆解紀錄...")

            def _cbas_job(qid):
                st, _, d = _finmind_raw_query("TaiwanAssetSwapOptionDaily", qid, start_5y, today_str)
                if st != 200 or d.empty:
                    return pd.DataFrame()
                amt_col = next((c for c in ("notional_amount", "trading_value", "amount", "unit") if c in d.columns), None)
                cnt_col = next((c for c in ("number_of_transactions", "no_of_transactions", "count") if c in d.columns), None)
                if not amt_col and not cnt_col:
                    return pd.DataFrame()
                return pd.DataFrame({
                    "code": str(qid)[:4],
                    "date": d["date"].astype(str).str.slice(0, 10),
                    "cbas_amt": pd.to_numeric(d[amt_col], errors="coerce").fillna(0.0) if amt_col else 1.0,
                    "cbas_cnt": pd.to_numeric(d[cnt_col], errors="coerce").fillna(0.0) if cnt_col else 1.0,
                })

            as_frames = []
            with ThreadPoolExecutor(max_workers=10) as ex:
                for f in as_completed([ex.submit(_cbas_job, q) for q in query_targets]):
                    r = f.result()
                    if not r.empty:
                        as_frames.append(r)

            if as_frames:
                cbas_df = pd.concat(as_frames, ignore_index=True).groupby(["code", "date"], as_index=False).agg(
                    cbas_amt=("cbas_amt", "sum"),
                    cbas_cnt=("cbas_cnt", "sum"),
                ).sort_values(["code", "date"]).reset_index(drop=True)
                os.makedirs(os.path.dirname(CBAS_CACHE_PATH), exist_ok=True)
                cbas_df.to_parquet(CBAS_CACHE_PATH, index=False)
                cbas_note = f"✅ 成功抓取 {cbas_df['code'].nunique()} 檔母股 CBAS 拆解流 ({len(cbas_df):,} 筆)"
            else:
                cbas_note = "ℹ️ 期間內無 CBAS 拆解成交紀錄"
        else:
            cbas_note = "ℹ️ TaiwanAssetSwapOptionDaily 無對應標的紀錄或需整日查詢"

    active_codes = set(cb_df["code"].unique()) if not cb_df.empty else set(matched_stocks)
    return cb_df, cbas_df, active_codes, cb_note, cbas_note


# ==============================================================================
# 建立整合籌碼面板（嚴格無偷看對齊 T 日收盤已知 -> T+1 開盤進場）
# ==============================================================================
def build_integrated_chip_stock_panel(start_5y, today_str):
    if not os.path.exists(STOCK_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {STOCK_CACHE_PATH}")

    df = pd.read_parquet(STOCK_CACHE_PATH)
    id_c = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_c].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for c in ["open", "max", "min", "close"]:
        df[c] = df[c].apply(sfloat)
    df = df[(df["close"] > 0) & (df["date"] >= start_5y)].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    df["vol_lots"] = df["vol_lots"].apply(sfloat) if "vol_lots" in df.columns else (df["Trading_Volume"].apply(sfloat) / 1000.0)

    codes = sorted(df["code"].unique().tolist())
    status_notes = {}

    # 1. 5 年權證自營商避險流
    if os.path.exists(DEALER_HEDGE_PATH):
        dh = pd.read_parquet(DEALER_HEDGE_PATH)
        dh["code"], dh["date"] = dh["code"].astype(str).str.strip(), dh["date"].astype(str).str.slice(0, 10)
        df = df.merge(dh[["code", "date", "dh_lots"]].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
        status_notes["warrant"] = f"✅ 本地 5 年權證避險流已就緒 ({dh['code'].nunique()}檔)"
    else:
        df["dh_lots"] = np.nan
        status_notes["warrant"] = "⚠️ 找不到 dealer_hedging_5y.parquet"

    # 2. 5 年融資融券換手
    mdf, m_note = fetch_or_load_margin_5y(codes, start_5y, today_str)
    status_notes["margin"] = m_note
    if not mdf.empty:
        df = df.merge(mdf, on=["code", "date"], how="left")

    # 3. 5 年集保大戶 (週五結算公告後，嚴格以 backward merge_asof 對齊至當日及次週交易日，零偷看)
    tdf, t_note = fetch_or_load_tdcc_5y(codes, start_5y, today_str)
    status_notes["tdcc"] = t_note
    if not tdf.empty:
        tdf = tdf.sort_values(["code", "date"]).reset_index(drop=True)
        g_td = tdf.groupby("code", group_keys=False)
        tdf["tdcc_big_chg1w"] = g_td["tdcc_big400_pct"].diff(1)
        tdf["tdcc_big_chg2w"] = g_td["tdcc_big400_pct"].diff(2)
        tdf["tdcc_holder_chg2w_pct"] = (tdf["tdcc_holders"] - g_td["tdcc_holders"].shift(2)) / g_td["tdcc_holders"].shift(2).replace(0, np.nan) * 100.0
        tdf["_dt"] = pd.to_datetime(tdf["date"])
        df["_dt"] = pd.to_datetime(df["date"])
        df = pd.merge_asof(
            df.sort_values("_dt"),
            tdf[["code", "_dt", "tdcc_big400_pct", "tdcc_big_chg1w", "tdcc_big_chg2w", "tdcc_holder_chg2w_pct"]].sort_values("_dt"),
            on="_dt", by="code", direction="backward"
        ).drop(columns=["_dt"]).sort_values(["code", "date"]).reset_index(drop=True)

    # 4. 5 年可轉債 CB 日線 ＆ CBAS 資產交換選擇權拆解流
    cdf, cbas_df, cb_codes, cb_note, cbas_note = fetch_or_load_cb_and_cbas_5y(set(codes), start_5y, today_str)
    status_notes["cb"] = cb_note
    status_notes["cbas"] = cbas_note
    if not cdf.empty:
        df = df.merge(cdf, on=["code", "date"], how="left")
    if not cbas_df.empty:
        df = df.merge(cbas_df, on=["code", "date"], how="left")
    df["has_cb_universe"] = df["code"].isin(cb_codes).astype(int)

    # 計算價量與籌碼衍生特徵
    g = df.groupby("code", group_keys=False)
    df["prev_c"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_c"]) / df["prev_c"].replace(0, np.nan) * 100.0
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_c"].replace(0, np.nan) * 100.0
    df["atr10_pct"] = g["range_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    vol_m20 = g["vol_lots"].transform(lambda s: s.rolling(20, min_periods=10).mean()).replace(0, np.nan)
    ma5 = g["close"].transform(lambda s: s.rolling(5).mean()).replace(0, np.nan)
    ma20 = g["close"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    df["bias_ma5"] = (df["close"] - ma5) / ma5 * 100.0
    df["bias_ma20"] = (df["close"] - ma20) / ma20 * 100.0
    df["bias_ma60"] = (df["close"] - ma60) / ma60 * 100.0

    for col, pfx in [("foreign_lots", "f"), ("trust_lots", "t")]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
            df[f"{pfx}_5d_r"] = g[col].transform(lambda s: s.rolling(5).sum()) / vol_m20
            df[f"{pfx}_20d_r"] = g[col].transform(lambda s: s.rolling(20).sum()) / vol_m20
        else:
            df[f"{pfx}_5d_r"], df[f"{pfx}_20d_r"] = 0.0, 0.0
    df["inst_5d_r"] = df["f_5d_r"] + df["t_5d_r"]

    # 權證特徵
    df["dh_lots_clean"] = pd.to_numeric(df["dh_lots"], errors="coerce").fillna(0.0)
    df["dh_1d_r"] = df["dh_lots_clean"] / vol_m20
    df["dh_5d_r"] = g["dh_lots_clean"].transform(lambda s: s.rolling(5).sum()) / vol_m20
    df["dh_20d_r"] = g["dh_lots_clean"].transform(lambda s: s.rolling(20).sum()) / vol_m20
    df["dh_z60"] = g["dh_lots_clean"].transform(
        lambda s: (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)
    ).fillna(0.0)
    df["dh_buy_streak3"] = g["dh_lots_clean"].transform(
        lambda s: ((s > 0) & (s.shift(1) > 0) & (s.shift(2) > 0)).astype(int)
    )

    # 融資融券特徵
    if "margin_bal" in df.columns:
        df["margin_bal"] = g["margin_bal"].ffill().fillna(0.0)
        df["short_bal"] = g["short_bal"].ffill().fillna(0.0)
        m_lag5 = g["margin_bal"].shift(5)
        m_lag10 = g["margin_bal"].shift(10)
        df["m_chg_5d_pct"] = np.where(m_lag5 >= 200, (df["margin_bal"] - m_lag5) / m_lag5 * 100.0, 0.0)
        df["m_chg_10d_pct"] = np.where(m_lag10 >= 200, (df["margin_bal"] - m_lag10) / m_lag10 * 100.0, 0.0)
        df["sr_ratio_pct"] = np.where(df["margin_bal"] >= 200, df["short_bal"] / df["margin_bal"] * 100.0, 0.0)

    # 可轉債 CB 與 CBAS 特徵
    if "cb_close" in df.columns:
        df["cb_close_ff"] = g["cb_close"].ffill().fillna(0.0)
        df["cb_vol_clean"] = pd.to_numeric(df["cb_vol"], errors="coerce").fillna(0.0)
        cb_vm20 = g["cb_vol_clean"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean()).replace(0, np.nan)
        df["cb_vol_r20"] = (df["cb_vol_clean"] / cb_vm20).fillna(0.0)
        prev_cb_c = g["cb_close_ff"].shift(1).replace(0, np.nan)
        df["cb_ret_1d"] = np.where(df["cb_close"].notna() & (prev_cb_c > 0), (df["cb_close"] - prev_cb_c) / prev_cb_c * 100.0, 0.0)
        # 甜蜜區爆量分數（供 M1 多因子測試）：CB 介於 101~128 元時的量比強度
        df["cb_sweet_vol"] = np.where((df["cb_close"] >= 101.0) & (df["cb_close"] <= 128.0), np.clip(df["cb_vol_r20"], 0.0, 10.0), 0.0)

    if "cbas_amt" in df.columns:
        df["cbas_amt_clean"] = pd.to_numeric(df["cbas_amt"], errors="coerce").fillna(0.0)
        df["cbas_5d_amt"] = g["cbas_amt_clean"].transform(lambda s: s.rolling(5, min_periods=1).sum())
        df["cbas_z60"] = g["cbas_5d_amt"].transform(
            lambda s: (s - s.rolling(60, min_periods=15).mean()) / s.rolling(60, min_periods=15).std().replace(0, np.nan)
        ).fillna(0.0)

    # 嚴格 T+1 開盤進場報酬
    en_op = g["open"].shift(-1)
    df["t1_gap_pct"] = (en_op - df["close"]) / df["close"].replace(0, np.nan) * 100.0
    for h in (1, 3, 5, 10, 20):
        ex_cl = g["close"].shift(-h)
        df[f"fwd_long_{h}d"] = (ex_cl - en_op) / en_op.replace(0, np.nan) * 100.0 - 0.25
        df[f"fwd_short_{h}d"] = (en_op - ex_cl) / en_op.replace(0, np.nan) * 100.0 - 0.30
    df["end_t20"] = g["date"].shift(-20)

    return df, status_notes


def eval_non_overlap_signal(df, mask_bool, horizon, side="long"):
    ret_col = f"fwd_{side}_{horizon}d"
    sub_all = df[mask_bool & df[ret_col].notna()].sort_values(["code", "date"])
    if sub_all.empty:
        return None

    code_date_idx = {}
    for c, grp in df.groupby("code", sort=False):
        code_date_idx[c] = {d: i for i, d in enumerate(grp["date"].astype(str))}

    picked_rets, picked_dates = [], []
    last_free_by_code = {}
    for _, r in sub_all.iterrows():
        c, d = str(r["code"]), str(r["date"])
        idx = code_date_idx[c][d]
        if idx < last_free_by_code.get(c, -1):
            continue
        picked_rets.append(float(r[ret_col]))
        picked_dates.append(d)
        last_free_by_code[c] = idx + horizon

    ra = np.array(picked_rets, float)
    oos_ra = np.array([r for r, d in zip(picked_rets, picked_dates) if d >= "2024-01-01"], float)
    return {
        "n": len(ra),
        "wr": round(float((ra > 0).mean() * 100.0), 1),
        "avg": round(float(ra.mean()), 2),
        "pf": _calc_pf(ra),
        "oos_n": len(oos_ra),
        "oos_pf": _calc_pf(oos_ra) if len(oos_ra) >= 5 else 0.0,
    }


def fmt_sig_result(title, res, hold_lbl):
    if res is None or res["n"] < 8:
        cnt = 0 if res is None else res["n"]
        return f"• {title} [{hold_lbl}]：樣本不足 ({cnt}筆)"
    tag = "🏆有效" if (res["pf"] >= 1.35 and res["oos_pf"] >= 1.25) else ("🔍微弱" if res["pf"] >= 1.10 else "❌無效")
    return (
        f"• <b>{title}</b> [{hold_lbl}]｜<b>{tag}</b>\n"
        f"  └ 5年 <b>{res['n']}筆</b>｜勝率 <b>{res['wr']}%</b>｜單筆均 <b>{res['avg']:+.2f}%</b>｜"
        f"5年PF <b>{res['pf']}</b>｜近3年OOS({res['oos_n']}筆) PF <b>{res['oos_pf']}</b>"
    )


# ==============================================================================
# 戰役 C：台指期夜盤專屬策略 (15:00 夜盤開盤進 -> 次早 08:45 日盤開盤平) 5 年實測
# ==============================================================================
def run_tx_night_session_audit(start_5y, today_str):
    lines = ["━━━━━━━━━━━━━━━━━━", "🌙 <b>【戰役 C：台指期夜盤專屬策略（15:00進 ➔ 隔早08:45平）5年無偷看實測】</b>"]

    if os.path.exists(TX_1M_CACHE_PATH):
        try:
            m1 = pd.read_parquet(TX_1M_CACHE_PATH, columns=["time"])
            t5 = m1["time"].astype(str).str.slice(0, 5)
            night_bars = int(((t5 >= "15:00") | (t5 <= "05:00")).sum())
            lines.append(f"🔎 本地 1分K 快取檢查：夜盤K棒數 <b>{night_bars:,} 根</b>（{'含夜盤1m' if night_bars > 1000 else '僅收錄日盤 08:45~13:45'}）")
        except Exception:
            pass

    tx_raw = fetch_finmind("TaiwanFuturesDaily", data_id="TX", start_date=start_5y, end_date=today_str)
    if tx_raw.empty or "trading_session" not in tx_raw.columns:
        return lines + ["⚠️ 無法取得 TaiwanFuturesDaily 日夜盤分盤資料。"]

    if "contract_date" in tx_raw.columns:
        cs = tx_raw["contract_date"].astype(str).str.strip()
        tx_raw = tx_raw[~cs.str.contains("/") & (cs.str.len() <= 6)].copy()
    for col in ["open", "max", "min", "close", "volume"]:
        tx_raw[col] = tx_raw[col].apply(sfloat)
    tx_raw = tx_raw[tx_raw["close"] > 0]

    day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date").sort_values("date").reset_index(drop=True)
    if day_df.empty or night_df.empty:
        return lines + ["⚠️ 夜盤 after_market 資料為空。"]

    # 以日盤交易日為主軸 left merge 夜盤，防止個別缺資料日造成索引錯位
    panel = day_df[["date", "open", "max", "min", "close"]].rename(
        columns={"open": "sig_d_op", "max": "sig_d_hi", "min": "sig_d_lo", "close": "sig_d_cl"}
    ).merge(
        night_df[["date", "open", "max", "min", "close"]].rename(
            columns={"open": "n_op", "max": "n_hi", "min": "n_lo", "close": "n_cl"}
        ),
        on="date", how="left"
    ).sort_values("date").reset_index(drop=True)

    valid_chk = panel.dropna(subset=["n_op", "sig_d_cl"]).copy()
    valid_chk["prev_d_cl"] = valid_chk["sig_d_cl"].shift(1)
    diff_prev = (valid_chk["n_op"] - valid_chk["prev_d_cl"]).abs().median()
    diff_same = (valid_chk["n_op"] - valid_chk["sig_d_cl"]).abs().median()

    if diff_prev <= diff_same:
        align_note = "期交所標準 T+1 歸屬（T-1日 13:45收盤決策 ➔ T日夜盤 15:00進 ➔ T日早盤 08:45平）"
        panel["en_night_op"] = panel["n_op"].shift(-1)
        panel["en_night_hi"] = panel["n_hi"].shift(-1)
        panel["en_night_lo"] = panel["n_lo"].shift(-1)
        panel["ex_next_day_op"] = panel["sig_d_op"].shift(-1)
    else:
        align_note = "同日曆日歸屬（T日 13:45收盤決策 ➔ T日夜盤 15:00進 ➔ T+1早盤 08:45平）"
        panel["en_night_op"] = panel["n_op"]
        panel["en_night_hi"] = panel["n_hi"]
        panel["en_night_lo"] = panel["n_lo"]
        panel["ex_next_day_op"] = panel["sig_d_op"].shift(-1)

    lines.append(f"🧭 夜盤時間軸自動校驗：{align_note} (15:00與前收中位價差 {diff_prev:.0f}點)")

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_5y, end_date=today_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        panel = panel.merge(inst.groupby("date")["diff_yi"].sum().rename("inst_yi"), on="date", how="left")
        panel = panel.merge(inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("f_yi"), on="date", how="left")
    else:
        panel["inst_yi"], panel["f_yi"] = 0.0, 0.0
    panel["inst_yi"] = panel["inst_yi"].fillna(0.0)
    panel["f_yi"] = panel["f_yi"].fillna(0.0)

    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)[["date", "txo_pc_bias20", "txo_vix_chg"]].drop_duplicates("date")
        panel = panel.merge(txo, on="date", how="left")
    panel["txo_pc_bias20"] = pd.to_numeric(panel.get("txo_pc_bias20", 0.0), errors="coerce").fillna(0.0)
    panel["txo_vix_chg"] = pd.to_numeric(panel.get("txo_vix_chg", 0.0), errors="coerce").fillna(0.0)

    panel["ret_d"] = (panel["sig_d_cl"] - panel["sig_d_cl"].shift(1)) / panel["sig_d_cl"].shift(1) * 100.0
    panel["ma20"] = panel["sig_d_cl"].rolling(20).mean()
    panel["bias20"] = (panel["sig_d_cl"] - panel["ma20"]) / panel["ma20"] * 100.0
    panel["atr3"] = (panel["sig_d_hi"] - panel["sig_d_lo"]).rolling(3).mean().fillna(250.0)
    panel = panel.dropna(subset=["en_night_op", "ex_next_day_op", "bias20"]).reset_index(drop=True)

    def _sim_night(mask_b, is_long=True, cost_pts=6.0):
        sub = panel[mask_b].copy()
        if len(sub) < 10:
            return None
        en = sub["en_night_op"].to_numpy(float)
        hi = sub["en_night_hi"].to_numpy(float)
        lo = sub["en_night_lo"].to_numpy(float)
        ex = sub["ex_next_day_op"].to_numpy(float)
        sl = np.clip(sub["atr3"].to_numpy(float) * 0.60, 90.0, 500.0)

        if is_long:
            hit_sl = (en - lo) >= sl
            raw = np.where(hit_sl, -sl, ex - en)
        else:
            hit_sl = (hi - en) >= sl
            raw = np.where(hit_sl, -sl, en - ex)
        net = raw - cost_pts
        r_arr = net / sl
        oos_r = r_arr[sub["date"].to_numpy(str) >= "2024-01-01"]
        return {
            "n": len(net), "wr": round(float((net > 0).mean() * 100.0), 1),
            "avg_pts": round(float(net.mean()), 1), "tot_pts": int(round(net.sum(), 0)),
            "pf": _calc_pf(r_arr), "oos_pf": _calc_pf(oos_r) if len(oos_r) >= 5 else 0.0
        }

    tests = [
        ("N0｜每日夜盤無腦做多基準 (15:00買➔08:45平)", panel["en_night_op"] > 0, True),
        ("N1｜外資大買≥150億＋站月線順勢夜盤多", (panel["f_yi"] >= 150) & (panel["bias20"] > 0) & (panel["ret_d"] > 0), True),
        ("N2｜日盤急殺≤-1.2%超跌夜盤搶反彈多", (panel["ret_d"] <= -1.2) & (panel["bias20"] >= -4.5) & (panel["txo_pc_bias20"] > -5.0), True),
        ("N3｜法人大賣≤-150億＋破月線＋TXO偏空夜盤空", (panel["inst_yi"] <= -150) & (panel["bias20"] < 0) & (panel["txo_pc_bias20"] < 0), False),
    ]
    for ttl, m_b, is_l in tests:
        r = _sim_night(m_b, is_long=is_l)
        if not r:
            lines.append(f"• {ttl}：樣本不足")
        else:
            verdict = "🏆具夜盤Alpha" if (r["pf"] >= 1.35 and r["oos_pf"] >= 1.25 and r["avg_pts"] >= 15.0) else "❌無顯著優勢"
            lines.append(
                f"• <b>{ttl}</b>｜<b>{verdict}</b>\n"
                f"  └ 5年 <b>{r['n']}筆</b>｜勝率 <b>{r['wr']}%</b>｜均 <b>{r['avg_pts']:+.1f}點</b>｜"
                f"總 <b>{r['tot_pts']:+,}點</b>｜R-PF <b>{r['pf']}</b> (近3年OOS PF <b>{r['oos_pf']}</b>)"
            )
    return lines


# ==============================================================================
# 戰役 D：將 Sponsor 新籌碼因子 (融資/集保大戶/CB/CBAS) 注入 M1 (T+20) 盲測檢驗
# ==============================================================================
def run_battle_d_m1_chip_injection(df):
    lines = ["━━━━━━━━━━━━━━━━━━", "🧬 <b>【戰役 D：Sponsor 新籌碼因子注入第7主力 M1 (T+20) 3年盲測增益檢驗】</b>"]
    g = df.groupby("code", group_keys=False)

    work = df.copy()
    for w in (5, 10, 20, 60):
        work[f"mom_{w}d"] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
    work["ret_std_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20).std())
    work["ret_std_40d"] = g["ret_1d"].transform(lambda s: s.rolling(40).std())
    work["vol_comp_10_60"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    up_v = np.where(work["ret_1d"] > 0, work["vol_lots"], 0.0)
    dn_v = np.where(work["ret_1d"] < 0, work["vol_lots"], 0.0)
    work["up_dn_vol_20d"] = pd.Series(up_v, index=work.index).groupby(work["code"]).transform(lambda s: s.rolling(20).sum()) / pd.Series(dn_v, index=work.index).groupby(work["code"]).transform(lambda s: s.rolling(20).sum()).replace(0, np.nan)
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    work["pos_60d"] = (work["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)
    in_r = (work["close"] - work["open"]) / work["open"].replace(0, np.nan)
    work["in_sum_20d"] = pd.Series(in_r, index=work.index).groupby(work["code"]).transform(lambda s: s.rolling(20).sum())

    base_pool = [
        "mom_5d", "mom_10d", "mom_20d", "mom_60d", "ret_std_20d", "ret_std_40d",
        "vol_comp_10_60", "up_dn_vol_20d", "bias_ma20", "bias_ma60", "pos_60d",
        "in_sum_20d", "f_5d_r", "f_20d_r", "t_5d_r", "t_20d_r", "dh_5d_r", "dh_20d_r", "dh_z60"
    ]
    sponsor_new = [
        c for c in (
            "m_chg_5d_pct", "m_chg_10d_pct", "sr_ratio_pct",
            "tdcc_big400_pct", "tdcc_big_chg1w", "tdcc_big_chg2w", "tdcc_holder_chg2w_pct",
            "cb_vol_r20", "cb_sweet_vol", "cbas_z60"
        ) if c in work.columns and work[c].notna().sum() > 500
    ]
    if not sponsor_new:
        return lines + ["ℹ️ 尚無足夠新籌碼欄位可供注入比較。"]

    full_pool = base_pool + sponsor_new
    work = work.dropna(subset=["mom_60d", "ret_std_40d"]).reset_index(drop=True)
    for f in full_pool:
        work[f] = pd.to_numeric(work[f], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    med = work.groupby("date")["fwd_long_20d"].transform("median")
    work["win_med20"] = np.where(work["fwd_long_20d"].notna(), (work["fwd_long_20d"] > med).astype(float), np.nan)
    work["_yq"] = pd.to_datetime(work["date"]).dt.to_period("Q").astype(str)
    oos_qs = sorted(work[work["date"] >= "2024-01-01"]["_yq"].unique().tolist())

    rank_f = work.groupby("date")[full_pool].rank(pct=True) - 0.5
    rank_y = work.groupby("date")["fwd_long_20d"].rank(pct=True) - 0.5

    lgb_p = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.03,
        "num_leaves": 12, "max_depth": 3, "min_child_samples": 100,
        "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8,
        "reg_alpha": 3.0, "reg_lambda": 5.0, "n_estimators": 140,
        "random_state": 42, "n_jobs": -1, "verbose": -1,
    }

    work["p_base"], work["p_spon"] = np.nan, np.nan
    picked_sponsor_counts = {}

    for yq in oos_qs:
        q_idx = work[work["_yq"] == yq].index
        q_start = str(work.loc[q_idx, "date"].min())
        tr = work[(work["end_t20"] < q_start) & work["fwd_long_20d"].notna()]
        if len(tr) < 5000:
            continue

        ic_day = rank_f.loc[tr.index].multiply(rank_y.loc[tr.index], axis=0).groupby(tr["date"]).mean()
        icir_all = (ic_day.mean() / ic_day.std().replace(0, np.nan)).abs().dropna().sort_values(ascending=False)
        recent_tr = tr[tr["date"] >= sorted(tr["date"].unique())[-200]]

        def _pick9(cand_list):
            sub_c = [c for c in icir_all.index if c in cand_list]
            cmat = recent_tr[sub_c].corr(method="spearman").abs().fillna(0.0)
            res9 = []
            for fn in sub_c:
                if not any(float(cmat.loc[fn, sf]) >= 0.72 for sf in res9):
                    res9.append(fn)
                if len(res9) >= 9:
                    break
            return res9

        b9 = _pick9(base_pool)
        s9 = _pick9(full_pool)
        for sf in s9:
            if sf in sponsor_new:
                picked_sponsor_counts[sf] = picked_sponsor_counts.get(sf, 0) + 1

        mb = lgb.LGBMClassifier(**lgb_p)
        mb.fit(tr[b9], tr["win_med20"].astype(int))
        work.loc[q_idx, "p_base"] = mb.predict_proba(work.loc[q_idx, b9])[:, 1]

        ms = lgb.LGBMClassifier(**lgb_p)
        ms.fit(tr[s9], tr["win_med20"].astype(int))
        work.loc[q_idx, "p_spon"] = ms.predict_proba(work.loc[q_idx, s9])[:, 1]

    # 以同股不疊倉 5 槽模擬 2024~2026 OOS Top 5 選股表現
    oos = work[(work["date"] >= "2024-01-01") & work["p_base"].notna() & work["fwd_long_20d"].notna() & work["end_t20"].notna()].copy()
    all_d = sorted(oos["date"].unique().tolist())

    def _sim5(col_p):
        top5 = oos.sort_values(["date", col_p], ascending=[True, False]).groupby("date", sort=False).head(5)
        by_d = {d: grp for d, grp in top5.groupby("date", sort=False)}
        active, rets, ex_map = {}, [], {}
        for d in all_d:
            active = {c: ex for c, ex in active.items() if ex > d}
            if len(active) >= 5 or d not in by_d:
                continue
            added = 0
            for _, r in by_d[d].iterrows():
                if len(active) >= 5 or added >= 2:
                    break
                c = str(r["code"])
                if c in active:
                    continue
                ex_d = str(r["end_t20"])
                ret_v = float(r["fwd_long_20d"])
                active[c] = ex_d
                added += 1
                rets.append(ret_v)
                ex_map[ex_d] = ex_map.get(ex_d, 0.0) + ret_v * 0.10
        ra = np.array(rets, float)
        eq = pd.Series([ex_map.get(d, 0.0) for d in all_d], index=all_d)
        return len(ra), (ra > 0).mean() * 100.0, ra.mean(), _calc_pf(ra), eq.sum(), _calc_mdd(eq.to_numpy(float))

    nb, wrb, avgb, pfb, eqb, mddb = _sim5("p_base")
    ns, wrs, avgs, pfs, eqs, mdds = _sim5("p_spon")

    picked_txt = (
        "、".join(f"<code>{k}</code>({v}/{len(oos_qs)}季入選)" for k, v in sorted(picked_sponsor_counts.items(), key=lambda x: -x[1]))
        if picked_sponsor_counts else "無新因子排進前9名 (現有價量法人因子ICIR仍較高)"
    )
    lines.append(f"🏅 自動通過 |ICIR| 擠進 Top 9 之新籌碼因子：{picked_txt}")
    lines.append(f"• <b>① 原版 M1 因子池</b>：{nb}筆｜勝率 <b>{wrb:.1f}%</b>｜單筆均 <b>{avgb:+.2f}%</b>｜PF <b>{pfb}</b>｜3年淨值 <b>{eqb:+.1f}%</b> (MDD -{mddb:.1f}%)")
    lines.append(f"• <b>② 注入 Sponsor 籌碼池</b>：{ns}筆｜勝率 <b>{wrs:.1f}%</b>｜單筆均 <b>{avgs:+.2f}%</b>｜PF <b>{pfs}</b>｜3年淨值 <b>{eqs:+.1f}%</b> (MDD -{mdds:.1f}%)")
    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")

    df, notes = build_integrated_chip_stock_panel(start_5y, today_str)

    sec_head = [
        f"🕵️ <b>【Sponsor籌碼全開 (權證/融資/集保大戶/CB/CBAS) ＆ 台指夜盤 5年實測】</b>（{today_str}）",
        f"📦 FinMind Sponsor 資料源載入狀態：\n"
        f"  • 權證避險：{notes.get('warrant')}\n"
        f"  • 融資融券：{notes.get('margin')}\n"
        f"  • 集保大戶：{notes.get('tdcc')}\n"
        f"  • 可轉債CB：{notes.get('cb')}\n"
        f"  • CBAS拆解：{notes.get('cbas')}",
        "━━━━━━━━━━━━━━━━━━",
        "⚡ <b>【戰役 A：權證異動 5 年事件研究（單日暴買隔日沖 vs 連續鎖倉）】</b>"
    ]

    w_tests = [
        ("W1a｜單日權證極端暴買追多 (Z60≥2.5 & 佔均量≥8%)", (df["dh_z60"] >= 2.5) & (df["dh_1d_r"] >= 0.08), 1, "long", "抱1日"),
        ("W1b｜單日權證暴買抱波段 (Z60≥2.5 & 佔均量≥8%)", (df["dh_z60"] >= 2.5) & (df["dh_1d_r"] >= 0.08), 5, "long", "抱5日"),
        ("W1c｜權證隔日沖反轉空 (Z60≥2.8 & 昨漲≥4% & T+1開高≥0.5%)", (df["dh_z60"] >= 2.8) & (df["ret_1d"] >= 4.0) & (df["t1_gap_pct"] >= 0.5), 1, "short", "T+1開盤空當日補"),
        ("W2｜權證連3日鎖倉吸籌多 (連3買 & 5日佔量≥12% & 月乖離0~7%)", (df["dh_buy_streak3"] == 1) & (df["dh_5d_r"] >= 0.12) & (df["bias_ma20"] >= 0.0) & (df["bias_ma20"] <= 7.0), 10, "long", "抱10日多"),
        ("W3｜權證連續倒貨破線空 (5日賣超佔量≤-12% & 初破月線0~-5%)", (df["dh_5d_r"] <= -0.12) & (df["bias_ma20"] < 0.0) & (df["bias_ma20"] >= -5.0), 5, "short", "抱5日空"),
    ]
    for ttl, m_b, h, sd, h_lbl in w_tests:
        sec_head.append(fmt_sig_result(ttl, eval_non_overlap_signal(df, m_b, h, sd), h_lbl))

    sec_chip = [
        "━━━━━━━━━━━━━━━━━━",
        "🏦 <b>【戰役 B：主力收貨/倒貨替代方案（融資換手 ＋ 集保大戶 ＋ CB/CBAS）5年實測】</b>"
    ]
    if "m_chg_10d_pct" in df.columns:
        c_tests = [
            ("C1a｜散戶融資退場＋價穩站月線收貨多 (10日資減≥5% & 月乖離0~6%)", (df["m_chg_10d_pct"] <= -5.0) & (df["bias_ma20"] >= 0.0) & (df["bias_ma20"] <= 6.0) & ((df["inst_5d_r"] > 0) | (df["dh_5d_r"] > 0.05)), 10, "long", "抱10日多"),
            ("C1b｜散戶融資退場＋法人買超長波段收貨多", (df["m_chg_10d_pct"] <= -5.0) & (df["bias_ma20"] >= 0.0) & (df["bias_ma20"] <= 6.0) & (df["inst_5d_r"] >= 0.10), 20, "long", "抱20日多"),
            ("C2｜高檔融資暴增接刀＋初破月線空 (10日資增≥8% & 法人賣 & 券資比≤20%)", (df["m_chg_10d_pct"] >= 8.0) & (df["bias_ma20"] < 0.0) & (df["bias_ma20"] >= -4.5) & (df["inst_5d_r"] < 0.0) & (df["sr_ratio_pct"] <= 20.0), 5, "short", "抱5日空"),
        ]
        for ttl, m_b, h, sd, h_lbl in c_tests:
            sec_chip.append(fmt_sig_result(ttl, eval_non_overlap_signal(df, m_b, h, sd), h_lbl))

    if "tdcc_big_chg2w" in df.columns:
        t_tests = [
            ("C3a｜集保400張大戶2週增≥1%＋散戶人數減吸籌多", (df["tdcc_big_chg2w"] >= 1.0) & (df["tdcc_holder_chg2w_pct"] <= -1.0) & (df["bias_ma20"] >= -1.0) & (df["bias_ma20"] <= 7.0), 20, "long", "抱20日多"),
            ("C3b｜集保400張大戶連增＋資減價穩共振收貨多", (df["tdcc_big_chg2w"] >= 0.5) & (df.get("m_chg_10d_pct", 0.0) <= -3.0) & (df["bias_ma20"] >= 0.0) & (df["bias_ma20"] <= 7.0), 20, "long", "抱20日多"),
            ("C3c｜集保400張大戶2週減≥1.2%＋散戶暴增＋破月線派發空", (df["tdcc_big_chg2w"] <= -1.2) & (df["tdcc_holder_chg2w_pct"] >= 1.5) & (df["bias_ma20"] < 0.0) & (df["bias_ma20"] >= -5.0), 10, "short", "抱10日空"),
        ]
        for ttl, m_b, h, sd, h_lbl in t_tests:
            sec_chip.append(fmt_sig_result(ttl, eval_non_overlap_signal(df, m_b, h, sd), h_lbl))

    if "cb_vol_r20" in df.columns:
        cb_tests = [
            ("C4a｜可轉債CB甜蜜區(101~128元)爆量≥2.5倍點火多", (df["cb_vol_r20"] >= 2.5) & (df["cb_close"] >= 101.0) & (df["cb_close"] <= 128.0) & (df["bias_ma20"] <= 8.0), 20, "long", "抱20日多"),
            ("C4b｜可轉債CB甜蜜區價量齊揚(≥102元 & CB漲≥0.8% & 量≥2倍)", (df["cb_vol_r20"] >= 2.0) & (df["cb_ret_1d"] >= 0.8) & (df["cb_close"] >= 102.0) & (df["cb_close"] <= 128.0) & (df["bias_ma20"] <= 8.0), 10, "long", "抱10日多"),
            ("C4c｜可轉債高溢價(≥130元)爆量＋現貨破5日線轉弱空", (df["cb_vol_r20"] >= 2.5) & (df["cb_close"] >= 130.0) & (df["bias_ma5"] < 0.0), 5, "short", "抱5日空"),
        ]
        for ttl, m_b, h, sd, h_lbl in cb_tests:
            sec_chip.append(fmt_sig_result(ttl, eval_non_overlap_signal(df, m_b, h, sd), h_lbl))

    if "cbas_z60" in df.columns and (df["cbas_z60"] > 1.5).sum() >= 8:
        cbas_mask = (df["cbas_z60"] >= 1.8) & (df["bias_ma20"] >= -2.0) & (df["bias_ma20"] <= 8.0)
        sec_chip.append(fmt_sig_result("C4d｜CBAS選擇權5日拆解爆量(Z60≥1.8)主力槓桿鎖倉多", eval_non_overlap_signal(df, cbas_mask, 20, "long"), "抱20日多"))

    sec_m1_inject = run_battle_d_m1_chip_injection(df)
    sec_night = run_tx_night_session_audit(start_5y, today_str)

    send_chunked_telegram([sec_head, sec_chip, sec_m1_inject + sec_night])


if __name__ == "__main__":
    main()
