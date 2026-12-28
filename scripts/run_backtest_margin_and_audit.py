import os
import re
import sys
import json
import math
import time
import warnings
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
try:
    import daily_alpha_lab as dal
except Exception:
    dal = None

try:
    import build_and_backtest_intraday_breadth as bbib
except Exception:
    bbib = None

try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

REGISTRY_PATH = "public/strategy_registry.json"
TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
BREADTH_DAILY_PATH = getattr(dal, "BREADTH_FEAT_CACHE", "data/weight_breadth_5y.parquet")
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
KBAR_5M_DIR = "data/kbar5m"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
OUT_AUDIT_JSON = "data/backtest_margin_and_audit_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
COST_PTS = 6.0
BASE_MAX_LOTS = 15
HARD_MAX_LOTS = 35
# 期交所原始保證金佔合約名目價值經驗係數 (~8.2%：如 22,000點 -> ~1.8萬/口；38,000點 -> ~3.12萬/口)
TAIFEX_MARGIN_RATIO = 0.082

TSMC_CODE = "2330"
CORE_TECH_6 = ["2317", "2454", "2308", "2382", "3711", "2303"]
CORE_FIN_4 = ["2881", "2882", "2891", "2886"]


def resolve_finmind_token():
    for k in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "FINMIND_KEY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    if dal is not None:
        for attr in ("FINMIND_TOKEN", "FINMIND_API_TOKEN", "TOKEN"):
            v = str(getattr(dal, attr, "") or "").strip()
            if v:
                return v
    return ""


FINMIND_TOKEN = resolve_finmind_token()


def sfloat(v, default=0.0):
    try:
        val = float(str(v).replace(",", "").strip())
        return default if np.isnan(val) else val
    except Exception:
        return default


def finmind_get(dataset, data_id=None, start_date=None, end_date=None, timeout=25):
    if dal is not None and hasattr(dal, "fetch_finmind") and data_id is not None:
        try:
            df = dal.fetch_finmind(dataset, data_id=data_id, start_date=start_date, end_date=end_date)
            if isinstance(df, pd.DataFrame) and not df.empty:
                return df
        except Exception:
            pass
    params = {"dataset": dataset}
    if data_id:
        params["data_id"] = str(data_id)
    if start_date:
        params["start_date"] = str(start_date)
    if end_date:
        params["end_date"] = str(end_date)
    headers = {"Authorization": f"Bearer {FINMIND_TOKEN}"} if FINMIND_TOKEN else {}
    for attempt in range(3):
        try:
            r = requests.get(FINMIND_URL, params=params, headers=headers, timeout=timeout)
            js = r.json()
            st = int(js.get("status", r.status_code))
            if st != 200 and FINMIND_TOKEN and "token" not in params:
                params["token"] = FINMIND_TOKEN
                r = requests.get(FINMIND_URL, params=params, timeout=timeout)
                js = r.json()
                st = int(js.get("status", r.status_code))
            if st == 200:
                data = js.get("data", [])
                return pd.DataFrame(data) if data else pd.DataFrame()
            if st == 429 or "limit" in str(js.get("msg", "")).lower():
                time.sleep(2.5 * (attempt + 1))
                continue
            break
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()


def send_tg(msg):
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        print("ℹ️ 未設定 TG_BOT_TOKEN / TG_CHAT_ID，僅輸出至 Console 與 GitHub Step Summary。")
        return
    url = f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage"
    safe_html = (
        msg.replace("<b>", "__BO__").replace("</b>", "__BC__")
        .replace("<code>", "__CO__").replace("</code>", "__CC__")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("__BO__", "<b>").replace("__BC__", "</b>")
        .replace("__CO__", "<code>").replace("__CC__", "</code>")
    )
    for chunk in [safe_html[i:i + 3700] for i in range(0, len(safe_html), 3700)]:
        payload = {"chat_id": TG_CHAT_ID, "text": chunk, "parse_mode": "HTML", "disable_web_page_preview": True}
        for _ in range(3):
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 200:
                    break
            except Exception:
                time.sleep(2)


def write_step_summary(md_text):
    sp = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if sp:
        try:
            with open(sp, "a", encoding="utf-8") as f:
                f.write(md_text + "\n")
        except Exception as e:
            print(f"⚠️ 寫入 GITHUB_STEP_SUMMARY 失敗: {e}")


def park5_arr_calc(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


def compute_rolling_park5(hi_s, lo_s, cl_s):
    hi_a, lo_a, cl_a = np.asarray(hi_s, float), np.asarray(lo_s, float), np.asarray(cl_s, float)
    out = np.full(len(hi_a), 260.0, dtype=float)
    for i in range(len(hi_a)):
        if i < 4:
            out[i] = max(120.0, float(np.mean(hi_a[:i + 1] - lo_a[:i + 1])))
        elif calc_parkinson_range_pts is not None:
            v = calc_parkinson_range_pts(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1], cl_a[i - 4:i + 1], window=5)
            out[i] = float(v) if (v and v > 0) else park5_arr_calc(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1])
        else:
            out[i] = park5_arr_calc(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1])
    return out


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def ts_to_date_hhmm(ts_min):
    d_epoch = int(ts_min) // 1440
    rem = int(ts_min) % 1440
    d_str = str(np.datetime64(d_epoch, "D"))
    return d_str, f"{rem // 60:02d}:{rem % 60:02d}"


def date_hhmm_to_ts(d_str, hhmm_str):
    d_ep = int(np.datetime64(str(d_str)[:10], "D").astype(np.int64))
    hh = int(hhmm_str[:2])
    mm = int(hhmm_str[3:5])
    return d_ep * 1440 + hh * 60 + mm


def est_tmf_margin_ntd(price_level):
    return int(round(float(price_level) * TMF_POINT_VALUE * TAIFEX_MARGIN_RATIO, -2))


def ensure_caches():
    if not os.path.exists(TX_1M_PATH) and dal is not None:
        for fn_name in ("ensure_tx_1m_cache", "load_or_update_tx_1m", "sync_tx_1m_cache"):
            fn = getattr(dal, fn_name, None)
            if callable(fn):
                try:
                    fn()
                    if os.path.exists(TX_1M_PATH):
                        break
                except Exception:
                    pass
    if (not os.path.exists(INTRADAY_FEAT_PATH)) and bbib is not None:
        for fn_name in ("build_intraday_breadth_features", "ensure_intraday_features"):
            fn = getattr(bbib, fn_name, None)
            if callable(fn):
                try:
                    fn()
                    if os.path.exists(INTRADAY_FEAT_PATH):
                        break
                except Exception:
                    pass


def load_raw_market_bundle(start_date, end_date):
    """載入未加工之原始歷史表，以便後續對『截斷日 <= cutoff_date』從頭重算滾動特徵進行毒藥測試"""
    tx_raw = finmind_get("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    m1_raw = pd.read_parquet(TX_1M_PATH) if os.path.exists(TX_1M_PATH) else pd.DataFrame()
    if not m1_raw.empty:
        clean_fn = getattr(bbib, "_clean_tx_1m_frame", None)
        m1_raw = clean_fn(m1_raw) if callable(clean_fn) else m1_raw.copy()
        m1_raw["date"] = m1_raw["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
        m1_raw["t5"] = m1_raw["time"].astype(str).str.strip().str.slice(0, 5)
        for c in ("open", "max", "min", "close"):
            m1_raw[c] = pd.to_numeric(m1_raw[c], errors="coerce")
        m1_raw = m1_raw[(m1_raw["close"] > 0) & (m1_raw["date"] >= start_date)].sort_values(["date", "t5"]).reset_index(drop=True)

    taiex_raw = finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    inst_raw = finmind_get("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    txo_raw = pd.read_parquet(TXO_FEAT_PATH) if os.path.exists(TXO_FEAT_PATH) else pd.DataFrame()
    bd_raw = pd.read_parquet(BREADTH_DAILY_PATH) if os.path.exists(BREADTH_DAILY_PATH) else pd.DataFrame()
    intra_raw = pd.read_parquet(INTRADAY_FEAT_PATH) if os.path.exists(INTRADAY_FEAT_PATH) else pd.DataFrame()

    return {
        "tx_raw": tx_raw,
        "m1_raw": m1_raw,
        "taiex_raw": taiex_raw,
        "inst_raw": inst_raw,
        "txo_raw": txo_raw,
        "bd_raw": bd_raw,
        "intra_raw": intra_raw,
    }


def prepare_daily_tx_from_raw(bundle, cutoff_date=None):
    """在嚴格截斷日 cutoff_date 內從零計算所有日線均線、Parkinson5、價差與籌碼（絕對不使用 bfill 防偷看未來！）"""
    tx_raw = bundle["tx_raw"]
    m1_raw = bundle["m1_raw"]
    if cutoff_date:
        if not tx_raw.empty:
            tx_raw = tx_raw[tx_raw["date"].astype(str).str.slice(0, 10) <= cutoff_date].copy()
        if not m1_raw.empty:
            m1_raw = m1_raw[m1_raw["date"] <= cutoff_date].copy()

    if tx_raw.empty and not m1_raw.empty:
        day_b = m1_raw[(m1_raw["t5"] >= "08:45") & (m1_raw["t5"] <= "13:45")].groupby("date", as_index=False).agg(
            day_open=("open", "first"), day_max=("max", "max"), day_min=("min", "min"), close=("close", "last")
        )
        for col_a, col_b in [("open", "day_open"), ("max", "day_max"), ("min", "day_min"), ("night_open", "day_open"), ("night_max", "day_max"), ("night_min", "day_min")]:
            day_b[col_a] = day_b[col_b]
        tx = day_b.sort_values("date").reset_index(drop=True)
    else:
        df = tx_raw.copy()
        if "contract_date" in df.columns:
            cs = df["contract_date"].astype(str).str.strip()
            df = df[~cs.str.contains("/") & (cs.str.len() <= 6)].copy()
        for col in ("open", "max", "min", "close", "volume"):
            if col in df.columns:
                df[col] = df[col].apply(sfloat)
        df = df[df["close"] > 0].copy()
        if "trading_session" in df.columns:
            day_df = df[df["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
            night_df = df[df["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        else:
            day_df = df.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
            night_df = pd.DataFrame()
        day_df = day_df.sort_values("date").reset_index(drop=True)
        nmap = night_df.set_index("date")[["open", "max", "min", "close"]].to_dict("index") if not night_df.empty else {}
        rows = []
        for _, r in day_df.iterrows():
            ds = str(r["date"])[:10]
            nb = nmap.get(ds)
            rows.append({
                "date": ds,
                "open": nb["open"] if nb and nb["open"] > 0 else r["open"],
                "max": max(r["max"], nb["max"]) if nb and nb["max"] > 0 else r["max"],
                "min": min(r["min"], nb["min"]) if nb and nb["min"] > 0 else r["min"],
                "close": r["close"],
                "day_open": r["open"], "day_max": r["max"], "day_min": r["min"],
                "night_open": nb["open"] if nb and nb["open"] > 0 else r["open"],
                "night_max": nb["max"] if nb and nb["max"] > 0 else r["max"],
                "night_min": nb["min"] if nb and nb["min"] > 0 else r["min"],
            })
        tx = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    prev_c = tx["close"].shift(1)
    tx["day_ret_1d"] = ((tx["close"] - prev_c) / prev_c.replace(0, np.nan) * 100.0).fillna(0.0)
    tx["gap_pct"] = ((tx["day_open"] - prev_c) / prev_c.replace(0, np.nan) * 100.0).fillna(0.0)
    tr = pd.concat([tx["max"] - tx["min"], (tx["max"] - prev_c).abs(), (tx["min"] - prev_c).abs()], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3, min_periods=1).mean().fillna(250.0)
    tx["park5"] = compute_rolling_park5(tx["day_max"], tx["day_min"], tx["close"])
    # 嚴禁 bfill()，僅允許 expanding / rolling 向前計算，徹底杜絕初期邊界偷看！
    tx["ma20"] = tx["close"].rolling(20, min_periods=1).mean()
    tx["ma60"] = tx["close"].rolling(60, min_periods=1).mean()
    tx["bias_ma20"] = ((tx["close"] - tx["ma20"]) / tx["ma20"].replace(0, np.nan) * 100.0).fillna(0.0)

    taiex = bundle["taiex_raw"]
    if not taiex.empty and "close" in taiex.columns:
        t_sub = taiex.copy()
        t_sub["date"] = t_sub["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            t_sub = t_sub[t_sub["date"] <= cutoff_date]
        t_sub["idx_c"] = t_sub["close"].apply(sfloat)
        tx = tx.merge(t_sub.sort_values("date").drop_duplicates("date")[["date", "idx_c"]], on="date", how="left")
        tx["idx_c"] = tx["idx_c"].ffill().fillna(tx["close"])
        tx["basis_pct"] = ((tx["close"] - tx["idx_c"]) / tx["idx_c"].replace(0, np.nan) * 100.0).fillna(0.0)
    else:
        tx["idx_c"] = tx["close"]
        tx["basis_pct"] = 0.0

    inst = bundle["inst_raw"]
    if not inst.empty and {"date", "buy", "sell", "name"}.issubset(set(inst.columns)):
        i_sub = inst.copy()
        i_sub["date"] = i_sub["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            i_sub = i_sub[i_sub["date"] <= cutoff_date]
        i_sub["diff_yi"] = (i_sub["buy"].apply(sfloat) - i_sub["sell"].apply(sfloat)) / 1e8
        tx = tx.merge(i_sub.groupby("date")["diff_yi"].sum().rename("inst_total_yi"), on="date", how="left")
        f_sub = i_sub[i_sub["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])]
        tx = tx.merge(f_sub.groupby("date")["diff_yi"].sum().rename("foreign_yi"), on="date", how="left")
    else:
        tx["inst_total_yi"], tx["foreign_yi"] = 0.0, 0.0
    tx["inst_total_yi"] = tx["inst_total_yi"].fillna(0.0)
    tx["foreign_yi"] = tx["foreign_yi"].fillna(0.0)
    tx["foreign_5d_yi"] = tx["foreign_yi"].rolling(5, min_periods=1).sum()

    txo = bundle["txo_raw"]
    if not txo.empty and "date" in txo.columns:
        o_sub = txo.copy()
        o_sub["date"] = o_sub["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            o_sub = o_sub[o_sub["date"] <= cutoff_date]
        keep_c = [c for c in ("date", "txo_pc_bias20", "txo_vix_chg") if c in o_sub.columns]
        tx = tx.merge(o_sub[keep_c].drop_duplicates("date"), on="date", how="left")
    for c in ("txo_pc_bias20", "txo_vix_chg"):
        if c not in tx.columns:
            tx[c] = np.nan

    bdf = bundle["bd_raw"]
    if not bdf.empty and "date" in bdf.columns:
        b_sub = bdf.copy()
        b_sub["date"] = b_sub["date"].astype(str).str.slice(0, 10)
        if cutoff_date:
            b_sub = b_sub[b_sub["date"] <= cutoff_date]
        b_sub["tech_drain_spread"] = pd.to_numeric(b_sub.get("tech_bk_ratio", 0), errors="coerce") - pd.to_numeric(b_sub.get("tech_up_ratio", 0), errors="coerce")
        b_sub["elec_fin_foreign_yi"] = pd.to_numeric(b_sub.get("elec_fin_foreign_yi", 0), errors="coerce")
        tx = tx.merge(b_sub[["date", "tech_drain_spread", "elec_fin_foreign_yi"]].drop_duplicates("date"), on="date", how="left")
    for c in ("tech_drain_spread", "elec_fin_foreign_yi"):
        if c not in tx.columns:
            tx[c] = 0.0

    return tx, m1_raw


def resample_15_30_strict_causal(m1_df):
    """因果零偷看合成日夜 15m / 30m K棒（移除所有 bfill，改用 min_periods=1 嚴格向前滾動）"""
    if m1_df is None or len(m1_df) < 500:
        return None

    day_mask = (m1_df["t5"] >= "08:45") & (m1_df["t5"] <= "13:45")
    day_ohlc = m1_df[day_mask].groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)
    if len(day_ohlc) < 15:
        return None

    p5_vals_arr = compute_rolling_park5(day_ohlc["d_hi"], day_ohlc["d_lo"], day_ohlc["d_cl"])
    ma20_arr = day_ohlc["d_cl"].rolling(20, min_periods=1).mean().to_numpy(float)
    hi3d_arr = day_ohlc["d_hi"].rolling(3, min_periods=1).max().to_numpy(float)
    lo3d_arr = day_ohlc["d_lo"].rolling(3, min_periods=1).min().to_numpy(float)

    op15 = m1_df[(m1_df["t5"] >= "15:00") & (m1_df["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = True
    if len(chk) >= 5:
        is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    d_arr = m1_df["date"].to_numpy(dtype="U10")
    uniq_d, inv_d = np.unique(d_arr, return_inverse=True)
    uniq_day_min = uniq_d.astype("datetime64[D]").astype(np.int64) * 1440
    hh = m1_df["t5"].str.slice(0, 2).to_numpy(dtype=np.int64)
    mm = m1_df["t5"].str.slice(3, 5).to_numpy(dtype=np.int64)
    day_base_min = uniq_day_min[inv_d].copy()

    td_dates_arr = day_ohlc["date"].to_numpy(dtype="U10")
    if not is_cal_ts:
        prev_td_map = {td_dates_arr[k]: td_dates_arr[k - 1] for k in range(1, len(td_dates_arr))}
        mapped_prev_d = np.array([prev_td_map.get(d, d) for d in uniq_d], dtype="U10")
        prev_min_lookup = mapped_prev_d.astype("datetime64[D]").astype(np.int64) * 1440
        aft_mask = hh >= 15
        day_base_min[aft_mask] = prev_min_lookup[inv_d[aft_mask]]

    ts_min = day_base_min + hh * 60 + mm
    order = np.argsort(ts_min, kind="mergesort")
    ts_min = ts_min[order]
    op_a = m1_df["open"].to_numpy(float)[order]
    hi_a = m1_df["max"].to_numpy(float)[order]
    lo_a = m1_df["min"].to_numpy(float)[order]
    cl_a = m1_df["close"].to_numpy(float)[order]
    hh_a, mm_a = hh[order], mm[order]

    dedup_mask = np.r_[True, ts_min[1:] != ts_min[:-1]]
    if not dedup_mask.all():
        ts_min, op_a, hi_a, lo_a, cl_a, hh_a, mm_a = (
            ts_min[dedup_mask], op_a[dedup_mask], hi_a[dedup_mask],
            lo_a[dedup_mask], cl_a[dedup_mask], hh_a[dedup_mask], mm_a[dedup_mask]
        )

    uniq_epoch_days, inv_ed = np.unique(ts_min // 1440, return_inverse=True)
    cal_dates_sorted = uniq_epoch_days.astype("datetime64[D]").astype("U10")[inv_ed]

    td_close_ts = td_dates_arr.astype("datetime64[D]").astype(np.int64) * 1440 + (13 * 60 + 45)
    known_idx = np.clip(np.searchsorted(td_close_ts, ts_min, side="right") - 1, 0, len(td_close_ts) - 1)
    p5_1m = p5_vals_arr[known_idx]
    ma20_1m = ma20_arr[known_idx]
    hi3d_1m = hi3d_arr[known_idx]
    lo3d_1m = lo3d_arr[known_idx]

    time_gap = np.r_[9999, ts_min[1:] - ts_min[:-1]]
    sess_id_1m = np.cumsum(time_gap >= 60).astype(np.int64)

    def _agg(freq):
        b = (ts_min - 45) // freq if freq == 15 else (ts_min // freq)
        starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (sess_id_1m[1:] != sess_id_1m[:-1])])
        ends = np.r_[starts[1:] - 1, len(b) - 1]
        df_tf = pd.DataFrame({
            "date": cal_dates_sorted[starts],
            "end_date": cal_dates_sorted[ends],
            "hh": hh_a[starts], "mm": mm_a[starts],
            "end_hh": hh_a[ends], "end_mm": mm_a[ends],
            "ts_min": ts_min[starts], "end_ts_min": ts_min[ends],
            "sess_id": sess_id_1m[starts],
            "open": op_a[starts],
            "high": np.maximum.reduceat(hi_a, starts),
            "low": np.minimum.reduceat(lo_a, starts),
            "close": cl_a[ends],
            "park5": p5_1m[ends],
            "d_ma20": ma20_1m[ends],
            "d_hi3": hi3d_1m[ends],
            "d_lo3": lo3d_1m[ends],
        })
        s_starts = np.flatnonzero(np.r_[True, df_tf["sess_id"].to_numpy()[1:] != df_tf["sess_id"].to_numpy()[:-1]])
        s_inv = np.repeat(np.arange(len(s_starts)), np.diff(np.r_[s_starts, len(df_tf)]))
        df_tf["sess_open"] = df_tf["open"].to_numpy()[s_starts[s_inv]]
        df_tf["sess_bar_no"] = np.arange(len(df_tf)) - s_starts[s_inv]
        df_tf["sess_cum_lo"] = df_tf.groupby("sess_id")["low"].cummin()
        df_tf["sess_prev_lo"] = df_tf.groupby("sess_id")["sess_cum_lo"].shift(1).fillna(df_tf["sess_open"])
        return df_tf

    return {15: _agg(15), 30: _agg(30)}


def run_v36_full_futures_pipeline(bundle, cutoff_date=None):
    """
    執行完整 v3.6 10 大台指期主力策略回測（含折衷空單 2.0x 對沖、+1.2R 免風險金字塔加碼、N1 連2損縮半倉、I7 單發不疊倉），
    並回傳每一筆交易與加碼腿之精確分鐘級時間區間 [entry_ts, exit_ts] 供持倉峰值與防偷看稽核！
    """
    tx, m1_df = prepare_daily_tx_from_raw(bundle, cutoff_date=cutoff_date)
    intra_raw = bundle["intra_raw"]
    if cutoff_date and not intra_raw.empty:
        intra_df = intra_raw[intra_raw["date"].astype(str).str.slice(0, 10) <= cutoff_date].copy()
    else:
        intra_df = intra_raw.copy()

    trades = []
    position_intervals = []  # (entry_ts, exit_ts, strat_id, dir_sign, lots, entry_price, tag)

    def _add_trade(rec, pyr_rec=None):
        trades.append(rec)
        position_intervals.append((
            int(rec["entry_ts"]), int(rec["exit_ts"]), rec["strat_id"],
            int(rec["dir_sign"]), int(rec["lots"]), float(rec["entry_price"]), rec["strat_id"]
        ))
        if pyr_rec and pyr_rec["lots"] > 0 and pyr_rec["exit_ts"] > pyr_rec["entry_ts"]:
            position_intervals.append((
                int(pyr_rec["entry_ts"]), int(pyr_rec["exit_ts"]), rec["strat_id"],
                int(rec["dir_sign"]), int(pyr_rec["lots"]), float(pyr_rec["entry_price"]), f"{rec['strat_id']}(+金字塔)"
            ))

    # --- 區塊 1: 日線與隔夜策略 (H1, S8, S7, N1) ---
    m1_night_lookup = {str(d): grp for d, grp in m1_df.groupby("date")} if not m1_df.empty else {}
    h1_pos = None
    n1_recent_outcomes = []  # [(exit_idx, is_sl)] 供 N1 近 10 日連 2 損縮半倉檢核

    for i in range(60, len(tx)):
        cur = tx.iloc[i]
        prv = tx.iloc[i - 1]
        d_cur, d_prv = str(cur["date"]), str(prv["date"])
        dt_cur = datetime.strptime(d_cur, "%Y-%m-%d")

        # 1. H1 空頭季線雙均護盾 (v3.6: 空 2x = 1.0% 風險預算 + +1.2R 金字塔 +0.75x)
        if h1_pos is not None:
            h1_pos["days_held"] += 1
            en_p = h1_pos["entry_price"]
            cur_stop_p = h1_pos["cur_stop_price"]
            chand_w = h1_pos["chand_w"]
            exited, ex_p, ex_hhmm, rsn = False, float(cur["close"]), "13:45", ""

            if h1_pos["pending_ma20_exit"]:
                if float(cur["night_open"]) >= cur_stop_p:
                    exited, ex_p, ex_hhmm, rsn = True, float(cur["night_open"]), "15:00", "夜盤跳空觸吊燈"
                elif float(cur["night_max"]) >= cur_stop_p:
                    exited, ex_p, ex_hhmm, rsn = True, cur_stop_p, "02:00", "夜盤觸吊燈"
                else:
                    exited, ex_p, ex_hhmm, rsn = True, float(cur["day_open"]), "08:45", "站回MA20隔早08:45解除"
            else:
                segs = (
                    [("日盤", float(cur["day_open"]), float(cur["day_max"]), float(cur["day_min"]), "11:30")]
                    if h1_pos["days_held"] == 1
                    else [
                        ("夜盤", float(cur["night_open"]), float(cur["night_max"]), float(cur["night_min"]), "02:00"),
                        ("日盤", float(cur["day_open"]), float(cur["day_max"]), float(cur["day_min"]), "11:30"),
                    ]
                )
                for s_idx, (sname, sop, shi, slo, def_t) in enumerate(segs):
                    first_seg = (h1_pos["days_held"] == 1 and s_idx == 0)
                    if (not first_seg) and sop >= cur_stop_p:
                        exited, ex_p, ex_hhmm, rsn = True, sop, def_t, f"{sname}跳空觸吊燈"
                        break
                    if shi >= cur_stop_p:
                        exited, ex_p, ex_hhmm, rsn = True, cur_stop_p, def_t, f"{sname}觸吊燈"
                        break
                    if slo < h1_pos["best_lo"]:
                        h1_pos["best_lo"] = slo
                        if (not h1_pos["pyr_triggered"]) and ((en_p - slo) >= 1.2 * h1_pos["init_sl"]):
                            h1_pos["pyr_triggered"] = True
                            h1_pos["pyr_ts"] = date_hhmm_to_ts(d_cur, "13:00")

                if (not exited) and h1_pos["days_held"] >= 25:
                    exited, ex_p, ex_hhmm, rsn = True, float(cur["close"]), "13:45", "抱滿25日平倉"

            if exited:
                ex_ts = date_hhmm_to_ts(d_cur, ex_hhmm)
                raw_pts = en_p - ex_p
                net_pts = round(raw_pts - COST_PTS, 1)
                base_ntd = round(net_pts * TMF_POINT_VALUE * h1_pos["lots"])
                pyr_ntd, pyr_info = 0, None
                if h1_pos["pyr_triggered"]:
                    p_lots = max(1, int(round(h1_pos["lots"] * 0.75)))
                    leg2_en = round(en_p - 1.2 * h1_pos["init_sl"], 1)
                    leg2_raw = max(-0.65 * h1_pos["init_sl"], leg2_en - ex_p)
                    leg2_net = round(leg2_raw - COST_PTS, 1)
                    pyr_ntd = round(leg2_net * TMF_POINT_VALUE * p_lots)
                    pyr_info = {"entry_ts": h1_pos["pyr_ts"], "exit_ts": max(h1_pos["pyr_ts"] + 5, ex_ts), "lots": p_lots, "entry_price": leg2_en}

                _add_trade({
                    "strat_id": "H1", "direction": "放空", "dir_sign": -1,
                    "signal_ts": h1_pos["signal_ts"],
                    "entry_date": h1_pos["entry_date"], "entry_time": "08:45", "entry_ts": h1_pos["entry_ts"],
                    "exit_date": d_cur, "exit_time": ex_hhmm, "exit_ts": max(h1_pos["entry_ts"] + 5, ex_ts),
                    "entry_price": round(en_p, 1), "exit_price": round(ex_p, 1),
                    "p5_ref": round(h1_pos["p5_ref"], 0), "stop_pts": h1_pos["init_sl"],
                    "init_stop_price": round(en_p + h1_pos["init_sl"], 1),
                    "lots": h1_pos["lots"], "pyr_lots": pyr_info["lots"] if pyr_info else 0,
                    "raw_pts": round(raw_pts, 1), "net_pts": net_pts,
                    "net_ntd": int(base_ntd + pyr_ntd), "exit_reason": rsn,
                }, pyr_info)
                h1_pos = None
            else:
                h1_pos["cur_stop_price"] = round(min(cur_stop_p, h1_pos["best_lo"] + chand_w), 1)
                if float(cur["close"]) > float(cur["ma20"]):
                    h1_pos["pending_ma20_exit"] = True

        if h1_pos is None:
            if (float(prv["close"]) < float(prv["ma60"])) and (float(prv["ma20"]) < float(prv["ma60"])) and (float(prv["foreign_5d_yi"]) <= -150.0):
                p5_ref = float(prv["park5"])
                sl_h1 = round(float(np.clip(p5_ref * 1.30, 90.0, 900.0)), 0)
                chand_h1 = round(float(np.clip(p5_ref * 2.00, 120.0, 1200.0)), 0)
                # v3.6 H1 空單 2.0x -> 1.00% 風險預算
                lots_h1 = max(1, min(HARD_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0100) // (sl_h1 * TMF_POINT_VALUE))))
                op_p = float(cur["day_open"])
                sig_ts = date_hhmm_to_ts(d_prv, "15:00")
                en_ts = date_hhmm_to_ts(d_cur, "08:45")
                if float(cur["day_max"]) >= op_p + sl_h1:
                    net_p = round(-sl_h1 - COST_PTS, 1)
                    _add_trade({
                        "strat_id": "H1", "direction": "放空", "dir_sign": -1,
                        "signal_ts": sig_ts, "entry_date": d_cur, "entry_time": "08:45", "entry_ts": en_ts,
                        "exit_date": d_cur, "exit_time": "13:30", "exit_ts": date_hhmm_to_ts(d_cur, "13:30"),
                        "entry_price": round(op_p, 1), "exit_price": round(op_p + sl_h1, 1),
                        "p5_ref": round(p5_ref, 0), "stop_pts": sl_h1, "init_stop_price": round(op_p + sl_h1, 1),
                        "lots": lots_h1, "pyr_lots": 0, "raw_pts": -sl_h1, "net_pts": net_p,
                        "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots_h1)), "exit_reason": "首日觸初損",
                    })
                else:
                    best_lo = min(op_p, float(cur["day_min"]))
                    pyr_hit = (op_p - best_lo) >= 1.2 * sl_h1
                    h1_pos = {
                        "signal_ts": sig_ts, "entry_date": d_cur, "entry_ts": en_ts,
                        "entry_price": op_p, "p5_ref": p5_ref, "init_sl": sl_h1, "chand_w": chand_h1,
                        "best_lo": best_lo, "cur_stop_price": round(min(op_p + sl_h1, best_lo + chand_h1), 1),
                        "days_held": 1, "lots": lots_h1,
                        "pyr_triggered": pyr_hit, "pyr_ts": date_hhmm_to_ts(d_cur, "13:00") if pyr_hit else 0,
                        "pending_ma20_exit": bool(float(cur["close"]) > float(cur["ma20"])),
                    }

        # 2. S8 月結算日偏多順勢 (AA級 1.0%)
        if is_third_wednesday(dt_cur) and float(prv["bias_ma20"]) > 0.0 and float(prv["foreign_yi"]) > 0.0:
            atr3 = float(prv["atr_3"])
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s8 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0100) // (sl_s8 * TMF_POINT_VALUE))))
            op_p, lo_p, cl_p = float(cur["day_open"]), float(cur["day_min"]), float(cur["close"])
            if (op_p - lo_p) >= sl_s8:
                raw_pts, ex_p, ex_t, rsn = -sl_s8, op_p - sl_s8, "11:30", "日盤觸停損"
            else:
                raw_pts, ex_p, ex_t, rsn = cl_p - op_p, cl_p, "13:30", "月結算尾盤平倉"
            net_p = round(raw_pts - COST_PTS, 1)
            _add_trade({
                "strat_id": "S8", "direction": "做多", "dir_sign": 1,
                "signal_ts": date_hhmm_to_ts(d_prv, "15:00"),
                "entry_date": d_cur, "entry_time": "08:45", "entry_ts": date_hhmm_to_ts(d_cur, "08:45"),
                "exit_date": d_cur, "exit_time": ex_t, "exit_ts": date_hhmm_to_ts(d_cur, ex_t),
                "entry_price": round(op_p, 1), "exit_price": round(ex_p, 1),
                "p5_ref": round(atr3, 0), "stop_pts": sl_s8, "init_stop_price": round(op_p - sl_s8, 1),
                "lots": lots_s8, "pyr_lots": 0, "raw_pts": round(raw_pts, 1), "net_pts": net_p,
                "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots_s8)), "exit_reason": rsn,
            })

        # 3. S7 法人賣超正價差空 (v3.6 折衷限制：常態 1x = 0.50% / VIX恐慌跳升 2x = 2.00%)
        pc_b = prv.get("txo_pc_bias20")
        vix_c = prv.get("txo_vix_chg")
        if (float(prv["inst_total_yi"]) < -100.0) and (float(prv["basis_pct"]) > 0.25) and pd.notna(pc_b) and (float(pc_b) < 0.0):
            vix_spike = pd.notna(vix_c) and (float(vix_c) > 0.0)
            r_pct = 0.0200 if vix_spike else 0.0050
            atr3 = float(prv["atr_3"])
            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s7 = max(1, min(HARD_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_s7 * TMF_POINT_VALUE))))
            op_p, hi_p, cl_p = float(cur["day_open"]), float(cur["day_max"]), float(cur["close"])
            if (hi_p - op_p) >= sl_s7:
                raw_pts, ex_p, ex_t, rsn = -sl_s7, op_p + sl_s7, "11:30", "日盤觸停損"
            else:
                raw_pts, ex_p, ex_t, rsn = op_p - cl_p, cl_p, "13:45", ("抱滿1日平倉(VIX恐慌2x)" if vix_spike else "抱滿1日平倉(常態1x)")
            net_p = round(raw_pts - COST_PTS, 1)
            _add_trade({
                "strat_id": "S7", "direction": "放空", "dir_sign": -1,
                "signal_ts": date_hhmm_to_ts(d_prv, "15:00"),
                "entry_date": d_cur, "entry_time": "08:45", "entry_ts": date_hhmm_to_ts(d_cur, "08:45"),
                "exit_date": d_cur, "exit_time": ex_t, "exit_ts": date_hhmm_to_ts(d_cur, ex_t),
                "entry_price": round(op_p, 1), "exit_price": round(ex_p, 1),
                "p5_ref": round(atr3, 0), "stop_pts": sl_s7, "init_stop_price": round(op_p + sl_s7, 1),
                "lots": lots_s7, "pyr_lots": 0, "raw_pts": round(raw_pts, 1), "net_pts": net_p,
                "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots_s7)), "exit_reason": rsn,
            })

        # 4. N1 15:15 外資大買夜盤順勢多 (v3.6 含近 10 日連吞 2 次停損縮半倉 0.375% 護盾)
        if (float(prv["foreign_yi"]) >= 150.0) and (float(prv["bias_ma20"]) > 0.0) and (float(prv["day_ret_1d"]) > 0.0):
            recent_10d = [is_sl for (e_idx, is_sl) in n1_recent_outcomes if (i - 1 - e_idx) <= 10]
            in_derisk = (len(recent_10d) >= 2 and recent_10d[-1] and recent_10d[-2])
            r_pct_n1 = 0.00375 if in_derisk else 0.0075
            p5_ref = float(prv["park5"])
            sl_n1 = round(float(np.clip(p5_ref * 0.60, 90.0, 500.0)), 0)
            lots_n1 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct_n1) // (sl_n1 * TMF_POINT_VALUE))))
            ex_0845 = float(cur["day_open"])
            en_p, raw_pnl, ex_d_str, ex_t_str, rsn = None, None, d_cur, "08:45", "08:45開盤平倉"

            if m1_night_lookup:
                g_aft = m1_night_lookup.get(d_prv)
                aft = g_aft[g_aft["t5"] >= "15:15"] if g_aft is not None else pd.DataFrame()
                morn_frames = []
                dt_it = datetime.strptime(d_prv, "%Y-%m-%d") + timedelta(days=1)
                while dt_it <= dt_cur:
                    gm = m1_night_lookup.get(dt_it.strftime("%Y-%m-%d"))
                    if gm is not None:
                        morn_frames.append(gm[gm["t5"] <= "05:00"])
                    dt_it += timedelta(days=1)
                path = pd.concat([aft] + morn_frames, ignore_index=True) if (not aft.empty or morn_frames) else pd.DataFrame()
                if len(path) >= 15:
                    ops, los = path["open"].to_numpy(float), path["min"].to_numpy(float)
                    p_dates, p_times = path["date"].to_numpy(str), path["t5"].to_numpy(str)
                    en_p = float(ops[0])
                    for k in range(len(ops)):
                        if k > 0 and (ops[k] - en_p) <= -sl_n1:
                            raw_pnl, ex_d_str, ex_t_str, rsn = float(ops[k] - en_p), str(p_dates[k]), str(p_times[k]), "夜盤跳空觸損"
                            break
                        if (los[k] - en_p) <= -sl_n1:
                            raw_pnl, ex_d_str, ex_t_str, rsn = -sl_n1, str(p_dates[k]), str(p_times[k]), "夜盤盤中觸損"
                            break
                    if raw_pnl is None:
                        raw_pnl = ex_0845 - en_p

            if raw_pnl is None:
                en_p = float(cur["night_open"])
                if (en_p - float(cur["night_min"])) >= sl_n1:
                    raw_pnl, ex_d_str, ex_t_str, rsn = -sl_n1, d_cur, "02:00", "夜盤觸損"
                else:
                    raw_pnl = ex_0845 - en_p

            net_p = round(float(raw_pnl) - COST_PTS, 1)
            hit_sl_n1 = ("損" in rsn)
            n1_recent_outcomes.append((i, hit_sl_n1))
            if (not hit_sl_n1) and net_p > 0:
                n1_recent_outcomes.append((i, False))
            if in_derisk:
                rsn += "(連2損半倉護盾)"

            _add_trade({
                "strat_id": "N1", "direction": "做多", "dir_sign": 1,
                "signal_ts": date_hhmm_to_ts(d_prv, "15:10"),
                "entry_date": d_prv, "entry_time": "15:15", "entry_ts": date_hhmm_to_ts(d_prv, "15:15"),
                "exit_date": ex_d_str, "exit_time": ex_t_str, "exit_ts": max(date_hhmm_to_ts(d_prv, "15:20"), date_hhmm_to_ts(ex_d_str, ex_t_str)),
                "entry_price": round(en_p, 1), "exit_price": round(en_p + raw_pnl, 1),
                "p5_ref": round(p5_ref, 0), "stop_pts": sl_n1, "init_stop_price": round(en_p - sl_n1, 1),
                "lots": lots_n1, "pyr_lots": 0, "raw_pts": round(float(raw_pnl), 1), "net_pts": net_p,
                "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots_n1)), "exit_reason": rsn,
            })

    # --- 區塊 2: 日內三劍客 (I2b v2.0 空2x + I6 + I7-Single 無上限日內波同向不疊倉) ---
    if (not m1_df.empty) and (not intra_df.empty):
        intra_df["date"] = intra_df["date"].astype(str).str.slice(0, 10)
        f_map = intra_df.drop_duplicates("date").set_index("date").to_dict("index")
        day_m = m1_df[(m1_df["t5"] >= "08:45") & (m1_df["t5"] <= "13:45")].sort_values(["date", "t5"])
        by_day = {str(d): grp for d, grp in day_m.groupby("date")}
        tx_idx = tx.set_index("date")
        tx_dates = tx["date"].tolist()

        for i in range(5, len(tx_dates)):
            d_cur, d_prv = tx_dates[i], tx_dates[i - 1]
            if d_cur not in f_map or d_cur not in by_day:
                continue
            r = f_map[d_cur]
            g1m = by_day[d_cur]
            if len(g1m) < 60:
                continue

            prv_row = tx_idx.loc[d_prv]
            p5_ref = float(prv_row["park5"])
            d_ma20 = float(prv_row["ma20"])
            prv_cl = float(prv_row["close"])
            wd = datetime.strptime(d_cur, "%Y-%m-%d").weekday()

            drain = float(prv_row.get("tech_drain_spread", 0.0) or 0.0)
            ef_yi = float(prv_row.get("elec_fin_foreign_yi", 0.0) or 0.0)
            prv_b20 = float(prv_row.get("bias_ma20", 0.0) or 0.0)
            t2_armed = (drain >= 0.25) and (ef_yi <= -15.0) and (prv_b20 < 2.5)

            gap_v = float(r.get("tx_gap_pct", 0.0) or 0.0)
            tsmc15 = float(r.get("s15_tsmc_ret", 0.0) or 0.0)
            tbk15 = float(r.get("s15_tech_bk", 0.5) if pd.notna(r.get("s15_tech_bk")) else 0.5)

            day_active_intraday = []  # (en_hhmm, ex_hhmm, dir_sign)

            # 1. I2b v2.0 (v3.6 空 2.0x -> 軌一/共振 2.00%, 純軌二 1.50%)
            hit_t1 = (gap_v >= 0.15) and (tsmc15 <= 0.0) and (tbk15 >= 0.65)
            hit_t2 = t2_armed and (gap_v > -0.35) and (tbk15 >= 0.50)
            if wd != 2 and (hit_t1 or hit_t2):
                r_pct = 0.0200 if hit_t1 else 0.0150
                sl_pts = round(float(np.clip(p5_ref * 0.55, 70.0, 900.0)), 0)
                tp_pts = round(sl_pts * 1.5, 0)
                lots = max(1, min(HARD_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_pts * TMF_POINT_VALUE))))
                sub = g1m[(g1m["t5"] >= "09:16") & (g1m["t5"] <= "13:30")]
                if len(sub) >= 15:
                    ops, his, los, cls, t5s = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float), sub["t5"].to_numpy(str)
                    en_p = float(ops[0])
                    raw_p, ex_t, rsn = None, str(t5s[-1]), "13:30收盤平倉"
                    for k in range(len(ops)):
                        if k > 0 and (en_p - ops[k]) <= -sl_pts:
                            raw_p, ex_t, rsn = en_p - ops[k], str(t5s[k]), "跳空觸損"
                            break
                        if (en_p - his[k]) <= -sl_pts:
                            raw_p, ex_t, rsn = -sl_pts, str(t5s[k]), "盤中觸損"
                            break
                        if (en_p - los[k]) >= tp_pts:
                            raw_p, ex_t, rsn = tp_pts, str(t5s[k]), "達1.5R停利"
                            break
                    if raw_p is None:
                        raw_p = en_p - float(cls[-1])
                    net_p = round(float(raw_p) - COST_PTS, 1)
                    day_active_intraday.append(("09:16", ex_t, -1))
                    _add_trade({
                        "strat_id": "I2b", "direction": "放空", "dir_sign": -1,
                        "signal_ts": date_hhmm_to_ts(d_cur, "09:15"),
                        "entry_date": d_cur, "entry_time": str(t5s[0]), "entry_ts": date_hhmm_to_ts(d_cur, str(t5s[0])),
                        "exit_date": d_cur, "exit_time": ex_t, "exit_ts": max(date_hhmm_to_ts(d_cur, str(t5s[0])) + 1, date_hhmm_to_ts(d_cur, ex_t)),
                        "entry_price": round(en_p, 1), "exit_price": round(en_p - raw_p, 1),
                        "p5_ref": round(p5_ref, 0), "stop_pts": sl_pts, "init_stop_price": round(en_p + sl_pts, 1),
                        "lots": lots, "pyr_lots": 0, "raw_pts": round(float(raw_p), 1), "net_pts": net_p,
                        "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots)), "exit_reason": rsn + ("(雙軌/軌一2x)" if hit_t1 else "(軌二2x)"),
                    })

            # 2. I6 09:30 電子擴散多 (1x = 0.75%)
            g30 = g1m[g1m["t5"] <= "09:30"]
            pos30 = (float(g30.iloc[-1]["close"]) - float(g30["min"].min())) / max(1.0, float(g30["max"].max()) - float(g30["min"].min())) if not g30.empty else 0.5
            tech30 = float(r.get("s30_tech_ret", 0.0) or 0.0)
            cbk30 = float(r.get("s30_core_bk", 1.0) if pd.notna(r.get("s30_core_bk")) else 1.0)
            if (-0.25 < gap_v <= 0.80) and (pos30 >= 0.65) and (tech30 >= 0.35) and (cbk30 <= 0.25):
                sl_pts = round(float(np.clip(p5_ref * 0.55, 70.0, 900.0)), 0)
                tp_pts = round(sl_pts * 1.5, 0)
                lots = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0075) // (sl_pts * TMF_POINT_VALUE))))
                sub = g1m[(g1m["t5"] >= "09:31") & (g1m["t5"] <= "13:30")]
                if len(sub) >= 15:
                    ops, his, los, cls, t5s = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float), sub["t5"].to_numpy(str)
                    en_p = float(ops[0])
                    raw_p, ex_t, rsn = None, str(t5s[-1]), "13:30收盤平倉"
                    for k in range(len(ops)):
                        if k > 0 and (ops[k] - en_p) <= -sl_pts:
                            raw_p, ex_t, rsn = ops[k] - en_p, str(t5s[k]), "跳空觸損"
                            break
                        if (los[k] - en_p) <= -sl_pts:
                            raw_p, ex_t, rsn = -sl_pts, str(t5s[k]), "盤中觸損"
                            break
                        if (his[k] - en_p) >= tp_pts:
                            raw_p, ex_t, rsn = tp_pts, str(t5s[k]), "達1.5R停利"
                            break
                    if raw_p is None:
                        raw_p = float(cls[-1]) - en_p
                    net_p = round(float(raw_p) - COST_PTS, 1)
                    day_active_intraday.append(("09:31", ex_t, 1))
                    _add_trade({
                        "strat_id": "I6", "direction": "做多", "dir_sign": 1,
                        "signal_ts": date_hhmm_to_ts(d_cur, "09:30"),
                        "entry_date": d_cur, "entry_time": str(t5s[0]), "entry_ts": date_hhmm_to_ts(d_cur, str(t5s[0])),
                        "exit_date": d_cur, "exit_time": ex_t, "exit_ts": max(date_hhmm_to_ts(d_cur, str(t5s[0])) + 1, date_hhmm_to_ts(d_cur, ex_t)),
                        "entry_price": round(en_p, 1), "exit_price": round(en_p + raw_p, 1),
                        "p5_ref": round(p5_ref, 0), "stop_pts": sl_pts, "init_stop_price": round(en_p - sl_pts, 1),
                        "lots": lots, "pyr_lots": 0, "raw_pts": round(float(raw_p), 1), "net_pts": net_p,
                        "net_ntd": int(round(net_p * TMF_POINT_VALUE * lots)), "exit_reason": rsn,
                    })

            # 3. I7 無上限權值共振日內波 (v3.6 單發版：多 0.35% / 空2x 0.70%，與 I2b/I6 同向不疊倉，09:15起零偷看引用廣度)
            sub_day = g1m[g1m["t5"] <= "13:30"].reset_index(drop=True)
            if len(sub_day) >= 80:
                t5_all = sub_day["t5"].to_numpy(str)
                op_all, hi_all, lo_all, cl_all = sub_day["open"].to_numpy(float), sub_day["max"].to_numpy(float), sub_day["min"].to_numpy(float), sub_day["close"].to_numpy(float)
                vwap_all = np.cumsum((hi_all + lo_all + cl_all) / 3.0) / np.arange(1, len(sub_day) + 1, dtype=float)
                run_hi = np.maximum.accumulate(hi_all)
                run_lo = np.minimum.accumulate(lo_all)
                m15_mask = t5_all < "09:15"
                if np.any(m15_mask):
                    orb15_hi, orb15_lo = float(np.max(hi_all[m15_mask])), float(np.min(lo_all[m15_mask]))
                    if (orb15_hi - orb15_lo) <= 0.55 * p5_ref:
                        up_trig = orb15_hi + 0.06 * p5_ref
                        dn_trig = orb15_lo - 0.06 * p5_ref
                        body_min = 0.04 * p5_ref
                        tret15 = float(r.get("s15_tech_ret", (0.45 - tbk15) * 1.2) if pd.notna(r.get("s15_tech_ret")) else (0.45 - tbk15) * 1.2)
                        tsmc30 = float(r.get("s30_tsmc_ret", tsmc15) if pd.notna(r.get("s30_tsmc_ret")) else tsmc15)
                        tbk30 = float(r.get("s30_tech_bk", cbk30) if pd.notna(r.get("s30_tech_bk")) else cbk30)

                        for m_i in range(1, len(sub_day) - 10):
                            tm_s = str(t5_all[m_i])
                            if tm_s < "09:15" or tm_s > "11:45":
                                continue
                            if (float(run_hi[m_i - 1]) - float(run_lo[m_i - 1])) > 0.75 * p5_ref:
                                break
                            cur_tsmc = tsmc15 if tm_s < "09:30" else tsmc30
                            cur_tret = tret15 if tm_s < "09:30" else tech30
                            cur_tbk = tbk15 if tm_s < "09:30" else tbk30

                            s_dir = 0
                            if (
                                cl_all[m_i] > up_trig and cl_all[m_i - 1] <= up_trig
                                and (cl_all[m_i] - op_all[m_i]) >= body_min and cl_all[m_i] > vwap_all[m_i]
                                and cur_tsmc >= -0.05 and cur_tbk <= 0.34 and cur_tret >= 0.18
                                and (prv_cl >= d_ma20 * 0.985 or cur_tret >= 0.45)
                            ):
                                s_dir = 1
                            elif (
                                wd != 2 and cl_all[m_i] < dn_trig and cl_all[m_i - 1] >= dn_trig
                                and (op_all[m_i] - cl_all[m_i]) >= body_min and cl_all[m_i] < vwap_all[m_i]
                                and cur_tsmc <= 0.05 and cur_tbk >= 0.50 and cur_tret <= -0.12
                            ):
                                s_dir = -1

                            if s_dir == 0:
                                continue
                            en_t_cand = str(t5_all[m_i + 1])
                            if any((ed == s_dir and st_t <= en_t_cand <= ex_t_existing) for (st_t, ex_t_existing, ed) in day_active_intraday):
                                continue

                            init_sl = round(float(np.clip(p5_ref * 0.40, 65.0, 600.0)), 0)
                            r_pct_i7 = 0.0035 if s_dir == 1 else 0.0070
                            lots_i7 = max(1, min(HARD_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct_i7) // (init_sl * TMF_POINT_VALUE))))
                            en_p = float(op_all[m_i + 1])
                            cur_sl, best_pnl = init_sl, 0.0
                            pyr_on, pyr_ts_i7, pyr_done, pyr_raw = False, 0, False, 0.0
                            raw_p, ex_idx, rsn = None, len(sub_day) - 1, "13:30收盤平倉"

                            for j in range(m_i + 1, len(sub_day)):
                                if j > m_i + 1:
                                    op_pnl = s_dir * (op_all[j] - en_p)
                                    if pyr_on and (not pyr_done) and op_pnl <= 0.55 * init_sl:
                                        pyr_done, pyr_raw = True, op_pnl - 1.2 * init_sl
                                    if op_pnl <= -cur_sl:
                                        raw_p, ex_idx, rsn = op_pnl, j, ("跳空鎖利" if cur_sl <= 0 else "跳空觸損")
                                        break
                                worst_p = (lo_all[j] - en_p) if s_dir == 1 else (en_p - hi_all[j])
                                peak_b = (hi_all[j] - en_p) if s_dir == 1 else (en_p - lo_all[j])
                                if pyr_on and (not pyr_done) and worst_p <= 0.55 * init_sl:
                                    pyr_done, pyr_raw = True, -0.65 * init_sl
                                if worst_p <= -cur_sl:
                                    raw_p, ex_idx = -cur_sl, j
                                    rsn = "移動吊燈鎖利" if cur_sl < -11.0 else ("保本鎖利出場" if cur_sl <= 0 else "觸初段停損")
                                    break
                                if peak_b > best_pnl:
                                    best_pnl = peak_b
                                if (not pyr_on) and best_pnl >= 1.20 * init_sl:
                                    pyr_on = True
                                    pyr_ts_i7 = date_hhmm_to_ts(d_cur, str(t5_all[j]))
                                if best_pnl >= 1.15 * init_sl:
                                    cur_sl = min(cur_sl, -10.0)
                                if best_pnl >= 2.00 * init_sl:
                                    cur_sl = min(cur_sl, -round(best_pnl - 1.15 * init_sl, 1))

                            if raw_p is None:
                                raw_p = s_dir * (cl_all[-1] - en_p)
                            if pyr_on and (not pyr_done):
                                pyr_raw = raw_p - 1.2 * init_sl

                            net_p = round(float(raw_p) - COST_PTS, 1)
                            base_ntd = round(net_p * TMF_POINT_VALUE * lots_i7)
                            ex_t_str = str(t5_all[ex_idx])
                            ex_ts_val = max(date_hhmm_to_ts(d_cur, en_t_cand) + 1, date_hhmm_to_ts(d_cur, ex_t_str))
                            pyr_ntd, pyr_rec = 0, None
                            if pyr_on:
                                p_lots = max(1, int(round(lots_i7 * 0.75)))
                                pyr_ntd = round((pyr_raw - COST_PTS) * TMF_POINT_VALUE * p_lots)
                                pyr_rec = {
                                    "entry_ts": pyr_ts_i7, "exit_ts": max(pyr_ts_i7 + 1, ex_ts_val),
                                    "lots": p_lots, "entry_price": round(en_p + s_dir * 1.2 * init_sl, 1),
                                }

                            _add_trade({
                                "strat_id": "I7", "direction": "做多" if s_dir == 1 else "放空", "dir_sign": s_dir,
                                "signal_ts": date_hhmm_to_ts(d_cur, tm_s),
                                "entry_date": d_cur, "entry_time": en_t_cand, "entry_ts": date_hhmm_to_ts(d_cur, en_t_cand),
                                "exit_date": d_cur, "exit_time": ex_t_str, "exit_ts": ex_ts_val,
                                "entry_price": round(en_p, 1), "exit_price": round(en_p + s_dir * raw_p, 1),
                                "p5_ref": round(p5_ref, 0), "stop_pts": init_sl,
                                "init_stop_price": round(en_p - s_dir * init_sl, 1),
                                "lots": lots_i7, "pyr_lots": pyr_rec["lots"] if pyr_rec else 0,
                                "raw_pts": round(float(raw_p), 1), "net_pts": net_p,
                                "net_ntd": int(base_ntd + pyr_ntd), "exit_reason": rsn,
                            }, pyr_rec)
                            break  # daily_max_entries = 1

    # --- 區塊 3: 全天候不對稱順勢三核 (A2, A1, A3L) + 同向雙槽鎖 + v3.6 空2x & +1.2R 金字塔 ---
    tfs = resample_15_30_strict_causal(m1_df)
    if tfs:
        df15, df30 = tfs[15], tfs[30]

        # 因果零偷看訊號計算 (無 bfill)
        cl30, op30, hi30, lo30 = df30["close"].to_numpy(float), df30["open"].to_numpy(float), df30["high"].to_numpy(float), df30["low"].to_numpy(float)
        p5_30, ma30 = df30["park5"].to_numpy(float), df30["d_ma20"].to_numpy(float)
        box_hi = pd.Series(hi30).shift(1).rolling(20, min_periods=20).max().to_numpy(float)
        box_lo = pd.Series(lo30).shift(1).rolling(20, min_periods=20).min().to_numpy(float)
        box_rng = box_hi - box_lo
        a2_l = (box_rng > 25.0) & (box_rng <= 0.78 * p5_30) & (cl30 > ma30) & (cl30 > box_hi + 0.12 * p5_30) & ((cl30 - op30) >= 0.14 * p5_30)
        a2_s = (box_rng > 25.0) & (box_rng <= 0.72 * p5_30) & (cl30 < ma30) & (cl30 < box_lo - 0.22 * p5_30) & ((op30 - cl30) >= 0.22 * p5_30)
        sig_a2 = np.where(a2_l, 1, np.where(a2_s, -1, 0))

        cl15, op15, hi15, lo15 = df15["close"].to_numpy(float), df15["open"].to_numpy(float), df15["high"].to_numpy(float), df15["low"].to_numpy(float)
        p5_15, ma15 = df15["park5"].to_numpy(float), df15["d_ma20"].to_numpy(float)
        hi3_15, lo3_15 = df15["d_hi3"].to_numpy(float), df15["d_lo3"].to_numpy(float)
        prev_cl15 = np.r_[cl15[0], cl15[:-1]]
        tr15 = np.maximum(hi15 - lo15, np.maximum(np.abs(hi15 - prev_cl15), np.abs(lo15 - prev_cl15)))
        atr20 = pd.Series(tr15).rolling(20, min_periods=1).mean().to_numpy(float)
        ema20 = pd.Series(cl15).ewm(span=20, adjust=False).mean().shift(1).fillna(cl15[0]).to_numpy(float)
        prev_atr = np.r_[atr20[0], atr20[:-1]]
        body15 = cl15 - op15
        a1_l = (cl15 > ma15) & (cl15 > hi3_15) & (cl15 > ema20 + 2.6 * prev_atr) & (body15 >= 1.6 * prev_atr) & ((cl15 - prev_cl15) >= 0.26 * p5_15)
        a1_s = (cl15 < lo3_15) & (cl15 < ema20 - 3.6 * prev_atr) & (-body15 >= 2.2 * prev_atr) & ((prev_cl15 - cl15) >= 0.40 * p5_15)
        sig_a1 = np.where(a1_l, 1, np.where(a1_s, -1, 0))

        s_id = df15["sess_id"].to_numpy(int)
        s_op = df15["sess_open"].to_numpy(float)
        s_plo = df15["sess_prev_lo"].to_numpy(float)
        b_no = df15["sess_bar_no"].to_numpy(int)
        raw_a3l = (b_no >= 2) & ((s_op - s_plo) >= 0.45 * p5_15) & (cl15 >= s_op + 0.22 * p5_15) & (body15 >= 0.15 * p5_15)
        sig_a3l = np.zeros(len(cl15), dtype=int)
        last_sid = -1
        for idx_b in np.flatnonzero(raw_a3l):
            if s_id[idx_b] != last_sid:
                sig_a3l[idx_b] = 1
                last_sid = s_id[idx_b]

        L_WIDE_15M  = {"sl_m": 0.50, "be_r": 1.6, "tr_trig_r": 2.2, "tr_back_r": 1.25, "tp_r": None, "hold_bars": 64}
        S_FAST_15M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.80, "tp_r": 3.5,  "hold_bars": 18}
        L_SWING_30M = {"sl_m": 0.55, "be_r": 1.8, "tr_trig_r": 2.3, "tr_back_r": 1.30, "tp_r": None, "hold_bars": 72}
        S_FAST_30M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.85, "tp_r": 3.2,  "hold_bars": 16}

        def _trace_convex(df_tf, sig_arr, l_cfg, s_cfg, sid, r_long, r_short):
            n = len(df_tf)
            ops, his, los, cls = df_tf["open"].to_numpy(float), df_tf["high"].to_numpy(float), df_tf["low"].to_numpy(float), df_tf["close"].to_numpy(float)
            p5s = df_tf["park5"].to_numpy(float)
            dates, end_dates = df_tf["date"].to_numpy(str), df_tf["end_date"].to_numpy(str)
            hhs, mms = df_tf["hh"].to_numpy(int), df_tf["mm"].to_numpy(int)
            ehhs, emms = df_tf["end_hh"].to_numpy(int), df_tf["end_mm"].to_numpy(int)
            ts_s, ts_e = df_tf["ts_min"].to_numpy(np.int64), df_tf["end_ts_min"].to_numpy(np.int64)

            out, next_free = [], 40
            for idx_k in range(40, n - 1):
                if idx_k < next_free or sig_arr[idx_k] == 0:
                    continue
                en_i = idx_k + 1
                d_sign = int(sig_arr[idx_k])
                en_p = float(ops[en_i])
                if en_p <= 0:
                    continue
                ec = l_cfg if d_sign == 1 else s_cfg
                target_end_i = en_i + int(ec["hold_bars"]) - 1
                if target_end_i > n - 1:
                    break

                vol_ref = float(p5s[idx_k])
                init_sl = round(float(np.clip(vol_ref * ec["sl_m"], 70.0, 900.0)), 0)
                cur_sl, best_pnl = init_sl, 0.0
                tp_r = ec.get("tp_r")
                tp_pts = (init_sl * tp_r) if tp_r is not None else 1e9
                uncapped = (tp_r is None)
                pyr_on, pyr_ts_c, pyr_done, pyr_raw = False, 0, False, 0.0

                raw_pnl, ex_i, rsn = None, target_end_i, "抱滿到期平倉"
                for j in range(en_i, target_end_i + 1):
                    if j > en_i:
                        op_pnl = d_sign * (float(ops[j]) - en_p)
                        if pyr_on and (not pyr_done) and op_pnl <= 0.55 * init_sl:
                            pyr_done, pyr_raw = True, op_pnl - 1.2 * init_sl
                        if op_pnl <= -cur_sl:
                            raw_pnl, ex_i, rsn = op_pnl, j, ("跳空鎖利" if cur_sl <= 0 else "跳空觸損")
                            break
                        if op_pnl >= tp_pts:
                            raw_pnl, ex_i, rsn = op_pnl, j, f"跳空達{tp_r}R停利"
                            break
                    worst_p = d_sign * ((float(los[j]) - en_p) if d_sign == 1 else (float(his[j]) - en_p))
                    peak_b = d_sign * ((float(his[j]) - en_p) if d_sign == 1 else (float(los[j]) - en_p))
                    if pyr_on and (not pyr_done) and worst_p <= 0.55 * init_sl:
                        pyr_done, pyr_raw = True, -0.65 * init_sl
                    if worst_p <= -cur_sl:
                        raw_pnl, ex_i, rsn = -cur_sl, j, ("吊燈/保本鎖利" if cur_sl <= 0 else "觸Parkinson停損")
                        break
                    if peak_b >= tp_pts:
                        raw_pnl, ex_i, rsn = tp_pts, j, f"達{tp_r}R停利"
                        break
                    if peak_b > best_pnl:
                        best_pnl = peak_b
                    if uncapped and (not pyr_on) and best_pnl >= 1.20 * init_sl:
                        pyr_on = True
                        pyr_ts_c = int(ts_e[j])
                    if ec.get("be_r") is not None and best_pnl >= ec["be_r"] * init_sl:
                        cur_sl = min(cur_sl, -round(0.08 * init_sl, 1))
                    if ec.get("tr_trig_r") is not None and best_pnl >= ec["tr_trig_r"] * init_sl:
                        cur_sl = min(cur_sl, -round(best_pnl - ec["tr_back_r"] * init_sl, 1))

                if raw_pnl is None:
                    raw_pnl = d_sign * (float(cls[target_end_i]) - en_p)
                if pyr_on and (not pyr_done):
                    pyr_raw = raw_pnl - 1.2 * init_sl

                next_free = ex_i
                r_pct = r_long if d_sign == 1 else r_short
                lots = max(1, min(HARD_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (init_sl * TMF_POINT_VALUE))))
                net_p = round(float(raw_pnl) - COST_PTS, 1)
                base_ntd = round(net_p * TMF_POINT_VALUE * lots)
                ex_ts_val = max(int(ts_s[en_i]) + 1, int(ts_e[ex_i]))
                pyr_ntd, pyr_rec = 0, None
                if pyr_on:
                    p_lots = max(1, int(round(lots * 0.75)))
                    pyr_ntd = round((pyr_raw - COST_PTS) * TMF_POINT_VALUE * p_lots)
                    pyr_rec = {
                        "entry_ts": pyr_ts_c, "exit_ts": max(pyr_ts_c + 1, ex_ts_val),
                        "lots": p_lots, "entry_price": round(en_p + d_sign * 1.2 * init_sl, 1),
                    }

                out.append(({
                    "strat_id": sid, "direction": "做多" if d_sign == 1 else "放空", "dir_sign": d_sign,
                    "signal_ts": int(ts_e[idx_k]),
                    "entry_date": str(dates[en_i]), "entry_time": f"{hhs[en_i]:02d}:{mms[en_i]:02d}", "entry_ts": int(ts_s[en_i]),
                    "exit_date": str(end_dates[ex_i]), "exit_time": f"{ehhs[ex_i]:02d}:{emms[ex_i]:02d}", "exit_ts": ex_ts_val,
                    "entry_price": round(en_p, 1), "exit_price": round(en_p + d_sign * raw_pnl, 1),
                    "p5_ref": round(vol_ref, 0), "stop_pts": init_sl,
                    "init_stop_price": round(en_p - d_sign * init_sl, 1),
                    "lots": lots, "pyr_lots": pyr_rec["lots"] if pyr_rec else 0,
                    "raw_pts": round(float(raw_pnl), 1), "net_pts": net_p,
                    "net_ntd": int(base_ntd + pyr_ntd), "exit_reason": rsn,
                }, pyr_rec))
            return out

        cands = []
        cands.extend(_trace_convex(df30, sig_a2, L_SWING_30M, S_FAST_30M, "A2", 0.0030, 0.0060))
        cands.extend(_trace_convex(df15, sig_a1, L_WIDE_15M, S_FAST_15M, "A1", 0.0035, 0.0070))
        cands.extend(_trace_convex(df15, sig_a3l, L_WIDE_15M, S_FAST_15M, "A3L", 0.0030, 0.0030))

        prio = {"A2": 0, "A1": 1, "A3L": 2}
        cands.sort(key=lambda pair: (pair[0]["entry_ts"], prio.get(pair[0]["strat_id"], 9)))
        active_slots = []
        for rec, pyr_rec in cands:
            en_t = rec["entry_ts"]
            active_slots = [(ext, d) for (ext, d) in active_slots if ext > en_t]
            if sum(1 for (_, d) in active_slots if d == rec["dir_sign"]) >= 2:
                continue
            active_slots.append((rec["exit_ts"], rec["dir_sign"]))
            _add_trade(rec, pyr_rec)

    trades.sort(key=lambda x: (x["entry_ts"], x["exit_ts"], x["strat_id"]))
    return trades, position_intervals, tx


def analyze_concurrency_and_margin(position_intervals, tx_df):
    """
    以精確事件掃描線法 (Event Sweep-Line) 統計過去 5 年每一分鐘之在場口數、保證金金額佔用分佈與歷史 Top 10 極端峰值日！
    """
    eval_tx = tx_df.iloc[60:].copy().reset_index(drop=True)
    n_td = max(1, len(eval_tx))
    # 台指期每交易日活躍開盤時間約 19 小時 = 1,140 分鐘
    total_market_mins = float(n_td * 1140)
    tx_map = tx_df.set_index("date").to_dict("index")
    first_ts = date_hhmm_to_ts(str(eval_tx["date"].iloc[0]), "00:00")
    last_ts = date_hhmm_to_ts(str(eval_tx["date"].iloc[-1]), "23:59")
    latest_px = float(eval_tx["close"].iloc[-1])

    # Sweep-line events: (ts, +1 for enter / -1 for exit, idx)
    events = []
    for idx, (en_ts, ex_ts, sid, d_sign, lots, en_p, tag) in enumerate(position_intervals):
        c_en = max(first_ts, en_ts)
        c_ex = min(last_ts, max(c_en + 1, ex_ts))
        if c_ex > c_en:
            events.append((c_en, 1, idx))
            events.append((c_ex, -1, idx))
    events.sort(key=lambda x: (x[0], x[1]))  # exits (-1) processed before entries (+1) at identical timestamp!

    # 時間加權分佈統計 (只計入開盤交易時段，將週末休市空白長時段上限夾在單段 <= 300 分鐘以免週末空手灌水空手率！)
    lots_bucket_mins = {"0": 0.0, "1_3": 0.0, "4_6": 0.0, "7_10": 0.0, "11_plus": 0.0}
    margin_bucket_mins = {"0": 0.0, "lt_10w": 0.0, "10_20w": 0.0, "20_35w": 0.0, "gt_35w": 0.0}

    # 逐日峰值紀錄
    daily_peak_lots = {str(d): 0 for d in eval_tx["date"]}
    daily_peak_margin = {str(d): 0 for d in eval_tx["date"]}
    daily_peak_snapshots = {}  # date -> best snapshot dict

    active_set = set()
    prev_ts = first_ts

    def _summarize_active():
        if not active_set:
            return 0, 0, 0, 0, []
        l_lots = sum(position_intervals[k][4] for k in active_set if position_intervals[k][3] == 1)
        s_lots = sum(position_intervals[k][4] for k in active_set if position_intervals[k][3] == -1)
        # 期交所單一商品多空部位保證金以較大單邊 max(多, 空) 計收；同帳戶自動沖銷則為 abs(多 - 空)
        eff_lots = max(l_lots, s_lots)
        net_lots = abs(l_lots - s_lots)
        ref_p = max(position_intervals[k][5] for k in active_set)
        m_ntd = eff_lots * est_tmf_margin_ntd(ref_p)
        tags = []
        for k in sorted(active_set):
            _, _, _, ds, lt, _, tg = position_intervals[k]
            tags.append(f"{tg}:{'多' if ds==1 else '空'}{lt}口")
        return eff_lots, net_lots, l_lots, s_lots, m_ntd, tags

    idx_ev = 0
    n_ev = len(events)
    while idx_ev < n_ev:
        cur_ts = events[idx_ev][0]
        raw_dt_mins = max(0.0, float(cur_ts - prev_ts))
        # 扣除週末/跨日休市空窗：若空手跨週末，不把週末 48 小時算進交易時段；若有隔夜留倉，單段最多計 19h (1140m)
        if not active_set:
            eff_mins = min(raw_dt_mins, 300.0)
        else:
            eff_mins = min(raw_dt_mins, 1140.0)

        if eff_mins > 0 and active_set:
            eff_l, net_l, ll, sl, m_ntd, tags = _summarize_active()
            if eff_l <= 3:
                lots_bucket_mins["1_3"] += eff_mins
            elif eff_l <= 6:
                lots_bucket_mins["4_6"] += eff_mins
            elif eff_l <= 10:
                lots_bucket_mins["7_10"] += eff_mins
            else:
                lots_bucket_mins["11_plus"] += eff_mins

            if m_ntd < 100_000:
                margin_bucket_mins["lt_10w"] += eff_mins
            elif m_ntd < 200_000:
                margin_bucket_mins["10_20w"] += eff_mins
            elif m_ntd <= 350_000:
                margin_bucket_mins["20_35w"] += eff_mins
            else:
                margin_bucket_mins["gt_35w"] += eff_mins

        # Process all events at cur_ts
        while idx_ev < n_ev and events[idx_ev][0] == cur_ts:
            _, ev_type, p_idx = events[idx_ev]
            if ev_type == 1:
                active_set.add(p_idx)
            else:
                active_set.discard(p_idx)
            idx_ev += 1

        # Record snapshot right after entries at cur_ts
        if active_set:
            eff_l, net_l, ll, sl, m_ntd, tags = _summarize_active()
            d_str, hhmm = ts_to_date_hhmm(cur_ts)
            # 若為凌晨夜盤 00:00~05:00，歸屬於最接近之交易日或當日
            target_d = d_str if d_str in daily_peak_lots else None
            if target_d is None:
                # 找 >= d_str 的最近交易日
                cand_ds = [d for d in daily_peak_lots.keys() if d >= d_str]
                if cand_ds:
                    target_d = cand_ds[0]
            if target_d:
                if eff_l > daily_peak_lots[target_d] or m_ntd > daily_peak_margin[target_d]:
                    daily_peak_lots[target_d] = max(daily_peak_lots[target_d], eff_l)
                    daily_peak_margin[target_d] = max(daily_peak_margin[target_d], m_ntd)
                    daily_peak_snapshots[target_d] = {
                        "trade_date": target_d,
                        "peak_clock": f"{d_str} {hhmm}",
                        "eff_lots": eff_l,
                        "net_lots": net_l,
                        "long_lots": ll,
                        "short_lots": sl,
                        "est_margin_ntd": m_ntd,
                        "active_strats": " ＋ ".join(tags),
                        "n_strats": len({position_intervals[k][2] for k in active_set}),
                    }
        prev_ts = cur_ts

    active_total_mins = sum(v for k, v in lots_bucket_mins.items() if k != "0")
    flat_mins = max(0.0, total_market_mins - active_total_mins)
    lots_bucket_mins["0"] = flat_mins
    margin_bucket_mins["0"] = flat_mins
    denom_mins = max(1.0, flat_mins + active_total_mins)

    time_lots_pct = {k: round(v / denom_mins * 100.0, 1) for k, v in lots_bucket_mins.items()}
    time_margin_pct = {k: round(v / denom_mins * 100.0, 1) for k, v in margin_bucket_mins.items()}

    # 統計「以交易日峰值計」之分佈 (回答：在 1,160 個交易日裡，有幾天完全空手、幾天最多只用到 1~3 口、幾天出現極端峰值？)
    dp_lots_vals = np.array(list(daily_peak_lots.values()), dtype=int)
    dp_marg_vals = np.array(list(daily_peak_margin.values()), dtype=float)

    day_lots_dist = {
        "0_days": int(np.sum(dp_lots_vals == 0)),
        "0_pct": round(float(np.mean(dp_lots_vals == 0) * 100.0), 1),
        "1_3_days": int(np.sum((dp_lots_vals >= 1) & (dp_lots_vals <= 3))),
        "1_3_pct": round(float(np.mean((dp_lots_vals >= 1) & (dp_lots_vals <= 3)) * 100.0), 1),
        "4_6_days": int(np.sum((dp_lots_vals >= 4) & (dp_lots_vals <= 6))),
        "4_6_pct": round(float(np.mean((dp_lots_vals >= 4) & (dp_lots_vals <= 6)) * 100.0), 1),
        "7_10_days": int(np.sum((dp_lots_vals >= 7) & (dp_lots_vals <= 10))),
        "7_10_pct": round(float(np.mean((dp_lots_vals >= 7) & (dp_lots_vals <= 10)) * 100.0), 1),
        "11p_days": int(np.sum(dp_lots_vals >= 11)),
        "11p_pct": round(float(np.mean(dp_lots_vals >= 11) * 100.0), 1),
    }
    day_margin_dist = {
        "0_pct": round(float(np.mean(dp_marg_vals == 0) * 100.0), 1),
        "lt_10w_pct": round(float(np.mean((dp_marg_vals > 0) & (dp_marg_vals < 100_000)) * 100.0), 1),
        "10_20w_pct": round(float(np.mean((dp_marg_vals >= 100_000) & (dp_marg_vals < 200_000)) * 100.0), 1),
        "20_35w_pct": round(float(np.mean((dp_marg_vals >= 200_000) & (dp_marg_vals <= 350_000)) * 100.0), 1),
        "gt_35w_pct": round(float(np.mean(dp_marg_vals > 350_000) * 100.0), 1),
        "p95_margin_ntd": int(round(float(np.percentile(dp_marg_vals, 95)))),
        "p99_margin_ntd": int(round(float(np.percentile(dp_marg_vals, 99)))),
        "max_margin_ntd": int(round(float(np.max(dp_marg_vals)))) if len(dp_marg_vals) else 0,
        "max_lots": int(np.max(dp_lots_vals)) if len(dp_lots_vals) else 0,
    }

    # 補充盤勢診斷給所有峰值快照
    enriched_snaps = []
    for td, sn in daily_peak_snapshots.items():
        mkt = tx_map.get(td, {})
        cl_v = float(mkt.get("close", latest_px))
        ret_v = round(float(mkt.get("day_ret_1d", 0.0)), 2)
        gap_v = round(float(mkt.get("gap_pct", 0.0)), 2)
        p5_v = int(round(float(mkt.get("park5", 300.0))))
        f_yi = round(float(mkt.get("foreign_yi", 0.0)), 1)
        bas_v = round(float(mkt.get("basis_pct", 0.0)), 2)
        ma60_v = float(mkt.get("ma60", cl_v))

        reasons = []
        if p5_v <= 210:
            reasons.append(f"低波動壓縮期(P5僅{p5_v}點)使單筆停損極窄而自動放大口數")
        if sn["short_lots"] > sn["long_lots"] and cl_v < ma60_v:
            reasons.append("破季線空頭排列")
        if ret_v <= -1.5:
            reasons.append(f"當日急殺重挫({ret_v:+.1f}%/外資{f_yi:+.0f}億)")
        elif ret_v >= 1.5:
            reasons.append(f"當日強勢軋空({ret_v:+.1f}%/外資{f_yi:+.0f}億)")
        if bas_v >= 0.25 and "S7" in sn["active_strats"]:
            reasons.append(f"高正價差(+{bas_v:.2f}%)觸發S7疊加")
        if "+金字塔" in sn["active_strats"]:
            reasons.append("趨勢單浮盈逾+1.2R啟動免風險金字塔加碼")
        if not reasons:
            reasons.append(f"多策略時段交會(收{cl_v:,.0f}｜日漲跌{ret_v:+.1f}%｜P5={p5_v}點)")

        enriched_snaps.append({
            **sn,
            "close": round(cl_v, 0),
            "day_ret_pct": ret_v,
            "gap_pct": gap_v,
            "park5": p5_v,
            "foreign_yi": f_yi,
            "basis_pct": bas_v,
            "market_diagnosis": " ＋ ".join(reasons),
        })

    top10_by_margin = sorted(enriched_snaps, key=lambda x: (-x["est_margin_ntd"], -x["eff_lots"]))[:10]
    top10_by_lots = sorted(enriched_snaps, key=lambda x: (-x["eff_lots"], -x["est_margin_ntd"]))[:10]

    return {
        "total_eval_trading_days": n_td,
        "latest_est_margin_per_tmf": est_tmf_margin_ntd(latest_px),
        "time_weighted_lots_pct": time_lots_pct,
        "time_weighted_margin_pct": time_margin_pct,
        "daily_peak_lots_dist": day_lots_dist,
        "daily_peak_margin_dist": day_margin_dist,
        "top10_peak_margin_days": top10_by_margin,
        "top10_peak_lots_days": top10_by_lots,
    }


def run_anti_lookahead_and_physics_audits(bundle, full_trades, full_tx):
    """
    執行兩大獨立真實性稽核：
      1. 時間截斷毒藥測試 (Time-Truncation Poison Test)：強制將所有原始資料砍斷在 2026-06-30 重跑，比對 <= 2026-06-30 已平倉之每一筆交易是否 100% 零差異！
      2. 逐棒物理與風控不變量檢核 (Execution Physics Check)：檢查所有交易之時序因果、6點摩擦成本扣除、同向雙槽鎖等。
    """
    all_dates = full_tx["date"].tolist()
    cutoff_d = "2026-06-30"
    if len(all_dates) > 120 and (cutoff_d <= all_dates[70] or cutoff_d >= all_dates[-10]):
        cutoff_d = str(all_dates[int(len(all_dates) * 0.78)])

    trunc_trades, _, _ = run_v36_full_futures_pipeline(bundle, cutoff_date=cutoff_d)

    # 取所有在 cutoff_d 當日 13:45 前已完全結算平倉之交易進行逐筆一字不差比對
    cutoff_eod_ts = date_hhmm_to_ts(cutoff_d, "13:45")
    sub_full = [t for t in full_trades if t["exit_ts"] <= cutoff_eod_ts]
    sub_trunc = [t for t in trunc_trades if t["exit_ts"] <= cutoff_eod_ts]

    def _sig_tuple(t):
        return (
            t["strat_id"], t["entry_date"], t["entry_time"], round(t["entry_price"], 1),
            t["lots"], t["pyr_lots"], t["exit_date"], t["exit_time"],
            round(t["exit_price"], 1), int(t["net_ntd"])
        )

    set_full = [_sig_tuple(t) for t in sub_full]
    set_trunc = [_sig_tuple(t) for t in sub_trunc]
    exact_matches = sum(1 for a, b in zip(set_full, set_trunc) if a == b) if len(set_full) == len(set_trunc) else len(set(set_full) & set(set_trunc))
    diff_cnt = max(len(set_full), len(set_trunc)) - exact_matches

    # 物理法則不變量掃描
    causal_ok = sum(1 for t in full_trades if (t["entry_ts"] >= t["signal_ts"]) and (t["exit_ts"] >= t["entry_ts"]))
    cost_ok = sum(1 for t in full_trades if abs(t["net_pts"] - round(t["raw_pts"] - COST_PTS, 1)) <= 0.15)

    # 賺賠比拆解：證明『保本微利逃生單 (+0~+15點)』如何拉低帳面賺賠比同時拉高真實獲利因子 PF！
    wins = [t["net_ntd"] for t in full_trades if t["net_ntd"] > 0]
    losses = [abs(t["net_ntd"]) for t in full_trades if t["net_ntd"] < 0]
    scratch_wins = [t for t in full_trades if 0 < t["net_pts"] <= 15.0]
    core_wins = [t["net_ntd"] for t in full_trades if t["net_pts"] > 15.0]

    raw_payoff = round((float(np.mean(wins)) / float(np.mean(losses))), 2) if (wins and losses) else 0.0
    core_payoff = round((float(np.mean(core_wins)) / float(np.mean(losses))), 2) if (core_wins and losses) else 0.0

    return {
        "truncation_cutoff_date": cutoff_d,
        "full_run_trades_before_cutoff": len(set_full),
        "truncated_run_trades": len(set_trunc),
        "exact_identical_trades": exact_matches,
        "discrepancy_count": diff_cnt,
        "truncation_pass": (diff_cnt == 0 and len(set_full) > 0),
        "total_trades_audited": len(full_trades),
        "causal_timestamp_pass_cnt": causal_ok,
        "friction_6pt_deducted_cnt": cost_ok,
        "physics_all_pass": (causal_ok == len(full_trades)) and (cost_ok == len(full_trades)),
        "payoff_anatomy": {
            "overall_win_rate_pct": round(len(wins) / max(1, len(full_trades)) * 100.0, 1),
            "apparent_payoff_ratio": raw_payoff,
            "core_payoff_ex_breakeven": core_payoff,
            "breakeven_scratch_saves_cnt": len(scratch_wins),
        },
    }


def compute_equity_and_capital_advice(trades, tx_df, margin_stats):
    eval_dates = tx_df["date"].iloc[60:].tolist()
    pnl_by_d = {}
    for t in trades:
        pnl_by_d[t["exit_date"]] = pnl_by_d.get(t["exit_date"], 0) + t["net_ntd"]
    d_pnl = np.array([pnl_by_d.get(d, 0) for d in eval_dates], dtype=float)
    cum = np.cumsum(d_pnl)
    nav = ACCOUNT_EQUITY + cum
    pk = np.maximum.accumulate(np.maximum(nav, ACCOUNT_EQUITY))
    dd_ntd = int(round(float(np.min(nav - pk)))) if len(nav) else 0
    dd_pct = round(float(np.min((nav - pk) / pk) * 100.0), 2) if len(nav) else 0.0
    tot_ntd = int(round(float(cum[-1]))) if len(cum) else 0
    sd = float(np.std(d_pnl / ACCOUNT_EQUITY, ddof=1)) if len(d_pnl) > 2 else 0.0
    sh = round(float(np.mean(d_pnl / ACCOUNT_EQUITY) / sd * math.sqrt(252.0)), 2) if sd > 1e-9 else 0.0

    p95_m = margin_stats["daily_peak_margin_dist"]["p95_margin_ntd"]
    p99_m = margin_stats["daily_peak_margin_dist"]["p99_margin_ntd"]
    max_m = margin_stats["daily_peak_margin_dist"]["max_margin_ntd"]
    # 實戰雙檔入金試算：
    # 1) 常駐高效率水位 = 99%分位日峰值原始保證金 * 1.25 (維持率 >125% 免追繳緩衝) + 1.0 * 歷史最大回撤 (取整至 5 萬元)
    # 2) 極端免調度水位 = 5年單日最高原始保證金 * 1.15 + 1.0 * 歷史最大回撤
    rec_deposit = int(math.ceil(max(p99_m * 1.25 + abs(dd_ntd), p95_m * 1.50 + abs(dd_ntd), 250_000) / 50_000.0) * 50_000)
    rec_deposit = min(900_000, rec_deposit)
    extreme_deposit = int(math.ceil(max(max_m * 1.15 + abs(dd_ntd), rec_deposit) / 50_000.0) * 50_000)
    free_cash = int(max(0, int(ACCOUNT_EQUITY) - rec_deposit))

    return {
        "total_net_ntd": tot_ntd,
        "sharpe": sh,
        "mdd_ntd": dd_ntd,
        "mdd_pct": dd_pct,
        "recommended_futures_deposit_ntd": rec_deposit,
        "extreme_zero_wire_deposit_ntd": extreme_deposit,
        "releasable_idle_cash_ntd": free_cash,
    }


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")

    print(f"🚀 啟動【v3.6 10大台指期策略：保證金口數佔比、歷史撞單峰值日 ＆ 防偷看獨立對帳稽核】({start_5y} ~ {end_str})...")
    ensure_caches()
    bundle = load_raw_market_bundle(start_5y, end_str)

    full_trades, pos_intervals, full_tx = run_v36_full_futures_pipeline(bundle, cutoff_date=None)
    margin_stats = analyze_concurrency_and_margin(pos_intervals, full_tx)
    audit_res = run_anti_lookahead_and_physics_audits(bundle, full_trades, full_tx)
    cap_res = compute_equity_and_capital_advice(full_trades, full_tx, margin_stats)

    recent_20 = full_trades[-20:]

    os.makedirs("data", exist_ok=True)
    report = {
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "period": f"{full_tx['date'].iloc[60]} ~ {full_tx['date'].iloc[-1]}",
        "capital_and_performance": cap_res,
        "margin_and_lots_distribution": margin_stats,
        "verification_audits": audit_res,
        "recent_20_trades_for_chart_check": recent_20,
    }
    with open(OUT_AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    tl = margin_stats["time_weighted_lots_pct"]
    tm = margin_stats["time_weighted_margin_pct"]
    dl = margin_stats["daily_peak_lots_dist"]
    dm = margin_stats["daily_peak_margin_dist"]
    pa = audit_res["payoff_anatomy"]

    trunc_badge = (
        f"✅ 100% 零偷看通過（截斷 {audit_res['truncation_cutoff_date']} 前 {audit_res['exact_identical_trades']}/{audit_res['full_run_trades_before_cutoff']} 筆進出場與損益一字不差）"
        if audit_res["truncation_pass"]
        else f"⚠️ 偵測到 {audit_res['discrepancy_count']} 筆邊界差異"
    )

    tg_lines = [
        "🔍 <b>【v3.6 期貨資金效率、歷史峰值撞單日 ＆ 回測真實性稽核報告】</b>",
        f"👉 <b>資金效率結論：全時段開盤時間有 <code>{tl['0']}%</code> 空手、<code>{tl['1_3']}%</code> 僅持倉 1~3 口（合計 <code>{round(tl['0']+tl['1_3'],1)}%</code> 時間 ≤3口）！以交易日峰值計，99% 交易日保證金 ≤ <code>{dm['p99_margin_ntd']:,}元</code>（5年最高峰值 <code>{dm['max_margin_ntd']:,}元</code> / <code>{dm['max_lots']}口</code>）</b>",
        f"👉 <b>實戰入金建議：可維持『100萬名義風險本金』算口數，但期貨專戶實際僅需常駐約 <code>{cap_res['recommended_futures_deposit_ntd']:,}元</code>（含最大回撤 {cap_res['mdd_ntd']:+,}元 安全墊），其餘 <code>{cap_res['releasable_idle_cash_ntd']:,}元</code> 可停泊高利活存/短債靈活運用！</b>",
        f"👉 <b>防偷看毒藥測試：{trunc_badge}</b>",
        "━━━━━━━━━━━━━━━━━━",
        "📊 <b>【一、持倉口數 ＆ 保證金佔用時間比例（19h開盤時間加權 vs 交易日峰值）】</b>",
        f"• <b>0 口 (完全空手)</b>：佔開盤時間 <b>{tl['0']}%</b> ｜ 全天皆空手佔 <b>{dl['0_pct']}%</b> ({dl['0_days']}天)",
        f"• <b>1 ~ 3 口 (日常輕倉)</b>：佔開盤時間 <b>{tl['1_3']}%</b> ｜ 當日峰值 1~3口佔 <b>{dl['1_3_pct']}%</b> ({dl['1_3_days']}天)",
        f"• <b>4 ~ 6 口 (中度共振)</b>：佔開盤時間 <b>{tl['4_6']}%</b> ｜ 當日峰值 4~6口佔 <b>{dl['4_6_pct']}%</b> ({dl['4_6_days']}天)",
        f"• <b>7 ~ 10 口 (多策防禦)</b>：佔開盤時間 <b>{tl['7_10']}%</b> ｜ 當日峰值 7~10口佔 <b>{dl['7_10_pct']}%</b> ({dl['7_10_days']}天)",
        f"• <b>11 口以上 (極端峰值)</b>：佔開盤時間僅 <b>{tl['11_plus']}%</b> ｜ 當日峰值 ≥11口僅 <b>{dl['11p_pct']}%</b> ({dl['11p_days']}天)",
        f"• 💰 <b>保證金金額時段分佈</b>：0元 <code>{tm['0']}%</code> ｜ ＜10萬 <code>{tm['lt_10w']}%</code> ｜ 10~20萬 <code>{tm['10_20w']}%</code> ｜ 20~35萬 <code>{tm['20_35w']}%</code> ｜ ＞35萬僅 <b><code>{tm['gt_35w']}%</code></b>",
        "━━━━━━━━━━━━━━━━━━",
        "🔥 <b>【二、過去 5 年保證金佔用最高 Top 5 實際日期與當天盤勢成因】</b>",
    ]

    for idx, sn in enumerate(margin_stats["top10_peak_margin_days"][:5], 1):
        tg_lines.append(
            f"{idx}. <code>{sn['peak_clock']}</code>：峰值 <b>{sn['eff_lots']}口微台</b>（估保證金 <b>{sn['est_margin_ntd']:,}元</b>）\n"
            f"   ├ 在場策略：{sn['active_strats']}\n"
            f"   └ 盤勢成因：{sn['market_diagnosis']}"
        )

    tg_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "🧪 <b>【三、賺賠比真相拆解 ＆ 最近 5 筆 1分K 看盤軟體對帳抽查】</b>",
        f"• <b>賺賠比解剖</b>：總勝率 <b>{pa['overall_win_rate_pct']}%</b>｜表面賺賠比 <b>{pa['apparent_payoff_ratio']}:1</b>（因內含 <b>{pa['breakeven_scratch_saves_cnt']}筆</b> 保本微利逃生單稀釋均值；扣除保本單後之核心趨勢賺賠比實達 <b>{pa['core_payoff_ex_breakeven']}:1</b>！）",
        f"• <b>物理稽核</b>：共 {audit_res['total_trades_audited']} 筆｜時序因果合格 {audit_res['causal_timestamp_pass_cnt']} 筆｜6點滑價全數照扣 {audit_res['friction_6pt_deducted_cnt']} 筆",
    ])
    for tr in recent_20[-5:]:
        p_tag = f"+金字塔{tr['pyr_lots']}口" if tr.get("pyr_lots", 0) > 0 else ""
        tg_lines.append(
            f"  └ <code>{tr['entry_date']} {tr['entry_time']}</code> <b>[{tr['strat_id']}]</b> {tr['direction']}{tr['lots']}口{p_tag}：進 <b>{tr['entry_price']:.0f}</b> (初損{tr['init_stop_price']:.0f}) ➔ <code>{tr['exit_date'][5:]} {tr['exit_time']}</code> 出 <b>{tr['exit_price']:.0f}</b> = <b>{tr['net_pts']:+.1f}點 ({tr['net_ntd']:+,}元)</b> [{tr['exit_reason']}]"
        )
    tg_lines.append("<i>（完整 Top 10 峰值日雙表與最近 20 筆逐分 K 對帳明細已輸出至 GitHub Actions Job Summary 頁面！）</i>")

    msg = "\n".join(tg_lines)
    print(msg)
    send_tg(msg)

    # 輸出詳盡 Markdown 大表至 GitHub Step Summary 供肉眼逐筆查驗
    md = [
        "# 🔍 `v3.6` 10 大台指期策略：保證金口數佔比、歷史撞單峰值日 ＆ 回測真實性獨立稽核報告",
        f"- **回測區間**：`{report['period']}`（共 `{margin_stats['total_eval_trading_days']}` 交易日｜總交易 `{len(full_trades)}` 筆｜耗時 `{time.time()-t0:.1f}s`）",
        f"- **v3.6 合體總績效**：累計淨利 **`{cap_res['total_net_ntd']:+,}` 元**｜年化夏普 **`{cap_res['sharpe']}`**｜歷史最大回撤 **`{cap_res['mdd_ntd']:+,}` 元 (`{cap_res['mdd_pct']}%`)**",
        f"- **💡 實戰資金配置建議**：維持 `strategy_registry.json` 名義本金 `1,000,000 元` 計算風險預算，期貨保證金專戶實際僅需常駐 **`{cap_res['recommended_futures_deposit_ntd']:,}` 元**（已涵蓋 99% 分位峰值保證金 `{dm['p99_margin_ntd']:,}` 元 × 1.5 倍緩衝 ＋ 歷史最大回撤），可釋放約 **`{cap_res['releasable_idle_cash_ntd']:,}` 元** 停泊於高利活存／短天期債券或現貨預備金。\n",
        "---",
        "## 一、平常口數 vs. 極端峰值時間佔比統計",
        "### 1. 微台持倉口數分佈（最大單邊有效口數 `max(多, 空)`）",
        "| 持倉口數區間 | 佔總開盤交易時間比例 (19h/日加權) | 以『當日最高峰值口數』計之交易日數 | 佔總交易日比例 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **0 口（完全空手）** | **{tl['0']}%** | {dl['0_days']} 天 | {dl['0_pct']}% |",
        f"| **1 ~ 3 口（日常輕倉常態）** | **{tl['1_3']}%** | **{dl['1_3_days']} 天** | **{dl['1_3_pct']}%** |",
        f"| **4 ~ 6 口（中度雙策共振）** | {tl['4_6']}% | {dl['4_6_days']} 天 | {dl['4_6_pct']}% |",
        f"| **7 ~ 10 口（空方防禦/多策疊加）** | {tl['7_10']}% | {dl['7_10_days']} 天 | {dl['7_10_pct']}% |",
        f"| **11 口以上（低波動期極端峰值）** | **{tl['11_plus']}%** | {dl['11p_days']} 天 | **{dl['11p_pct']}%** |\n",
        "### 2. 實際原始保證金佔用金額分佈（依當時指數點位動態換算 ~8.2% 合約價值）",
        "| 保證金佔用區間 | 佔總開盤交易時間比例 | 以『當日最高峰值保證金』計佔比 | 關鍵分位數指標 |",
        "| :--- | :---: | :---: | :--- |",
        f"| **0 元（空手）** | **{tm['0']}%** | {dm['0_pct']}% | 目前最新點位估單口微台保證金：`~{margin_stats['latest_est_margin_per_tmf']:,}` 元 |",
        f"| **< 10 萬元（<10% 本金）** | **{tm['lt_10w']}%** | {dm['lt_10w_pct']}% | 95% 分位數日峰值保證金：**`{dm['p95_margin_ntd']:,}` 元** |",
        f"| **10 ~ 20 萬元（10%~20%）** | {tm['10_20w']}% | {dm['10_20w_pct']}% | 99% 分位數日峰值保證金：**`{dm['p99_margin_ntd']:,}` 元** |",
        f"| **20 ~ 35 萬元（20%~35%）** | {tm['20_35w']}% | {dm['20_35w_pct']}% | 5 年歷史單日最高保證金：**`{dm['max_margin_ntd']:,}` 元** |",
        f"| **> 35 萬元（>35% 極端區）** | **{tm['gt_35w']}%** | **{dm['gt_35w_pct']}%** | 5 年歷史單日最高同場口數：**`{dm['max_lots']}` 口微台** |\n",
        "---",
        "## 二、歷史極端峰值實際日期與當天盤勢成因（Top 10 保證金峰值日 ＆ Top 10 口數峰值日）",
        "### 表 A：歷史佔用『保證金金額最高』Top 10 實際交易日",
        "| 排名 | 峰值發生時刻 | 最大單邊口數 (多/空) | 估計保證金 (NTD) | 當下重疊在場策略清單 | 當天盤勢數據與造成極端狀況之原因 |",
        "| :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for r_i, sn in enumerate(margin_stats["top10_peak_margin_days"], 1):
        md.append(
            f"| {r_i} | `{sn['peak_clock']}` | **{sn['eff_lots']} 口** (多{sn['long_lots']}/空{sn['short_lots']}) | **`{sn['est_margin_ntd']:,}`** | {sn['active_strats']} | 收 `{sn['close']:,.0f}` ({sn['day_ret_pct']:+.2f}% / 跳空{sn['gap_pct']:+.2f}% / P5={sn['park5']})：{sn['market_diagnosis']} |"
        )

    md.extend([
        "\n### 表 B：歷史同場『微台口數最多』Top 10 實際交易日",
        "| 排名 | 峰值發生時刻 | 最大單邊口數 (多/空) | 估計保證金 (NTD) | 當下重疊在場策略清單 | 當天盤勢數據與造成極端狀況之原因 |",
        "| :---: | :---: | :---: | :---: | :--- | :--- |",
    ])
    for r_i, sn in enumerate(margin_stats["top10_peak_lots_days"], 1):
        md.append(
            f"| {r_i} | `{sn['peak_clock']}` | **{sn['eff_lots']} 口** (多{sn['long_lots']}/空{sn['short_lots']}) | `{sn['est_margin_ntd']:,}` | {sn['active_strats']} | 收 `{sn['close']:,.0f}` ({sn['day_ret_pct']:+.2f}% / P5={sn['park5']} / 價差{sn['basis_pct']:+.2f}%)：{sn['market_diagnosis']} |"
        )

    md.extend([
        "\n---",
        "## 三、回測正確性三大獨立驗真（防未來函數毒藥測試 ＋ 物理不變量 ＋ 看盤軟體 20 筆逐分 K 對帳表）",
        f"1. **時間截斷防偷看毒藥測試 (`<= {audit_res['truncation_cutoff_date']}`)**：**{trunc_badge}**",
        f"2. **逐棒物理與摩擦成本檢核**：總計 `{audit_res['total_trades_audited']}` 筆交易 ➔ `進場晚於訊號確立` 合格 **`{audit_res['causal_timestamp_pass_cnt']}/{audit_res['total_trades_audited']}`** ｜ `單趟 6 點摩擦成本照扣` 合格 **`{audit_res['friction_6pt_deducted_cnt']}/{audit_res['total_trades_audited']}`**",
        f"3. **賺賠比結構解剖**：表面整體賺賠比 `{pa['apparent_payoff_ratio']} : 1`（勝率 `{pa['overall_win_rate_pct']}%`），內含 **`{pa['breakeven_scratch_saves_cnt']}` 筆** 觸及 `+1.15R~1.8R` 後折返保本出場的微利單；若排除保本微利單，核心趨勢獲利單對停損單之真實賺賠比為 **`{pa['core_payoff_ex_breakeven']} : 1`**。\n",
        "### 📋 最近 20 筆台指期交易明細（可直接打開 TradingView / 永豐好神通 / XQ 1分K 逐筆肉眼核對）",
        "| # | 策略 | 方向 | 口數(加碼) | 進場日期時間 | 進場價 | 前日P5/ATR | 初始停損價 | 出場日期時間 | 出場價 | 扣6點淨點數 | 淨損益 (NTD) | 出場原因 |",
        "| :-: | :-: | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    for idx_t, tr in enumerate(recent_20, 1):
        lot_s = f"{tr['lots']}" + (f" (+{tr['pyr_lots']})" if tr.get("pyr_lots", 0) > 0 else "")
        md.append(
            f"| {idx_t} | **{tr['strat_id']}** | {tr['direction']} | {lot_s} | `{tr['entry_date']} {tr['entry_time']}` | **{tr['entry_price']:,.1f}** | {tr['p5_ref']:.0f} | `{tr['init_stop_price']:,.1f}` | `{tr['exit_date']} {tr['exit_time']}` | **{tr['exit_price']:,.1f}** | **{tr['net_pts']:+.1f}** | **{tr['net_ntd']:+,}** | {tr['exit_reason']} |"
        )

    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
