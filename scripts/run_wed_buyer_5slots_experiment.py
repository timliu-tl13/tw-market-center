import os
import re
import sys
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
import requests
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor
try:
    import lightgbm as lgb
except Exception:
    lgb = None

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

TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
TXO_RAW_PATH = "data/txo_daily_raw_5y.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
WED_CHAIN_CACHE_PATH = "data/txo_wed_chain_cache.parquet"
OUT_EXP_JSON = "data/wed_buyer_5slots_experiment.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
BUDGET_NTD = 5_000.0          # 統一單次風險預算 0.50% = 5,000 元 (買方權利金上限 = 微台單筆停損預算)
TMF_POINT_VALUE = 10.0
TXO_POINT_VALUE = 50.0
MAX_TMF_LOTS = 15
BUYER_MAX_LOTS = 6

FUT_COST_PTS = 6.0            # 微台單趟摩擦成本 (點)
DAY_BUY_SLIP_PTS = 2.0        # 日盤選擇權單買摩擦成本 (點)
NIGHT_BUY_SLIP_PTS = 3.5      # 夜盤選擇權價外造市寬點差摩擦成本 (點)
DEBIT_SPREAD_SLIP_PTS = 2.6   # 買方垂直價差兩腳合計摩擦成本 (點)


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


def finmind_get(dataset, data_id=None, start_date=None, end_date=None, timeout=22):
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
            time.sleep(1.2 * (attempt + 1))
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


def park5_fallback(hi_arr, lo_arr):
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
            out[i] = float(v) if (v and v > 0) else park5_fallback(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1])
        else:
            out[i] = park5_fallback(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1])
    return out


def is_third_wednesday(dt_obj):
    return dt_obj.weekday() == 2 and (15 <= dt_obj.day <= 21)


def parse_txo_contract_rank(c_str):
    s = str(c_str or "").strip().upper()
    if "/" in s or "-" in s or len(s) < 6 or (not s[:6].isdigit()):
        return None
    ym = int(s[:6])
    suf = s[6:]
    w_map = {"W1": 1, "W2": 2, "": 3, "W3": 3, "W4": 4, "W5": 5}
    if suf not in w_map:
        return None
    return (ym, w_map[suf])


def calc_strike_step(spot_level):
    return 100.0 if spot_level >= 21000.0 else 50.0


def round_to_strike(px, step=50.0, mode="nearest"):
    if mode == "ceil":
        return float(math.ceil(px / step) * step)
    if mode == "floor":
        return float(math.floor(px / step) * step)
    return float(round(px / step) * step)


def park5_to_day_sigma_pct(spot, p5_pts):
    return max(0.0035, (float(p5_pts) / max(float(spot), 1000.0)) / 1.58)


def bs_0dte_dayclock_price(spot, strike, eff_hours_left, day_sigma_pct, iv_mult=1.12, use_smile=True, is_call=True):
    """
    v3.1 校準日盤 4.75h 變異數時鐘定價：
      - 日盤 08:45 -> 13:30 結算為 4.75 小時 (var_frac = (H / 4.75) ** 0.88)。
      - 週二夜盤 22:35 進場時，除涵蓋隔日完整 4.75h 日盤變異數外，另加計美股下半夜隔夜跳空變異數 (eff_hours_left = 6.35h -> var_frac ~ 1.29x 日盤變異數)。
    """
    S = max(1000.0, float(spot))
    K = max(1000.0, float(strike))
    H = max(0.04, float(eff_hours_left))
    dsig = max(0.0025, float(day_sigma_pct))

    var_frac = (H / 4.75) ** 0.88
    base_std_rem = S * dsig * math.sqrt(var_frac)

    otm_z = abs(K - S) / max(30.0, S * dsig)
    smile = (1.0 + (0.15 if not is_call else 0.10) * min(2.2, otm_z)) if use_smile else 1.0
    eff_std = max(8.0, base_std_rem * float(iv_mult) * smile)
    sig_T = max(0.0005, eff_std / S)

    d1 = math.log(S / K) / sig_T + 0.5 * sig_T
    d2 = d1 - sig_T
    px = (S * norm.cdf(d1) - K * norm.cdf(d2)) if is_call else (K * norm.cdf(-d2) - S * norm.cdf(-d1))
    return round(max(0.5, float(px)), 1)


def invert_0dte_iv_mult(mkt_price, spot, strike, eff_hours_left, day_sigma_pct, is_call=True):
    intrinsic = max(0.0, (spot - strike) if is_call else (strike - spot))
    target = float(mkt_price)
    if target <= intrinsic + 0.6:
        return 0.65
    lo_m, hi_m = 0.45, 3.20
    for _ in range(24):
        mid = 0.5 * (lo_m + hi_m)
        est = bs_0dte_dayclock_price(spot, strike, eff_hours_left, day_sigma_pct, iv_mult=mid, use_smile=False, is_call=is_call)
        if est > target:
            hi_m = mid
        else:
            lo_m = mid
    return round(0.5 * (lo_m + hi_m), 3)


def normalize_option_chain_df(raw_df):
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    cols = set(raw_df.columns)
    c_date = "date" if "date" in cols else None
    c_cont = next((c for c in ("contract_date", "contract", "ContractDate") if c in cols), None)
    c_cp = next((c for c in ("call_put", "cp", "CallPut", "option_type") if c in cols), None)
    c_k = next((c for c in ("strike_price", "strike", "StrikePrice") if c in cols), None)
    c_oi = next((c for c in ("open_interest", "oi", "OpenInterest") if c in cols), None)
    if not (c_date and c_cont and c_cp and c_k and c_oi):
        return pd.DataFrame()

    df = raw_df.copy()
    if "trading_session" in cols:
        pos_sub = df[df["trading_session"] == "position"]
        if not pos_sub.empty:
            df = pos_sub.copy()
    if "option_id" in cols:
        txo_sub = df[df["option_id"].astype(str).str.strip().str.upper() == "TXO"]
        if not txo_sub.empty:
            df = txo_sub.copy()

    c_op = next((c for c in ("open", "Open") if c in cols), None)
    c_hi = next((c for c in ("max", "high", "High") if c in cols), None)
    c_lo = next((c for c in ("min", "low", "Low") if c in cols), None)
    c_cl = next((c for c in ("close", "Close") if c in cols), None)
    c_vl = next((c for c in ("Trading_Volume", "volume", "Volume") if c in cols), None)

    cp_raw = df[c_cp].astype(str).str.strip().str.lower()
    cp_norm = np.where(cp_raw.str.startswith("c") | (cp_raw == "買權"), "C", np.where(cp_raw.str.startswith("p") | (cp_raw == "賣權"), "P", ""))

    out = pd.DataFrame({
        "date": df[c_date].astype(str).str.slice(0, 10),
        "contract_date": df[c_cont].astype(str).str.strip().str.upper(),
        "cp": cp_norm,
        "strike": pd.to_numeric(df[c_k], errors="coerce"),
        "open": pd.to_numeric(df[c_op], errors="coerce").fillna(0.0) if c_op else 0.0,
        "high": pd.to_numeric(df[c_hi], errors="coerce").fillna(0.0) if c_hi else 0.0,
        "low": pd.to_numeric(df[c_lo], errors="coerce").fillna(0.0) if c_lo else 0.0,
        "close": pd.to_numeric(df[c_cl], errors="coerce").fillna(0.0) if c_cl else 0.0,
        "vol": pd.to_numeric(df[c_vl], errors="coerce").fillna(0.0) if c_vl else 0.0,
        "oi": pd.to_numeric(df[c_oi], errors="coerce").fillna(0.0),
    })
    out = out[(out["cp"].isin(["C", "P"])) & (out["strike"] > 5000) & (~out["contract_date"].str.contains("/|-", regex=True))].copy()
    return out.drop_duplicates(["date", "contract_date", "cp", "strike"], keep="last").reset_index(drop=True)


def load_wednesday_txo_chains(target_dates_set, wed_only_dates_set=None):
    frames = []
    covered_any, covered_with_ohlc = set(), set()
    for p_cand in (WED_CHAIN_CACHE_PATH, TXO_RAW_PATH):
        if os.path.exists(p_cand):
            try:
                raw = pd.read_parquet(p_cand)
                norm_d = normalize_option_chain_df(raw)
                if not norm_d.empty:
                    norm_d = norm_d[norm_d["date"].isin(target_dates_set)]
                    if not norm_d.empty:
                        frames.append(norm_d)
                        covered_any.update(norm_d["date"].unique().tolist())
                        covered_with_ohlc.update(norm_d[norm_d["open"] > 0]["date"].unique().tolist())
            except Exception:
                pass

    wed_set = wed_only_dates_set or set()
    missing_dates = sorted((target_dates_set - covered_any) | (wed_set - covered_with_ohlc))
    if missing_dates:
        test_d = missing_dates[-1]
        probe_df = normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=test_d, end_date=test_d))
        if not probe_df.empty and (probe_df["open"] > 0).any():
            print(f"📥 從 FinMind 補齊週二/週三 TXO 報價 ({len(missing_dates)} 天)...")
            frames.append(probe_df)
            with ThreadPoolExecutor(max_workers=14) as ex:
                for fut in as_completed([ex.submit(lambda d: normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=d, end_date=d)), d) for d in missing_dates[:-1]]):
                    r = fut.result()
                    if not r.empty:
                        frames.append(r)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["_has_op"] = (combined["open"] > 0).astype(int)
    combined = combined.sort_values("_has_op").drop(columns=["_has_op"]).drop_duplicates(["date", "contract_date", "cp", "strike"], keep="last").reset_index(drop=True)
    try:
        os.makedirs("data", exist_ok=True)
        combined.to_parquet(WED_CHAIN_CACHE_PATH, index=False)
    except Exception:
        pass
    return combined


def extract_near_atm_gamma_walls(chain_day_df, spot_ref, p5_ref):
    if chain_day_df is None or chain_day_df.empty:
        return None
    by_c = chain_day_df.groupby("contract_date", as_index=False)["oi"].sum()
    by_c = by_c[by_c["oi"] >= 500].copy()
    if by_c.empty:
        return None
    by_c["rk"] = by_c["contract_date"].apply(parse_txo_contract_rank)
    by_c = by_c[by_c["rk"].notna()].sort_values("rk")
    if by_c.empty:
        return None

    exp_contract = str(by_c.iloc[0]["contract_date"])
    sub_all = chain_day_df[chain_day_df["contract_date"] == exp_contract].copy()
    gamma_band = max(1.45 * p5_ref, spot_ref * 0.032)
    near_sub = sub_all[(sub_all["strike"] >= spot_ref - gamma_band) & (sub_all["strike"] <= spot_ref + gamma_band)].copy()
    if len(near_sub) < 6:
        near_sub = sub_all[(sub_all["strike"] >= spot_ref * 0.94) & (sub_all["strike"] <= spot_ref * 1.06)].copy()

    step_k = calc_strike_step(spot_ref)
    calls = near_sub[(near_sub["cp"] == "C") & (near_sub["strike"] >= spot_ref - 0.15 * p5_ref)].sort_values("oi", ascending=False)
    puts = near_sub[(near_sub["cp"] == "P") & (near_sub["strike"] <= spot_ref + 0.15 * p5_ref)].sort_values("oi", ascending=False)

    call_wall = float(calls.iloc[0]["strike"]) if not calls.empty else round_to_strike(spot_ref + 0.80 * p5_ref, step_k, "ceil")
    put_wall = float(puts.iloc[0]["strike"]) if not puts.empty else round_to_strike(spot_ref - 0.80 * p5_ref, step_k, "floor")
    if call_wall <= put_wall:
        call_wall = round_to_strike(spot_ref + 0.65 * p5_ref, step_k, "ceil")
        put_wall = round_to_strike(spot_ref - 0.65 * p5_ref, step_k, "floor")

    mp_band = sub_all[(sub_all["strike"] >= spot_ref - 1.8 * p5_ref) & (sub_all["strike"] <= spot_ref + 1.8 * p5_ref)]
    if mp_band.empty:
        mp_band = near_sub
    c_arr = mp_band[mp_band["cp"] == "C"][["strike", "oi"]].to_numpy(float)
    p_arr = mp_band[mp_band["cp"] == "P"][["strike", "oi"]].to_numpy(float)
    best_k, min_pay = round_to_strike(spot_ref, step_k, "nearest"), 1e18
    for kc in np.sort(near_sub["strike"].unique()):
        cpay = float(np.sum(c_arr[:, 1] * np.maximum(0.0, kc - c_arr[:, 0]))) if len(c_arr) else 0.0
        ppay = float(np.sum(p_arr[:, 1] * np.maximum(0.0, p_arr[:, 0] - kc))) if len(p_arr) else 0.0
        if (cpay + ppay) < min_pay:
            min_pay, best_k = (cpay + ppay), float(kc)

    tot_c = float(near_sub[near_sub["cp"] == "C"]["oi"].sum())
    tot_p = float(near_sub[near_sub["cp"] == "P"]["oi"].sum())

    tue_iv_mult = 1.15
    tue_atm = near_sub[(near_sub["close"] >= 10.0) & (near_sub["strike"] >= spot_ref - 0.45 * p5_ref) & (near_sub["strike"] <= spot_ref + 0.45 * p5_ref)]
    if not tue_atm.empty:
        dsig_tue = park5_to_day_sigma_pct(spot_ref, p5_ref)
        ms = [invert_0dte_iv_mult(float(r["close"]), spot_ref, float(r["strike"]), 6.5, dsig_tue, str(r["cp"]) == "C") for _, r in tue_atm.head(6).iterrows()]
        ms = [m for m in ms if 0.55 <= m <= 2.60]
        if ms:
            tue_iv_mult = round(float(np.median(ms)), 3)

    return {
        "exp_contract": exp_contract,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": best_k,
        "near_pc_ratio": round(tot_p / max(1.0, tot_c), 3),
        "oi_skew": round((tot_p - tot_c) / max(1.0, tot_p + tot_c), 3),
        "tue_iv_mult": tue_iv_mult,
    }


def build_wednesday_multislot_dataset(start_date, m1_override=None, spot_override=None, inst_override=None, chain_override=None, breadth_override=None):
    """
    建構週三 6 個決策時點完整特徵與後續 1m 路徑：
      1. TUE_2235 (週二夜盤美股開盤初段 22:35)
      2. WED_0845 (週三期貨開盤 08:45)
      3. WED_0905 (週三現貨開盤 5 分鐘 09:05)
      4. WED_0915 (週三現貨開盤 15 分鐘 09:15 ＋ 台積/6大電子廣度共振)
      5. WED_0930 (週三現貨開盤 30 分鐘 09:30 ＋ 電子擴散廣度共振)
      6. WED_1000 (週三現貨開盤 60 分鐘 10:00 穿牆基準組)
    """
    if m1_override is not None:
        m1 = m1_override.copy()
    else:
        raw_1m = pd.read_parquet(TX_1M_PATH)
        clean_fn = getattr(bbib, "_clean_tx_1m_frame", None)
        m1 = clean_fn(raw_1m) if callable(clean_fn) else raw_1m.copy()

    m1["date"] = m1["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[(m1["close"] > 0) & (m1["date"] >= start_date)].sort_values(["date", "t5"]).reset_index(drop=True)

    day_m = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")]
    day_ohlc = day_m.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 100].sort_values("date").reset_index(drop=True)
    day_ohlc["park5"] = compute_rolling_park5(day_ohlc["d_hi"], day_ohlc["d_lo"], day_ohlc["d_cl"])
    day_ohlc["ma20"] = day_ohlc["d_cl"].rolling(20, min_periods=10).mean().bfill()
    day_ohlc["bias20"] = ((day_ohlc["d_cl"] - day_ohlc["ma20"]) / day_ohlc["ma20"].replace(0, np.nan) * 100.0).fillna(0.0)

    op15 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = True
    if len(chk) >= 5:
        is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    end_str = str(day_ohlc["date"].max())
    taiex = spot_override if spot_override is not None else finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_str)
    spot_map = {str(r["date"])[:10]: sfloat(r["close"]) for _, r in taiex.iterrows()} if (not taiex.empty and "close" in taiex.columns) else {}

    inst = inst_override if inst_override is not None else finmind_get("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_str)
    f_yi_map = {}
    if not inst.empty and {"date", "buy", "sell", "name"}.issubset(set(inst.columns)):
        inst = inst.copy()
        inst["d"] = inst["date"].astype(str).str.slice(0, 10)
        inst["yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        f_yi_map = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("d")["yi"].sum().to_dict()

    breadth_map = {}
    if breadth_override is not None:
        breadth_map = breadth_override
    elif os.path.exists(INTRADAY_FEAT_PATH):
        try:
            bdf = pd.read_parquet(INTRADAY_FEAT_PATH)
            bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
            breadth_map = bdf.drop_duplicates("date").set_index("date").to_dict("index")
        except Exception:
            pass

    td_list = day_ohlc["date"].tolist()
    wed_pairs, needed_chain_dates, wed_only_dates = [], set(), set()
    for idx in range(20, len(td_list)):
        d_cur = td_list[idx]
        dt_c = datetime.strptime(d_cur, "%Y-%m-%d")
        if dt_c.weekday() == 2:
            d_prv = td_list[idx - 1]
            wed_pairs.append((idx, d_prv, d_cur, is_third_wednesday(dt_c)))
            needed_chain_dates.add(d_prv)
            needed_chain_dates.add(d_cur)
            wed_only_dates.add(d_cur)

    chain_all = chain_override if chain_override is not None else load_wednesday_txo_chains(needed_chain_dates, wed_only_dates_set=wed_only_dates)
    chain_by_date = {d: grp for d, grp in chain_all.groupby("date")} if (chain_all is not None and not chain_all.empty) else {}
    m1_by_date = {d: grp for d, grp in m1.groupby("date")}

    rows = []
    paths_by_wed = {}
    quotes_by_wed = {}

    for idx, d_prv, d_wed, is_monthly in wed_pairs:
        prv_row = day_ohlc.iloc[idx - 1]
        p5 = float(prv_row["park5"])
        tue_tx_cl = float(prv_row["d_cl"])
        tue_spot_cl = float(spot_map.get(d_prv) or tue_tx_cl)
        tue_basis = tue_tx_cl - tue_spot_cl
        eff_basis = 0.0 if is_monthly else tue_basis

        g_wed = m1_by_date.get(d_wed)
        if g_wed is None:
            continue
        w1m = g_wed[(g_wed["t5"] >= "08:45") & (g_wed["t5"] <= "13:30")].sort_values("t5")
        if len(w1m) < 110:
            continue
        s_settle = w1m[(w1m["t5"] >= "13:00") & (w1m["t5"] <= "13:30")]
        if len(s_settle) < 10:
            continue

        tx_settle = float(s_settle["close"].mean())
        tx_cl_1330 = float(s_settle.iloc[-1]["close"])
        wed_spot_cl = float(spot_map.get(d_wed) or (tx_cl_1330 - eff_basis))
        opt_settle = wed_spot_cl + (tx_settle - tx_cl_1330)

        # 擷取週二夜盤 15:00~22:35 (供週二夜盤 22:35 決策) 與 全夜盤 15:00~05:00 (供週三 08:45 決策)
        if is_cal_ts:
            g_prv = m1_by_date.get(d_prv, pd.DataFrame())
            aft_all = g_prv[g_prv["t5"] >= "15:00"] if not g_prv.empty else pd.DataFrame()
            aft_2235 = g_prv[(g_prv["t5"] >= "15:00") & (g_prv["t5"] <= "22:35")] if not g_prv.empty else pd.DataFrame()
            morn_list = []
            dt_it = datetime.strptime(d_prv, "%Y-%m-%d") + timedelta(days=1)
            dt_end = datetime.strptime(d_wed, "%Y-%m-%d")
            while dt_it <= dt_end:
                gm = m1_by_date.get(dt_it.strftime("%Y-%m-%d"))
                if gm is not None:
                    morn_list.append(gm[gm["t5"] <= "05:00"])
                dt_it += timedelta(days=1)
            n_full = pd.concat([aft_all] + morn_list, ignore_index=True) if (not aft_all.empty or morn_list) else pd.DataFrame()
            n_after_2235 = pd.concat([g_prv[g_prv["t5"] > "22:35"]] + morn_list + [w1m], ignore_index=True) if not g_prv.empty else w1m
        else:
            aft_2235 = g_wed[(g_wed["t5"] >= "15:00") & (g_wed["t5"] <= "22:35")]
            n_full = pd.concat([g_wed[g_wed["t5"] >= "15:00"], g_wed[g_wed["t5"] <= "05:00"]], ignore_index=True)
            n_after_2235 = pd.concat([g_wed[g_wed["t5"] > "22:35"], g_wed[g_wed["t5"] <= "05:00"], w1m], ignore_index=True)

        px_2235 = float(aft_2235.iloc[-1]["close"]) if len(aft_2235) >= 5 else tue_tx_cl
        n_cl_0500 = float(n_full.iloc[-1]["close"]) if len(n_full) >= 15 else float(w1m.iloc[0]["open"])
        n_rng_full = float(n_full["max"].max() - n_full["min"].min()) if len(n_full) >= 15 else 0.25 * p5

        # 擷取週三日盤各時點零偷看快照 (08:45, 09:05, 09:15, 09:30, 10:00)
        op_0845 = float(w1m.iloc[0]["open"])
        s_0905 = w1m[w1m["t5"] <= "09:05"]
        s_0915 = w1m[w1m["t5"] <= "09:15"]
        s_0930 = w1m[w1m["t5"] <= "09:30"]
        s_1000 = w1m[w1m["t5"] <= "10:00"]
        if any(len(s) < 4 for s in (s_0905, s_0915, s_0930, s_1000)):
            continue

        def _snap(sub_df):
            cl_v = float(sub_df.iloc[-1]["close"])
            hi_v, lo_v = float(sub_df["max"].max()), float(sub_df["min"].min())
            vw_v = float(((sub_df["max"] + sub_df["min"] + sub_df["close"]) / 3.0).mean())
            return cl_v, hi_v, lo_v, vw_v

        px_0905, hi_0905, lo_0905, vw_0905 = _snap(s_0905)
        px_0915, hi_0915, lo_0915, vw_0915 = _snap(s_0915)
        px_0930, hi_0930, lo_0930, vw_0930 = _snap(s_0930)
        px_1000, hi_1000, lo_1000, vw_1000 = _snap(s_1000)

        ch = extract_near_atm_gamma_walls(chain_by_date.get(d_prv), tue_spot_cl, p5)
        step_k = calc_strike_step(tue_spot_cl)
        if ch is None:
            ch = {
                "exp_contract": "PROXY",
                "call_wall": round_to_strike(tue_spot_cl + 0.80 * p5, step_k, "ceil"),
                "put_wall": round_to_strike(tue_spot_cl - 0.80 * p5, step_k, "floor"),
                "max_pain": round_to_strike(tue_spot_cl, step_k, "nearest"),
                "near_pc_ratio": 1.0, "oi_skew": 0.0, "tue_iv_mult": 1.15,
            }

        dsig = park5_to_day_sigma_pct(op_0845 - eff_basis, p5)
        w_day_chain = chain_by_date.get(d_wed)
        iv_mult_0845 = ch["tue_iv_mult"]
        if w_day_chain is not None and not w_day_chain.empty:
            w_exp = w_day_chain[w_day_chain["contract_date"] == ch["exp_contract"]]
            if not w_exp.empty:
                quotes_by_wed[d_wed] = {
                    (str(r["cp"]), float(r["strike"])): {
                        "open": float(r["open"]), "high": float(r["high"]),
                        "low": float(r["low"]), "close": float(r["close"]),
                    }
                    for _, r in w_exp.iterrows()
                }
                atm_sub = w_exp[(w_exp["open"] >= 8.0) & (w_exp["strike"] >= (op_0845 - eff_basis) - 0.6 * p5) & (w_exp["strike"] <= (op_0845 - eff_basis) + 0.6 * p5)]
                if not atm_sub.empty:
                    ms = [invert_0dte_iv_mult(float(r["open"]), op_0845 - eff_basis, float(r["strike"]), 4.75, dsig, str(r["cp"]) == "C") for _, r in atm_sub.iterrows()]
                    ms = [m for m in ms if 0.60 <= m <= 2.60]
                    if ms:
                        iv_mult_0845 = round(float(np.median(ms)), 3)

        # 盤中 09:15 / 09:30 電金權值廣度 (若無該日快取則以 None 標記，由台指微結構代理)
        bf = breadth_map.get(d_wed, {})
        has_bf = bool(bf and pd.notna(bf.get("s15_tsmc_ret")))

        cw_tx = ch["call_wall"] + eff_basis
        pw_tx = ch["put_wall"] + eff_basis
        mp_tx = ch["max_pain"] + eff_basis

        # 儲存各時點進場後至 13:30 之 1m 陣列 (供微台停損與買方 3x 平半倉精確檢核)
        t5_w = w1m["t5"].astype(str).to_numpy()
        mins_w = np.array([int(t[:2]) * 60 + int(t[3:5]) for t in t5_w], dtype=int)
        hrs_rem_w = np.maximum(0.04, (13 * 60 + 30 - mins_w) / 60.0)

        paths_by_wed[d_wed] = {
            "t5": t5_w,
            "op": w1m["open"].to_numpy(float),
            "hi": w1m["max"].to_numpy(float),
            "lo": w1m["min"].to_numpy(float),
            "hrs_rem": hrs_rem_w,
            "night_post2235_hi": float(n_after_2235["max"].max()) if not n_after_2235.empty else float(w1m["max"].max()),
            "night_post2235_lo": float(n_after_2235["min"].min()) if not n_after_2235.empty else float(w1m["min"].min()),
        }

        rows.append({
            "tue_date": d_prv, "wed_date": d_wed, "is_monthly": int(is_monthly),
            "p5": round(p5, 1), "eff_basis": round(eff_basis, 1),
            "day_sigma_pct": dsig, "tue_iv_mult": ch["tue_iv_mult"], "iv_mult_0845": iv_mult_0845,
            "tue_tx_cl": tue_tx_cl, "px_2235": px_2235, "n_cl_0500": n_cl_0500,
            "op_0845": op_0845, "px_0905": px_0905, "px_0915": px_0915, "px_0930": px_0930, "px_1000": px_1000,
            "vw_0905": vw_0905, "vw_0915": vw_0915, "vw_0930": vw_0930, "vw_1000": vw_1000,
            "rng_0905_p5": (hi_0905 - lo_0905) / p5,
            "rng_0915_p5": (hi_0915 - lo_0915) / p5,
            "rng_0930_p5": (hi_0930 - lo_0930) / p5,
            "rng_1000_p5": (hi_1000 - lo_1000) / p5,
            "pos_0905": (px_0905 - lo_0905) / max(1.0, hi_0905 - lo_0905),
            "pos_0915": (px_0915 - lo_0915) / max(1.0, hi_0915 - lo_0915),
            "pos_0930": (px_0930 - lo_0930) / max(1.0, hi_0930 - lo_0930),
            "pos_1000": (px_1000 - lo_1000) / max(1.0, hi_1000 - lo_1000),
            "cw_tx": cw_tx, "pw_tx": pw_tx, "mp_tx": mp_tx,
            "tx_settle": round(tx_settle, 1), "opt_settle": round(opt_settle, 1),
            # 盤中廣度特徵
            "has_bf": int(has_bf),
            "s15_tsmc_ret": float(bf.get("s15_tsmc_ret", 0.0) or 0.0),
            "s15_tech_bk": float(bf.get("s15_tech_bk", 0.5) if bf.get("s15_tech_bk") is not None else 0.5),
            "s30_tech_ret": float(bf.get("s30_tech_ret", 0.0) or 0.0),
            "s30_core_bk": float(bf.get("s30_core_bk", 0.5) if bf.get("s30_core_bk") is not None else 0.5),
            # ML 滾動特徵
            "f_oi_skew": ch["oi_skew"],
            "f_pc_ratio": ch["near_pc_ratio"],
            "f_foreign_yi": float(f_yi_map.get(d_prv, 0.0)) / 100.0,
            "f_bias20": float(prv_row["bias20"]),
            "f_night2235_ret_p5": (px_2235 - tue_tx_cl) / p5,
            "f_gap0845_p5": (op_0845 - tue_tx_cl) / p5,
            "f_night_rng_p5": n_rng_full / p5,
            "f_ret0905_p5": (px_0905 - op_0845) / p5,
            "f_ret0915_p5": (px_0915 - op_0845) / p5,
            "f_ret0930_p5": (px_0930 - op_0845) / p5,
            "f_ret1000_p5": (px_1000 - op_0845) / p5,
            # Targets from each anchor
            "y_from_2235": (tx_settle - px_2235) / p5,
            "y_from_0845": (tx_settle - op_0845) / p5,
            "y_from_0905": (tx_settle - px_0905) / p5,
            "y_from_0915": (tx_settle - px_0915) / p5,
            "y_from_0930": (tx_settle - px_0930) / p5,
            "y_from_1000": (tx_settle - px_1000) / p5,
        })

    return pd.DataFrame(rows).sort_values("wed_date").reset_index(drop=True), paths_by_wed, quotes_by_wed


def add_walk_forward_ml_predictions(ds):
    """為 6 個時點分別執行零偷看 Walk-Forward 滾動預測"""
    n = len(ds)
    warmup = max(45, min(80, int(n * 0.35)))
    oos = ds.iloc[warmup:].copy().reset_index(drop=True)

    slot_ml_specs = [
        ("2235", "y_from_2235", ["f_night2235_ret_p5", "f_oi_skew", "f_pc_ratio", "f_foreign_yi", "f_bias20"]),
        ("0845", "y_from_0845", ["f_gap0845_p5", "f_night_rng_p5", "f_oi_skew", "f_pc_ratio", "f_foreign_yi", "f_bias20"]),
        ("0905", "y_from_0905", ["f_ret0905_p5", "rng_0905_p5", "pos_0905", "f_gap0845_p5", "f_oi_skew", "f_foreign_yi"]),
        ("0915", "y_from_0915", ["f_ret0915_p5", "rng_0915_p5", "pos_0915", "s15_tsmc_ret", "s15_tech_bk", "f_oi_skew", "f_foreign_yi"]),
        ("0930", "y_from_0930", ["f_ret0930_p5", "rng_0930_p5", "pos_0930", "s30_tech_ret", "s30_core_bk", "f_oi_skew", "f_foreign_yi"]),
        ("1000", "y_from_1000", ["f_ret1000_p5", "rng_1000_p5", "pos_1000", "s30_tech_ret", "f_oi_skew", "f_foreign_yi"]),
    ]

    for tag, y_col, f_cols in slot_ml_specs:
        X = ds[f_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        y = np.clip(ds[y_col].to_numpy(float), -1.8, 1.8)
        preds = np.zeros(n - warmup, dtype=float)
        lin_m, tree_m = None, None
        for i in range(warmup, n):
            if (i == warmup) or ((i - warmup) % 8 == 0):
                lin_m = make_pipeline(StandardScaler(), Ridge(alpha=35.0)).fit(X[:i], y[:i])
                if lgb is not None:
                    tree_m = lgb.LGBMRegressor(
                        objective="huber", alpha=0.8, max_depth=2, num_leaves=4,
                        learning_rate=0.04, n_estimators=55, min_child_samples=max(10, i // 7),
                        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=1,
                    ).fit(X[:i], y[:i])
                else:
                    tree_m = GradientBoostingRegressor(loss="huber", max_depth=2, learning_rate=0.04, n_estimators=55, random_state=42).fit(X[:i], y[:i])
            xi = X[i:i + 1]
            preds[i - warmup] = 0.55 * float(lin_m.predict(xi)[0]) + 0.45 * float(tree_m.predict(xi)[0])
        oos[f"pred_{tag}_p5"] = preds

    return oos, warmup


def run_slot_instrument_comparison(oos, paths_by_wed, quotes_by_wed):
    """
    對每個時點觸發之攻擊訊號，統一以 5,000 元單次風險預算同場比較 5 種買方/期貨工具：
      1. 微價外單買・全抱結算 (0.42 * P5, |Delta| ~ 0.22)
      2. 微價外單買・翻3倍平半倉 (0.42 * P5)
      3. 近價平單買・全抱結算 (0.18 * P5, |Delta| ~ 0.36，損益兩平距離縮短一半！)
      4. 買方垂直價差 Debit Spread (買 0.16*P5 近價平 ＋ 賣 0.58*P5 價外，鎖掉高隱波與時間價值損耗！)
      5. 同風險微台順勢單 (TMF 5,000元停損預算)
    """
    slot_configs = [
        ("1_TUE_2235", "① 週二夜盤 22:35 (含隔夜時間價值)", 6.35, "22:36", NIGHT_BUY_SLIP_PTS),
        ("2_WED_0845", "② 週三 08:45 (期貨開盤・現貨未開)", 4.75, "08:46", DAY_BUY_SLIP_PTS),
        ("3_WED_0905", "③ 週三 09:05 (現貨開5分早鳥動能)", 4.40, "09:06", DAY_BUY_SLIP_PTS),
        ("4_WED_0915", "④ 週三 09:15 (台積+6大電子廣度共振・未透支)", 4.25, "09:16", DAY_BUY_SLIP_PTS),
        ("4B_0915_NOROOM", "④b 週三 09:15 (廣度共振・不限早盤透支對照)", 4.25, "09:16", DAY_BUY_SLIP_PTS),
        ("5_WED_0930", "⑤ 週三 09:30 (電子擴散廣度共振・未透支)", 4.00, "09:31", DAY_BUY_SLIP_PTS),
        ("6_WED_1000", "⑥ 週三 10:00 (現貨1小時穿牆基準組)", 3.50, "10:01", DAY_BUY_SLIP_PTS),
    ]

    n_oos = len(oos)
    results_by_slot = []

    for scode, slabel, eff_hrs, entry_hhmm, slip_pts in slot_configs:
        b_otm_hold, b_otm_3x, b_atm_hold, b_debit, f_tmf = [], [], [], [], []
        dir_hits, total_sigs = 0, 0

        for idx_o, r in oos.iterrows():
            d_wed = str(r["wed_date"])
            p5 = float(r["p5"])
            eff_b = float(r["eff_basis"])
            dsig = float(r["day_sigma_pct"])
            opt_settle = float(r["opt_settle"])
            tx_settle = float(r["tx_settle"])
            cw_tx, pw_tx = float(r["cw_tx"]), float(r["pw_tx"])

            p_info = paths_by_wed.get(d_wed)
            if p_info is None:
                continue
            q_day = quotes_by_wed.get(d_wed, {})

            sig_dir = 0
            anchor_tx = 0.0
            iv_m = float(r["iv_mult_0845"])

            if scode == "1_TUE_2235":
                anchor_tx = float(r["px_2235"])
                iv_m = max(1.12, float(r["tue_iv_mult"]) * 1.05)
                n_ret = float(r["f_night2235_ret_p5"])
                ml_p = float(r["pred_2235_p5"])
                if (n_ret >= 0.16 and ml_p > 0.04) or (ml_p >= 0.14):
                    sig_dir = 1
                elif (n_ret <= -0.16 and ml_p < -0.04) or (ml_p <= -0.14):
                    sig_dir = -1

            elif scode == "2_WED_0845":
                anchor_tx = float(r["op_0845"])
                gap_p5 = float(r["f_gap0845_p5"])
                ml_p = float(r["pred_0845_p5"])
                near_up = anchor_tx >= cw_tx - 0.15 * p5
                near_dn = anchor_tx <= pw_tx + 0.15 * p5
                if (gap_p5 >= 0.18 or near_up) and ml_p > 0.03:
                    sig_dir = 1
                elif (gap_p5 <= -0.18 or near_dn) and ml_p < -0.03:
                    sig_dir = -1

            elif scode == "3_WED_0905":
                anchor_tx = float(r["px_0905"])
                ret05 = float(r["f_ret0905_p5"])
                rng05 = float(r["rng_0905_p5"])
                iv_m = max(1.08, iv_m * 1.02 + max(0.0, abs(ret05) - 0.20) * 0.25)
                if rng05 <= 0.55:
                    if ret05 >= 0.14 and anchor_tx > float(r["vw_0905"]) and float(r["pos_0905"]) >= 0.72:
                        sig_dir = 1
                    elif ret05 <= -0.14 and anchor_tx < float(r["vw_0905"]) and float(r["pos_0905"]) <= 0.28:
                        sig_dir = -1

            elif scode in ("4_WED_0915", "4B_0915_NOROOM"):
                anchor_tx = float(r["px_0915"])
                ret15 = float(r["f_ret0915_p5"])
                rng15 = float(r["rng_0915_p5"])
                iv_m = max(1.08, iv_m * 1.03 + max(0.0, abs(ret15) - 0.20) * 0.28)
                room_ok = (rng15 <= 0.58) if (scode == "4_WED_0915") else True
                if room_ok:
                    if int(r["has_bf"]) == 1:
                        bull_bf = (float(r["s15_tsmc_ret"]) >= 0.0) and (float(r["s15_tech_bk"]) <= 0.36)
                        bear_bf = (float(r["s15_tsmc_ret"]) <= 0.0) and (float(r["s15_tech_bk"]) >= 0.55)
                    else:
                        bull_bf = float(r["pos_0915"]) >= 0.75
                        bear_bf = float(r["pos_0915"]) <= 0.25
                    if bull_bf and ret15 >= 0.12 and anchor_tx > float(r["vw_0915"]):
                        sig_dir = 1
                    elif bear_bf and ret15 <= -0.12 and anchor_tx < float(r["vw_0915"]):
                        sig_dir = -1

            elif scode == "5_WED_0930":
                anchor_tx = float(r["px_0930"])
                ret30 = float(r["f_ret0930_p5"])
                rng30 = float(r["rng_0930_p5"])
                iv_m = max(1.08, iv_m * 1.04 + max(0.0, abs(ret30) - 0.20) * 0.30)
                if rng30 <= 0.65:
                    if int(r["has_bf"]) == 1:
                        bull_bf = (float(r["s30_tech_ret"]) >= 0.25) and (float(r["s30_core_bk"]) <= 0.30)
                        bear_bf = (float(r["s30_tech_ret"]) <= -0.20) and (float(r["s30_core_bk"]) >= 0.55)
                    else:
                        bull_bf = float(r["pos_0930"]) >= 0.75
                        bear_bf = float(r["pos_0930"]) <= 0.25
                    if bull_bf and ret30 >= 0.15 and anchor_tx > float(r["vw_0930"]):
                        sig_dir = 1
                    elif bear_bf and ret30 <= -0.15 and anchor_tx < float(r["vw_0930"]):
                        sig_dir = -1

            elif scode == "6_WED_1000":
                anchor_tx = float(r["px_1000"])
                ret60 = float(r["f_ret1000_p5"])
                iv_m = max(1.08, iv_m * 1.04 + max(0.0, abs(ret60) - 0.20) * 0.35)
                w_br = max(0.0, (anchor_tx - cw_tx) / p5) - max(0.0, (pw_tx - anchor_tx) / p5)
                ml_p = float(r["pred_1000_p5"])
                if ret60 >= 0.22 and anchor_tx > float(r["vw_1000"]) and w_br >= 0.05 and ml_p > 0.03:
                    sig_dir = 1
                elif ret60 <= -0.22 and anchor_tx < float(r["vw_1000"]) and w_br <= -0.05 and ml_p < -0.03:
                    sig_dir = -1

            if sig_dir == 0:
                continue

            total_sigs += 1
            if sig_dir * (tx_settle - anchor_tx) > 0:
                dir_hits += 1

            is_call = (sig_dir == 1)
            cp_c = "C" if is_call else "P"
            spot_anchor = anchor_tx - eff_b
            step_k = calc_strike_step(spot_anchor)

            # 擷取進場時點後之日盤 1m 路徑
            if scode == "1_TUE_2235":
                post_mask = p_info["t5"] >= "08:45"
                en_fut_p = anchor_tx
            else:
                post_mask = p_info["t5"] >= entry_hhmm
                en_fut_p = float(p_info["op"][post_mask][0]) if np.any(post_mask) else anchor_tx

            hi_post = p_info["hi"][post_mask]
            lo_post = p_info["lo"][post_mask]
            hrs_post = p_info["hrs_rem"][post_mask]

            # --- 工具 1 & 2: 微價外 (0.42 * P5, |Delta| ~ 0.22) 全抱 vs 翻3倍平半倉 ---
            k_otm = round_to_strike(spot_anchor + 0.42 * p5, step_k, "ceil") if is_call else round_to_strike(spot_anchor - 0.42 * p5, step_k, "floor")
            q_otm = q_day.get((cp_c, k_otm))
            if scode == "2_WED_0845" and q_otm and q_otm["open"] > 0:
                fair_otm = float(q_otm["open"])
            else:
                fair_otm = bs_0dte_dayclock_price(spot_anchor, k_otm, eff_hrs, dsig, iv_mult=iv_m, use_smile=True, is_call=is_call)
                if scode != "1_TUE_2235" and q_otm and q_otm["low"] > 0:
                    fair_otm = max(fair_otm, float(q_otm["low"]) + 0.5)
            cost_otm = max(4.5, fair_otm + slip_pts)
            lots_otm = 1 if (cost_otm * 50.0 > BUDGET_NTD) else max(1, min(BUYER_MAX_LOTS, int(BUDGET_NTD // (cost_otm * 50.0))))
            pay_otm = max(0.0, (opt_settle - k_otm) if is_call else (k_otm - opt_settle))

            b_otm_hold.append({"oos_idx": idx_o, "net_ntd": round((pay_otm - cost_otm) * 50.0 * lots_otm), "mult": round(pay_otm / cost_otm, 2)})

            hit_3x = False
            if len(hi_post) > 5:
                ext_spot = (hi_post - eff_b) if is_call else (lo_post - eff_b)
                max_intr = float(np.max(ext_spot - k_otm)) if is_call else float(np.max(k_otm - ext_spot))
                if max_intr >= 1.9 * cost_otm:
                    for sp_m, hm in zip(ext_spot[::3], hrs_post[::3]):
                        if hm <= 0.40:
                            break
                        vm = bs_0dte_dayclock_price(float(sp_m), k_otm, float(hm), dsig, iv_mult=iv_m, use_smile=True, is_call=is_call)
                        if q_otm and q_otm["high"] > 0:
                            vm = min(vm, float(q_otm["high"]))
                        if vm >= 3.0 * cost_otm:
                            hit_3x = True
                            break
            ex_3x = (0.5 * (3.0 * cost_otm - 1.0) + 0.5 * pay_otm) if hit_3x else pay_otm
            b_otm_3x.append({"oos_idx": idx_o, "net_ntd": round((ex_3x - cost_otm) * 50.0 * lots_otm), "mult": round(ex_3x / cost_otm, 2)})

            # --- 工具 3: 近價平 (0.16 * P5, |Delta| ~ 0.38) 全抱結算 ---
            k_atm = round_to_strike(spot_anchor + 0.16 * p5, step_k, "ceil") if is_call else round_to_strike(spot_anchor - 0.16 * p5, step_k, "floor")
            q_atm = q_day.get((cp_c, k_atm))
            if scode == "2_WED_0845" and q_atm and q_atm["open"] > 0:
                fair_atm = float(q_atm["open"])
            else:
                fair_atm = bs_0dte_dayclock_price(spot_anchor, k_atm, eff_hrs, dsig, iv_mult=iv_m, use_smile=True, is_call=is_call)
                if scode != "1_TUE_2235" and q_atm and q_atm["low"] > 0:
                    fair_atm = max(fair_atm, float(q_atm["low"]) + 0.5)
            cost_atm = max(6.0, fair_atm + slip_pts)
            lots_atm = 1 if (cost_atm * 50.0 > BUDGET_NTD) else max(1, min(BUYER_MAX_LOTS, int(BUDGET_NTD // (cost_atm * 50.0))))
            pay_atm = max(0.0, (opt_settle - k_atm) if is_call else (k_atm - opt_settle))
            b_atm_hold.append({"oos_idx": idx_o, "net_ntd": round((pay_atm - cost_atm) * 50.0 * lots_atm), "mult": round(pay_atm / cost_atm, 2)})

            # --- 工具 4: 買方垂直價差 Debit Spread (買 k_atm + 賣 k_cap 0.60*P5，對沖高 IV 與 Theta！) ---
            k_cap = round_to_strike(spot_anchor + 0.60 * p5, step_k, "ceil") if is_call else round_to_strike(spot_anchor - 0.60 * p5, step_k, "floor")
            if abs(k_cap - k_atm) < 2 * step_k:
                k_cap = k_atm + (2 * step_k if is_call else -2 * step_k)
            short_leg = bs_0dte_dayclock_price(spot_anchor, k_cap, eff_hrs, dsig, iv_mult=iv_m * 0.97, use_smile=True, is_call=is_call)
            cost_deb = max(8.0, (fair_atm - short_leg) + DEBIT_SPREAD_SLIP_PTS)
            lots_deb = 1 if (cost_deb * 50.0 > BUDGET_NTD) else max(1, min(BUYER_MAX_LOTS, int(BUDGET_NTD // (cost_deb * 50.0))))
            pay_deb = max(0.0, (opt_settle - k_atm) if is_call else (k_atm - opt_settle)) - max(0.0, (opt_settle - k_cap) if is_call else (k_cap - opt_settle))
            b_debit.append({"oos_idx": idx_o, "net_ntd": round((pay_deb - cost_deb) * 50.0 * lots_deb), "mult": round(pay_deb / cost_deb, 2)})

            # --- 工具 5: 同風險 (5,000元) 微台順勢單 (0.38*P5 初損 + 1.15R 移保本抱至結算) ---
            sl_pts = round(float(np.clip(0.38 * p5, 65.0, 500.0)), 0)
            lots_f = max(1, min(MAX_TMF_LOTS, int(BUDGET_NTD // (sl_pts * TMF_POINT_VALUE))))
            cur_sl, best_p, raw_f = sl_pts, 0.0, None
            if scode == "1_TUE_2235":
                # 需先承受隔夜極值洗盤考驗
                worst_n = (p_info["night_post2235_lo"] - en_fut_p) if is_call else (en_fut_p - p_info["night_post2235_hi"])
                if worst_n <= -cur_sl:
                    raw_f = -cur_sl
            if raw_f is None:
                for hb, lb in zip(hi_post, lo_post):
                    worst = (lb - en_fut_p) if is_call else (en_fut_p - hb)
                    peak = (hb - en_fut_p) if is_call else (en_fut_p - lb)
                    if worst <= -cur_sl:
                        raw_f = -cur_sl
                        break
                    if peak > best_p:
                        best_p = peak
                    if best_p >= 1.15 * sl_pts:
                        cur_sl = min(cur_sl, -10.0)
            if raw_f is None:
                raw_f = sig_dir * (tx_settle - en_fut_p)
            net_f = round((raw_f - FUT_COST_PTS) * TMF_POINT_VALUE * lots_f)
            f_tmf.append({"oos_idx": idx_o, "net_ntd": net_f, "mult": round(max(0.0, 1.0 + net_f / max(1.0, sl_pts * 10.0 * lots_f)), 2)})

        def _st(trs):
            if not trs:
                return {"trades": 0, "wr": 0.0, "pf": 0.0, "sharpe": 0.0, "ntd": 0, "max_mult": 0.0, "mdd_pct": 0.0}
            arr = np.array([t["net_ntd"] for t in trs], float)
            w, l = arr[arr > 0], arr[arr < 0]
            pf = round(float(np.sum(w)) / float(np.abs(np.sum(l))), 2) if (len(l) and np.abs(np.sum(l)) > 0) else (99.0 if len(w) else 0.0)
            s_w = np.zeros(n_oos, float)
            for t in trs:
                s_w[int(t["oos_idx"])] += float(t["net_ntd"])
            nav = ACCOUNT_EQUITY + np.cumsum(s_w)
            pk = np.maximum.accumulate(np.maximum(nav, ACCOUNT_EQUITY))
            dd_pct = round(float(np.min((nav - pk) / pk) * 100.0), 2)
            sd = float(np.std(s_w / ACCOUNT_EQUITY, ddof=1)) if n_oos > 2 else 0.0
            sh = round(float(np.mean(s_w / ACCOUNT_EQUITY) / sd * math.sqrt(50.0)), 2) if sd > 1e-9 else 0.0
            mx = round(max(float(t["mult"]) for t in trs), 1)
            return {"trades": len(trs), "wr": round(len(w) / len(trs) * 100.0, 1), "pf": pf, "sharpe": sh, "ntd": int(round(float(np.sum(arr)))), "max_mult": mx, "mdd_pct": dd_pct}

        results_by_slot.append({
            "slot_code": scode,
            "slot_label": slabel,
            "signals": total_sigs,
            "raw_dir_acc_pct": round(dir_hits / max(1, total_sigs) * 100.0, 1),
            "otm_hold": _st(b_otm_hold),
            "otm_3x_half": _st(b_otm_3x),
            "near_atm_hold": _st(b_atm_hold),
            "debit_spread": _st(b_debit),
            "tmf_futures": _st(f_tmf),
        })

    return results_by_slot


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")

    print(f"🚀 啟動【週三選擇權買方 5 大時點（週二夜盤 vs 08:45 vs 09:05 vs 09:15 vs 09:30 vs 10:00）去水分全對決】...")
    ds, paths_by_wed, quotes_by_wed = build_wednesday_multislot_dataset(start_5y)
    oos, warmup = add_walk_forward_ml_predictions(ds)
    slot_res = run_slot_instrument_comparison(oos, paths_by_wed, quotes_by_wed)

    os.makedirs("data", exist_ok=True)
    payload = {
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "oos_period": f"{oos['wed_date'].iloc[0]} ~ {oos['wed_date'].iloc[-1]}",
        "oos_wednesdays": int(len(oos)),
        "breadth_covered_wednesdays": int(oos["has_bf"].sum()),
        "slot_comparisons": slot_res,
    }
    with open(OUT_EXP_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    # 找出所有時點×所有選擇權買方結構中之最佳組合 vs 所有時點微台最佳組合
    best_opt = None
    best_fut = None
    for sr in slot_res:
        for k_inst, inst_name in [
            ("otm_hold", "微價外單買全抱"),
            ("otm_3x_half", "微價外翻3倍平半"),
            ("near_atm_hold", "近價平單買全抱"),
            ("debit_spread", "買方垂直價差(Debit)"),
        ]:
            st = sr[k_inst]
            if st["trades"] >= 8 and (best_opt is None or st["ntd"] > best_opt["ntd"]):
                best_opt = {"slot": sr["slot_label"], "inst": inst_name, **st}
        ft = sr["tmf_futures"]
        if ft["trades"] >= 8 and (best_fut is None or ft["ntd"] > best_fut["ntd"]):
            best_fut = {"slot": sr["slot_label"], **ft}

    tg_lines = [
        "⏱️ <b>【週三買方 5 大時點全對決（夜盤 / 08:45 / 09:05 / 09:15 / 09:30 / 10:00）】</b>",
        f"👉 <b>選擇權買方全場最佳：{best_opt['slot']} × {best_opt['inst']} ➔ 淨利 {best_opt['ntd']:+,}元（{best_opt['trades']}筆｜勝率 {best_opt['wr']}%｜PF {best_opt['pf']}｜最高 {best_opt['max_mult']}x）</b>" if best_opt else "👉 無達標買方",
        f"👉 <b>同風險(5,000元)微台最佳：{best_fut['slot']} ➔ 淨利 {best_fut['ntd']:+,}元（{best_fut['trades']}筆｜勝率 {best_fut['wr']}%｜PF {best_fut['pf']}）</b>" if best_fut else "",
        f"🗓️ 樣本外：<code>{payload['oos_period']}</code>（{len(oos)} 個週三｜盤中廣度覆蓋 {payload['breadth_covered_wednesdays']} 週｜v3.1 日盤 4.75h 真實時鐘）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    for sr in slot_res:
        o_otm = sr["otm_hold"]
        o_atm = sr["near_atm_hold"]
        o_deb = sr["debit_spread"]
        f_t = sr["tmf_futures"]
        tg_lines.append(
            f"📍 <b>{sr['slot_label']}</b>（觸發 {sr['signals']}次｜純方向準確率 <b>{sr['raw_dir_acc_pct']}%</b>）\n"
            f"  ├ 微價外單買(Δ≈0.22)：<b>{o_otm['ntd']:+,}元</b> (PF {o_otm['pf']} / 勝{o_otm['wr']}% / 最高{o_otm['max_mult']}x)｜翻3倍平半：<b>{sr['otm_3x_half']['ntd']:+,}元</b> (PF {sr['otm_3x_half']['pf']})\n"
            f"  ├ 近價平單買(Δ≈0.38)：<b>{o_atm['ntd']:+,}元</b> (PF {o_atm['pf']} / 勝{o_atm['wr']}%)｜買方價差(Debit)：<b>{o_deb['ntd']:+,}元</b> (PF {o_deb['pf']} / 勝{o_deb['wr']}%)\n"
            f"  └ ⚖️同風險微台順勢：<b>{f_t['ntd']:+,}元</b> (PF <b>{f_t['pf']}</b> / 勝<b>{f_t['wr']}%</b>)"
        )

    msg = "\n".join([x for x in tg_lines if x])
    print(msg)
    send_tg(msg)

    md = [
        "# ⏱️ 週三 0DTE 選擇權買方 5 大進場時點 × 5 種部位結構去水分全對決",
        f"- **樣本外盲測區間**：`{payload['oos_period']}`（共 `{len(oos)}` 個週三｜統一單次風險預算 `5,000 元`｜日盤 `4.75h` 變異數時鐘＋價外微笑＋實盤滑價｜耗時 `{time.time()-t0:.1f}s`）\n",
        "## 各時點 × 各工具總淨利與獲利因子 (PF) 橫向對決表",
        "| 決策進場時點 | 觸發次數 | 方向準確率 | 微價外單買 (Δ≈0.22) | 微價外 (翻3倍平半) | 近價平單買 (Δ≈0.38) | 買方垂直價差 (Debit) | 同風險微台 (TMF) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sr in slot_res:
        md.append(
            f"| **{sr['slot_label']}** | {sr['signals']} | **{sr['raw_dir_acc_pct']}%** | "
            f"{sr['otm_hold']['ntd']:+,} (PF {sr['otm_hold']['pf']}) | "
            f"{sr['otm_3x_half']['ntd']:+,} (PF {sr['otm_3x_half']['pf']}) | "
            f"{sr['near_atm_hold']['ntd']:+,} (PF {sr['near_atm_hold']['pf']}) | "
            f"**{sr['debit_spread']['ntd']:+,} (PF {sr['debit_spread']['pf']})** | "
            f"**{sr['tmf_futures']['ntd']:+,} (PF {sr['tmf_futures']['pf']})** |"
        )
    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
