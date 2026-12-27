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
    import telegram_notify as tgn
except Exception:
    tgn = None

try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

VERSION_TAG = "v3.2"
TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
TXO_RAW_PATH = "data/txo_daily_raw_5y.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
WED_CHAIN_CACHE_PATH = "data/txo_wed_chain_cache.parquet"
LIVE_STATE_PATH = "data/wed_settlement_live_state.json"
OUT_REPORT_JSON = "data/wednesday_settlement_ml_v3_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TAIFEX_MIS_OPT_URL = "https://mis.taifex.com.tw/futures/api/getQuoteListOption"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
TXO_POINT_VALUE = 50.0
MAX_TMF_LOTS = 15
MAX_SPREAD_SETS = 6

# 摩擦成本參數（微台單趟 6 點；買賣方垂直價差兩腳與鐵兀鷹四腳雙邊滑價手續費）
FUT_COST_PTS = 6.0
BUY_SINGLE_SLIP_PTS = 2.0
DEBIT_2LEG_SLIP_PTS = 2.6
CREDIT_2LEG_COST_PTS = 1.8
IC_4LEG_COST_PTS = 3.2

# v3.2 黃金三態單筆風險預算
ATTACK_BUDGET_PCT = 0.0050    # 狀態 A (10:00 穿牆攻擊)：0.50% = 5,000 元 (微台硬停損預算 / 買方垂直價差最大權利金支出)
SELLER_BUDGET_PCT = 0.0060    # 狀態 B (10:00 純週選安全側收租)：0.60% = 6,000 元 (200 點保護翅鎖死上限風險)

# 臺灣證券交易所官方休市與春節封關無交易日（2026年底 ～ 2027全年）
TWSE_NON_TRADING_DATES = {
    "2026-12-25",
    "2027-01-01",
    "2027-02-02", "2027-02-03", "2027-02-04", "2027-02-05",
    "2027-02-08", "2027-02-09", "2027-02-10",
    "2027-03-01",
    "2027-04-05", "2027-04-06",
    "2027-04-30",
    "2027-06-09",
    "2027-09-15", "2027-09-28",
    "2027-10-11", "2027-10-25",
    "2027-12-24", "2027-12-31",
}


def is_twse_trading_day(d_str):
    s = str(d_str or "").strip()[:10]
    try:
        dt = datetime.strptime(s, "%Y-%m-%d")
        return (dt.weekday() < 5) and (s not in TWSE_NON_TRADING_DATES)
    except Exception:
        return True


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


# ==============================================================================
# 日盤 4.75 小時真實變異數時鐘 (Day-Session Variance Clock) ＋ OTM 微笑偏度定價核心
# ==============================================================================
def park5_to_day_sigma_pct(spot, p5_pts):
    return max(0.0035, (float(p5_pts) / max(float(spot), 1000.0)) / 1.58)


def bs_0dte_greeks(spot, strike, hours_left, day_sigma_pct, iv_mult=1.12, use_smile=True, is_call=True):
    S = max(1000.0, float(spot))
    K = max(1000.0, float(strike))
    H = max(0.04, float(hours_left))
    dsig = max(0.0025, float(day_sigma_pct))

    var_frac = min(1.08, (H / 4.75) ** 0.88)
    base_std_rem = S * dsig * math.sqrt(var_frac)

    otm_z = abs(K - S) / max(30.0, S * dsig)
    if use_smile:
        skew_slope = 0.15 if (not is_call) else 0.10
        smile = 1.0 + skew_slope * min(2.2, otm_z)
    else:
        smile = 1.0

    eff_std = max(8.0, base_std_rem * float(iv_mult) * smile)
    sig_T = max(0.0005, eff_std / S)

    d1 = math.log(S / K) / sig_T + 0.5 * sig_T
    d2 = d1 - sig_T

    if is_call:
        px = S * norm.cdf(d1) - K * norm.cdf(d2)
        delta = float(norm.cdf(d1))
    else:
        px = K * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = float(norm.cdf(d1) - 1.0)

    px = max(0.5, float(px))
    gamma_100 = float((norm.pdf(d1) / max(1.0, S * sig_T)) * 100.0)

    if H > 0.35:
        vf2 = min(1.08, (max(0.03, H - 1.0) / 4.75) ** 0.88)
        sig_T2 = max(0.0004, (S * dsig * math.sqrt(vf2) * float(iv_mult) * smile) / S)
        d1_2 = math.log(S / K) / sig_T2 + 0.5 * sig_T2
        d2_2 = d1_2 - sig_T2
        px2 = (S * norm.cdf(d1_2) - K * norm.cdf(d2_2)) if is_call else (K * norm.cdf(-d2_2) - S * norm.cdf(-d1_2))
        theta_1h = -max(0.0, float(px - max(0.3, px2)))
    else:
        theta_1h = -float(px - max(0.0, (S - K) if is_call else (K - S)))

    ann_hv_pct = round(dsig * math.sqrt(252.0) * 100.0, 1)
    ann_iv_pct = round(dsig * float(iv_mult) * smile * math.sqrt(252.0) * 100.0, 1)

    return {
        "price": round(px, 1),
        "delta": round(delta, 2),
        "gamma_100": round(gamma_100, 3),
        "theta_1h": round(theta_1h, 1),
        "std_rem_pts": round(eff_std, 0),
        "ann_hv_pct": ann_hv_pct,
        "ann_iv_pct": ann_iv_pct,
    }


def bs_0dte_price(spot, strike, p5_pts, hours_left=3.5, is_call=True, iv_mult=1.10, use_smile=True):
    dsig = park5_to_day_sigma_pct(spot, p5_pts)
    return bs_0dte_greeks(spot, strike, hours_left, dsig, iv_mult=iv_mult, use_smile=use_smile, is_call=is_call)["price"]


def invert_0dte_iv_mult(mkt_price, spot, strike, hours_left, day_sigma_pct, is_call=True):
    intrinsic = max(0.0, (spot - strike) if is_call else (strike - spot))
    target = float(mkt_price)
    if target <= intrinsic + 0.6:
        return 0.65
    lo_m, hi_m = 0.45, 3.20
    for _ in range(24):
        mid = 0.5 * (lo_m + hi_m)
        est = bs_0dte_greeks(spot, strike, hours_left, day_sigma_pct, iv_mult=mid, use_smile=False, is_call=is_call)["price"]
        if est > target:
            hi_m = mid
        else:
            lo_m = mid
    return round(0.5 * (lo_m + hi_m), 3)


def fetch_taifex_live_txo_quotes():
    """盤中嘗試從期交所 MIS 取得當週到期 TXO 即時買賣報價 {(cp, strike): {'mid', 'ask', 'bid', 'last'}}"""
    out = {}
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/124.0.0.0",
        "Content-Type": "application/json;charset=UTF-8",
        "Referer": "https://mis.taifex.com.tw/futures/RegularSession/EquityIndices/Options/",
    }
    for mkt_type in ("0", "1"):
        try:
            r = requests.post(
                TAIFEX_MIS_OPT_URL,
                json={"MarketType": mkt_type, "SymbolType": "O", "KindID": "1", "CID": "TXO"},
                headers=headers,
                timeout=4,
            )
            if r.status_code != 200:
                continue
            q_list = (r.json().get("RtData") or {}).get("QuoteList") or []
            for it in q_list:
                sym = str(it.get("SymbolID") or "").strip().upper()
                disp = str(it.get("DispCName") or "").strip()
                k_val = sfloat(it.get("StrikePrice"), 0.0)
                if k_val <= 5000:
                    m_k = re.search(r"(\d{5})", sym)
                    if m_k:
                        k_val = float(m_k.group(1))
                if k_val <= 5000:
                    continue
                cp_c = "C" if ("買權" in disp or it.get("CP") == "C") else ("P" if ("賣權" in disp or it.get("CP") == "P") else "")
                if not cp_c:
                    continue
                ask_p = sfloat(it.get("CSellPrice1"), 0.0)
                bid_p = sfloat(it.get("CBuyPrice1"), 0.0)
                last_p = sfloat(it.get("CLastPrice"), 0.0)
                mid_p = round(0.5 * (ask_p + bid_p), 1) if (ask_p > 0 and bid_p > 0) else (ask_p or last_p or bid_p)
                if mid_p > 0 and (cp_c, k_val) not in out:
                    out[(cp_c, k_val)] = {"mid": mid_p, "ask": ask_p or mid_p, "bid": bid_p or mid_p, "last": last_p}
            if out:
                break
        except Exception:
            continue
    return out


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
            print(f"📥 從 FinMind 補齊週二/週三 TXO 完整開高低收報價 ({len(missing_dates)} 天)...")
            frames.append(probe_df)

            def _fetch_one(d_str):
                return normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=d_str, end_date=d_str))

            with ThreadPoolExecutor(max_workers=14) as ex:
                for fut in as_completed([ex.submit(_fetch_one, d) for d in missing_dates[:-1]]):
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
    """過濾遠價外殭屍倉，僅於近端實戰 Gamma 帶 (±max(1.45*P5, 3.2%)) 鎖定有效雙牆與近端 Max Pain"""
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
    if sub_all.empty:
        return None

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
    cand_ks = np.sort(near_sub["strike"].unique())
    c_arr = mp_band[mp_band["cp"] == "C"][["strike", "oi"]].to_numpy(float)
    p_arr = mp_band[mp_band["cp"] == "P"][["strike", "oi"]].to_numpy(float)
    best_k, min_pay = round_to_strike(spot_ref, step_k, "nearest"), 1e18
    for kc in cand_ks:
        cpay = float(np.sum(c_arr[:, 1] * np.maximum(0.0, kc - c_arr[:, 0]))) if len(c_arr) else 0.0
        ppay = float(np.sum(p_arr[:, 1] * np.maximum(0.0, p_arr[:, 0] - kc))) if len(p_arr) else 0.0
        if (cpay + ppay) < min_pay:
            min_pay = cpay + ppay
            best_k = float(kc)

    tot_c = float(near_sub[near_sub["cp"] == "C"]["oi"].sum())
    tot_p = float(near_sub[near_sub["cp"] == "P"]["oi"].sum())
    near_pc_ratio = tot_p / max(1.0, tot_c)
    c_top_oi = float(calls.iloc[0]["oi"]) if not calls.empty else 0.0
    p_top_oi = float(puts.iloc[0]["oi"]) if not puts.empty else 0.0
    wall_conc = 0.5 * (c_top_oi / max(1.0, tot_c) + p_top_oi / max(1.0, tot_p))
    oi_skew = (tot_p - tot_c) / max(1.0, tot_p + tot_c)

    tue_iv_mult = None
    tue_atm = near_sub[(near_sub["close"] >= 10.0) & (near_sub["strike"] >= spot_ref - 0.45 * p5_ref) & (near_sub["strike"] <= spot_ref + 0.45 * p5_ref)]
    if not tue_atm.empty:
        dsig_tue = park5_to_day_sigma_pct(spot_ref, p5_ref)
        t_mults = [
            invert_0dte_iv_mult(float(r["close"]), spot_ref, float(r["strike"]), hours_left=5.8, day_sigma_pct=dsig_tue, is_call=(str(r["cp"]) == "C"))
            for _, r in tue_atm.head(6).iterrows()
        ]
        t_mults = [m for m in t_mults if 0.55 <= m <= 2.60]
        if t_mults:
            tue_iv_mult = round(float(np.median(t_mults)), 3)

    return {
        "exp_contract": exp_contract,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "max_pain": best_k,
        "near_pc_ratio": round(near_pc_ratio, 3),
        "oi_skew": round(oi_skew, 3),
        "wall_conc": round(wall_conc, 4),
        "tue_iv_mult": tue_iv_mult,
    }


def estimate_wed_market_iv_mult(wed_chain_df, exp_contract, spot_0845, p5_pts, fallback_tue_mult=None, vix_chg=0.0):
    dsig = park5_to_day_sigma_pct(spot_0845, p5_pts)
    if wed_chain_df is not None and not wed_chain_df.empty:
        sub = wed_chain_df[
            (wed_chain_df["contract_date"] == exp_contract)
            & (wed_chain_df["open"] >= 8.0)
            & (wed_chain_df["strike"] >= spot_0845 - 0.65 * p5_pts)
            & (wed_chain_df["strike"] <= spot_0845 + 0.65 * p5_pts)
        ]
        if not sub.empty:
            mults = [
                invert_0dte_iv_mult(float(r["open"]), spot_0845, float(r["strike"]), 4.75, dsig, is_call=(str(r["cp"]) == "C"))
                for _, r in sub.iterrows()
            ]
            mults = [m for m in mults if 0.60 <= m <= 2.60]
            if mults:
                return round(float(np.median(mults)), 3), True

    base_m = fallback_tue_mult if (fallback_tue_mult is not None) else 1.15
    adj_m = float(np.clip(base_m + max(-0.15, min(0.35, float(vix_chg) * 0.08)), 0.80, 2.20))
    return round(adj_m, 3), False


def build_progressive_4stage_dataset(start_date, m1_override=None, spot_override=None, inst_override=None, chain_override=None):
    if m1_override is not None:
        m1 = m1_override.copy()
    else:
        if not os.path.exists(TX_1M_PATH) and dal is not None:
            for fn_name in ("ensure_tx_1m_cache", "load_or_update_tx_1m"):
                fn = getattr(dal, fn_name, None)
                if callable(fn):
                    try:
                        fn()
                        if os.path.exists(TX_1M_PATH):
                            break
                    except Exception:
                        pass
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

    vix_chg_map = {}
    if os.path.exists(TXO_FEAT_PATH):
        try:
            tf = pd.read_parquet(TXO_FEAT_PATH)
            tf["date"] = tf["date"].astype(str).str.slice(0, 10)
            if "txo_vix_chg" in tf.columns:
                vix_chg_map = tf.drop_duplicates("date").set_index("date")["txo_vix_chg"].fillna(0.0).to_dict()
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
    wed_1m_after10 = {}
    wed_opt_quotes = {}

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

        s_1000 = w1m[w1m["t5"] <= "10:00"]
        s_1100 = w1m[w1m["t5"] <= "11:00"]
        s_settle = w1m[(w1m["t5"] >= "13:00") & (w1m["t5"] <= "13:30")]
        after_1001 = w1m[w1m["t5"] >= "10:01"]
        if len(s_1000) < 20 or len(s_1100) < 40 or len(s_settle) < 10 or len(after_1001) < 30:
            continue

        op_0845 = float(w1m.iloc[0]["open"])
        tx_settle = float(s_settle["close"].mean())
        tx_cl_1330 = float(s_settle.iloc[-1]["close"])
        wed_spot_cl = float(spot_map.get(d_wed) or (tx_cl_1330 - eff_basis))
        opt_settle = wed_spot_cl + (tx_settle - tx_cl_1330)

        px_1000 = float(s_1000.iloc[-1]["close"])
        hi_1000, lo_1000 = float(s_1000["max"].max()), float(s_1000["min"].min())
        vwap_1000 = float(((s_1000["max"] + s_1000["min"] + s_1000["close"]) / 3.0).mean())

        px_1100 = float(s_1100.iloc[-1]["close"])
        hi_1100, lo_1100 = float(s_1100["max"].max()), float(s_1100["min"].min())
        vwap_1100 = float(((s_1100["max"] + s_1100["min"] + s_1100["close"]) / 3.0).mean())

        if is_cal_ts:
            g_prv = m1_by_date.get(d_prv, pd.DataFrame())
            aft = g_prv[g_prv["t5"] >= "15:00"] if not g_prv.empty else pd.DataFrame()
            morn_list = []
            dt_it = datetime.strptime(d_prv, "%Y-%m-%d") + timedelta(days=1)
            dt_end = datetime.strptime(d_wed, "%Y-%m-%d")
            while dt_it <= dt_end:
                gm = m1_by_date.get(dt_it.strftime("%Y-%m-%d"))
                if gm is not None:
                    morn_list.append(gm[gm["t5"] <= "05:00"])
                dt_it += timedelta(days=1)
            n1m = pd.concat([aft] + morn_list, ignore_index=True) if (not aft.empty or morn_list) else pd.DataFrame()
        else:
            n1m = pd.concat([g_wed[g_wed["t5"] >= "15:00"], g_wed[g_wed["t5"] <= "05:00"]], ignore_index=True)

        n_rng = float(n1m["max"].max() - n1m["min"].min()) if len(n1m) >= 15 else 0.25 * p5

        ch = extract_near_atm_gamma_walls(chain_by_date.get(d_prv), tue_spot_cl, p5)
        has_chain = int(ch is not None)
        step_k = calc_strike_step(tue_spot_cl)
        if ch is None:
            ch = {
                "exp_contract": "PROXY",
                "call_wall": round_to_strike(tue_spot_cl + 0.80 * p5, step_k, "ceil"),
                "put_wall": round_to_strike(tue_spot_cl - 0.80 * p5, step_k, "floor"),
                "max_pain": round_to_strike(tue_spot_cl, step_k, "nearest"),
                "near_pc_ratio": 1.0, "oi_skew": 0.0, "wall_conc": 0.20, "tue_iv_mult": None,
            }

        w_day_chain = chain_by_date.get(d_wed)
        iv_mult_0845, has_real_ohlc = estimate_wed_market_iv_mult(
            w_day_chain, ch["exp_contract"], op_0845 - eff_basis, p5,
            fallback_tue_mult=ch.get("tue_iv_mult"), vix_chg=float(vix_chg_map.get(d_prv, 0.0))
        )
        if has_chain and w_day_chain is not None and not w_day_chain.empty:
            w_exp = w_day_chain[w_day_chain["contract_date"] == ch["exp_contract"]]
            if not w_exp.empty:
                wed_opt_quotes[d_wed] = {
                    (str(r["cp"]), float(r["strike"])): {
                        "open": float(r["open"]), "high": float(r["high"]),
                        "low": float(r["low"]), "close": float(r["close"]), "vol": float(r["vol"]),
                    }
                    for _, r in w_exp.iterrows()
                }

        cw_tx = ch["call_wall"] + eff_basis
        pw_tx = ch["put_wall"] + eff_basis
        mp_tx = ch["max_pain"] + eff_basis

        wed_1m_after10[d_wed] = {
            "op_1001": float(after_1001.iloc[0]["open"]),
            "hi_post10": float(after_1001["max"].max()),
            "lo_post10": float(after_1001["min"].min()),
            "op_arr": after_1001["open"].to_numpy(float),
            "hi_arr": after_1001["max"].to_numpy(float),
            "lo_arr": after_1001["min"].to_numpy(float),
        }

        nearest_strike_1100 = round_to_strike(px_1100 - eff_basis, step_k, "nearest") + eff_basis

        rows.append({
            "tue_date": d_prv, "wed_date": d_wed, "is_monthly": int(is_monthly),
            "has_chain": has_chain, "has_real_opt_ohlc": int(has_real_ohlc),
            "exp_contract": ch["exp_contract"],
            "p5": round(p5, 1), "eff_basis": round(eff_basis, 1),
            "iv_mult_0845": iv_mult_0845,
            "day_sigma_pct": park5_to_day_sigma_pct(op_0845 - eff_basis, p5),
            "tue_tx_cl": tue_tx_cl, "op_0845": op_0845, "px_1000": px_1000, "px_1100": px_1100,
            "vwap_1000": round(vwap_1000, 1), "vwap_1100": round(vwap_1100, 1),
            "hi_1000": hi_1000, "lo_1000": lo_1000,
            "call_wall": ch["call_wall"], "put_wall": ch["put_wall"], "max_pain": ch["max_pain"],
            "cw_tx": cw_tx, "pw_tx": pw_tx, "mp_tx": mp_tx,
            "tx_settle": round(tx_settle, 1), "opt_settle": round(opt_settle, 1),

            "s0_mp_dist_p5": (mp_tx - tue_tx_cl) / p5,
            "s0_cw_dist_p5": (cw_tx - tue_tx_cl) / p5,
            "s0_pw_dist_p5": (tue_tx_cl - pw_tx) / p5,
            "s0_oi_skew": ch["oi_skew"],
            "s0_pc_ratio": ch["near_pc_ratio"],
            "s0_foreign_yi": float(f_yi_map.get(d_prv, 0.0)) / 100.0,
            "s0_bias20": float(prv_row["bias20"]),

            "s1_gap_p5": (op_0845 - tue_tx_cl) / p5,
            "s1_night_rng_p5": n_rng / p5,
            "s1_mp_dist_p5": (mp_tx - op_0845) / p5,
            "s1_wall_breach": max(0.0, (op_0845 - cw_tx) / p5) - max(0.0, (pw_tx - op_0845) / p5),

            "s2_morn_ret_p5": (px_1000 - op_0845) / p5,
            "s2_vwap_dev_p5": (px_1000 - vwap_1000) / p5,
            "s2_morn_rng_p5": (hi_1000 - lo_1000) / p5,
            "s2_rng_pos": (px_1000 - lo_1000) / max(1.0, hi_1000 - lo_1000) - 0.5,
            "s2_mp_dist_p5": (mp_tx - px_1000) / p5,
            "s2_wall_breach": max(0.0, (px_1000 - cw_tx) / p5) - max(0.0, (pw_tx - px_1000) / p5),

            "s3_hr10_11_ret_p5": (px_1100 - px_1000) / p5,
            "s3_vwap_dev_p5": (px_1100 - vwap_1100) / p5,
            "s3_day_rng_p5": (hi_1100 - lo_1100) / p5,
            "s3_mp_dist_p5": (mp_tx - px_1100) / p5,
            "s3_strike_pin_p5": (nearest_strike_1100 - px_1100) / p5,
            "s3_wall_breach": max(0.0, (px_1100 - cw_tx) / p5) - max(0.0, (pw_tx - px_1100) / p5),

            "y0_from_tue": (tx_settle - tue_tx_cl) / p5,
            "y1_from_0845": (tx_settle - op_0845) / p5,
            "y2_from_1000": (tx_settle - px_1000) / p5,
            "y3_from_1100": (tx_settle - px_1100) / p5,
        })

    return pd.DataFrame(rows).sort_values("wed_date").reset_index(drop=True), wed_1m_after10, wed_opt_quotes


STAGE_SPECS = [
    ("S0_TUE_EOD",  "週二盤後初估", "tue_tx_cl", "y0_from_tue",  ["s0_mp_dist_p5", "s0_cw_dist_p5", "s0_pw_dist_p5", "s0_oi_skew", "s0_pc_ratio", "s0_foreign_yi", "s0_bias20"]),
    ("S1_WED_0845", "週三08:45開盤", "op_0845",   "y1_from_0845", ["s1_gap_p5", "s1_night_rng_p5", "s1_mp_dist_p5", "s1_wall_breach", "s0_oi_skew", "s0_foreign_yi", "s0_bias20"]),
    ("S2_WED_1000", "週三10:00重估", "px_1000",   "y2_from_1000", ["s2_morn_ret_p5", "s2_vwap_dev_p5", "s2_morn_rng_p5", "s2_rng_pos", "s2_mp_dist_p5", "s2_wall_breach", "s0_oi_skew", "s0_foreign_yi"]),
    ("S3_WED_1100", "週三11:00校準", "px_1100",   "y3_from_1100", ["s3_hr10_11_ret_p5", "s3_vwap_dev_p5", "s3_day_rng_p5", "s3_mp_dist_p5", "s3_strike_pin_p5", "s3_wall_breach", "s2_morn_ret_p5"]),
]


def fit_predict_4stage_walk_forward(ds):
    n = len(ds)
    warmup = max(45, min(80, int(n * 0.35)))
    oos = ds.iloc[warmup:].copy().reset_index(drop=True)
    stage_models_latest = {}

    for st_code, st_lbl, anchor_col, target_col, f_cols in STAGE_SPECS:
        X = ds[f_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
        y = np.clip(ds[target_col].to_numpy(float), -1.8, 1.8)
        preds_p5 = np.zeros(n - warmup, dtype=float)
        resid_stds = np.zeros(n - warmup, dtype=float)

        lin_m, tree_m = None, None
        cur_std_p5 = 0.35
        for i in range(warmup, n):
            if (i == warmup) or ((i - warmup) % 8 == 0):
                X_tr, y_tr = X[:i], y[:i]
                lin_m = make_pipeline(StandardScaler(), Ridge(alpha=35.0)).fit(X_tr, y_tr)
                if lgb is not None:
                    tree_m = lgb.LGBMRegressor(
                        objective="huber", alpha=0.8, max_depth=2, num_leaves=4,
                        learning_rate=0.04, n_estimators=55, min_child_samples=max(10, i // 7),
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=1,
                    ).fit(X_tr, y_tr)
                else:
                    tree_m = GradientBoostingRegressor(
                        loss="huber", alpha=0.8, max_depth=2, learning_rate=0.04,
                        n_estimators=55, min_samples_leaf=max(10, i // 7), subsample=0.8, random_state=42,
                    ).fit(X_tr, y_tr)
                ins_pred = 0.55 * lin_m.predict(X_tr) + 0.45 * tree_m.predict(X_tr)
                cur_std_p5 = float(np.std(y_tr - ins_pred, ddof=1))

            xi = X[i:i + 1]
            preds_p5[i - warmup] = 0.55 * float(lin_m.predict(xi)[0]) + 0.45 * float(tree_m.predict(xi)[0])
            resid_stds[i - warmup] = cur_std_p5

        lin_full = make_pipeline(StandardScaler(), Ridge(alpha=35.0)).fit(X, y)
        if lgb is not None:
            tree_full = lgb.LGBMRegressor(
                objective="huber", alpha=0.8, max_depth=2, num_leaves=4, learning_rate=0.04,
                n_estimators=55, min_child_samples=max(10, n // 7), reg_alpha=2.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=1,
            ).fit(X, y)
        else:
            tree_full = GradientBoostingRegressor(loss="huber", max_depth=2, learning_rate=0.04, n_estimators=55, random_state=42).fit(X, y)
        full_std = float(np.std(y - (0.55 * lin_full.predict(X) + 0.45 * tree_full.predict(X)), ddof=1))
        stage_models_latest[st_code] = (f_cols, lin_full, tree_full, full_std)

        oos[f"{st_code}_pred_p5"] = preds_p5
        oos[f"{st_code}_std_p5"] = resid_stds
        oos[f"{st_code}_pred_tx"] = oos[anchor_col] + preds_p5 * oos["p5"]
        oos[f"{st_code}_pred_opt"] = oos[f"{st_code}_pred_tx"] - oos["eff_basis"]
        oos[f"{st_code}_band_pts"] = resid_stds * oos["p5"]

    return oos, stage_models_latest, warmup


def classify_10am_three_state_regime(morn_ret_p5, vwap_dev_p5, morn_rng_p5, wall_br10, ml_rem_p5, is_monthly):
    """
    v3.2 定案『週三 10:00 黃金三態決策分類器』：
      - STATE_A_WALL_SQUEEZE : 10:00 穿牆倒莊共振 (早盤趨勢顯著 + 站穩/跌破均價線 + 實質突破/跌破近端雙牆 >= 0.05*P5 + ML 預估同向延續)
      - STATE_B_WEEKLY_SELLER: 10:00 未穿牆 + 純週選日 (依早盤強弱自動分流 Bear Call / Bull Put / Iron Condor 安全側收租)
      - STATE_C_MONTHLY_WAIT : 10:00 未穿牆 + 第 3 週三月結算日 (外資期貨轉倉防穿價，雙邊休兵觀望)
    """
    squeeze_long = (morn_ret_p5 >= 0.22 and vwap_dev_p5 >= 0.0) and (wall_br10 >= 0.05) and (ml_rem_p5 > 0.03)
    squeeze_short = (morn_ret_p5 <= -0.22 and vwap_dev_p5 <= 0.0) and (wall_br10 <= -0.05) and (ml_rem_p5 < -0.03)

    if squeeze_long or squeeze_short:
        return "STATE_A_WALL_SQUEEZE", (1 if squeeze_long else -1), ("SQUEEZE_LONG" if squeeze_long else "SQUEEZE_SHORT")

    if bool(is_monthly):
        return "STATE_C_MONTHLY_WAIT", 0, "MONTHLY_STAND_DOWN"

    bear_bias = (morn_ret_p5 <= -0.22 and vwap_dev_p5 <= -0.06) or (wall_br10 <= -0.05)
    bull_bias = (morn_ret_p5 >= 0.22 and vwap_dev_p5 >= 0.06) or (wall_br10 >= 0.05)
    if bear_bias:
        return "STATE_B_WEEKLY_SELLER", -1, "SELLER_BEAR_CALL"
    if bull_bias:
        return "STATE_B_WEEKLY_SELLER", 1, "SELLER_BULL_PUT"
    if morn_rng_p5 <= 0.60:
        return "STATE_B_WEEKLY_SELLER", 0, "SELLER_IRON_CONDOR"
    return "STATE_B_WIDE_CHOP_SKIP", 0, "WIDE_CHOP_SKIP"


def evaluate_v32_golden_three_state_system(oos, wed_1m_after10, wed_opt_quotes):
    """
    完整回測 v3.2 黃金三態決策引擎 (樣本外零偷看 + 日盤 4.75h 真實變異數時鐘 + 5,000次蒙地卡羅隨機置換檢定)：
      1. F10 (狀態 A 首選：10:00 穿牆微台順勢單・5,000元風險預算)
      2. D10 (狀態 A 選擇權鎖風險替代：10:00 穿牆買方垂直價差 Debit Spread 買0.16*P5 + 賣0.60*P5・5,000元預算)
      3. N10_REJECTED (淘汰墓誌銘對照：同訊號單腿裸買微價外 0.42*P5)
      4. S10 (狀態 B 首選：未穿牆純週選安全側賣方價差/鐵兀鷹收租・6,000元風險預算・避開月結算)
      5. HYBRID_MAIN (★ v3.2 主戰雙棲合體：F10 微台穿牆 + S10 純週選賣方)
      6. HYBRID_OPT_ONLY (🛡️ 全選擇權雙棲替代合體：D10 買方垂直價差 + S10 純週選賣方)
    """
    n_oos = len(oos)
    tr_f10, tr_d10, tr_naked_otm, tr_s10 = [], [], [], []
    attack_budget = ACCOUNT_EQUITY * ATTACK_BUDGET_PCT  # 5,000 元
    seller_budget = ACCOUNT_EQUITY * SELLER_BUDGET_PCT  # 6,000 元

    state_counts = {"STATE_A": 0, "STATE_B": 0, "STATE_C": 0}

    for idx_o, r in oos.iterrows():
        d_wed = str(r["wed_date"])
        p5 = float(r["p5"])
        eff_b = float(r["eff_basis"])
        px10_tx = float(r["px_1000"])
        px10_spot = px10_tx - eff_b
        hi10_spot = float(r["hi_1000"]) - eff_b
        lo10_spot = float(r["lo_1000"]) - eff_b
        opt_settle = float(r["opt_settle"])
        tx_settle = float(r["tx_settle"])
        is_monthly = int(r["is_monthly"])

        p_post = wed_1m_after10.get(d_wed)
        if p_post is None:
            continue
        q_day = wed_opt_quotes.get(d_wed, {})
        step_k = calc_strike_step(px10_spot)
        dsig = float(r["day_sigma_pct"])
        base_iv_m = float(r["iv_mult_0845"])

        morn_ret_p5 = float(r["s2_morn_ret_p5"])
        vwap_dev_p5 = float(r["s2_vwap_dev_p5"])
        morn_rng_p5 = float(r["s2_morn_rng_p5"])
        wall_br10 = float(r["s2_wall_breach"])
        ml_rem_p5 = float(r["S2_WED_1000_pred_p5"])

        state_code, d_sign, sub_tactic = classify_10am_three_state_regime(
            morn_ret_p5, vwap_dev_p5, morn_rng_p5, wall_br10, ml_rem_p5, is_monthly
        )

        if state_code == "STATE_A_WALL_SQUEEZE":
            state_counts["STATE_A"] += 1
            is_call = (d_sign == 1)
            cp_c = "C" if is_call else "P"
            surge_add = max(0.0, (abs(morn_ret_p5) - 0.20) * 0.35)
            entry_iv_m = round(max(1.08, base_iv_m * 1.04 + surge_add), 3)

            # 1. F10 微台順勢單 (0.38*P5 硬停損 + 1.15R 移保本鎖利 +10點 抱至 13:30 結算)
            sl_pts = round(float(np.clip(0.38 * p5, 65.0, 500.0)), 0)
            lots_f = max(1, min(MAX_TMF_LOTS, int(attack_budget // (sl_pts * TMF_POINT_VALUE))))
            en_p = p_post["op_1001"]
            cur_sl, best_p, raw_f = sl_pts, 0.0, None
            for hi_b, lo_b in zip(p_post["hi_arr"], p_post["lo_arr"]):
                worst = (lo_b - en_p) if is_call else (en_p - hi_b)
                peak = (hi_b - en_p) if is_call else (en_p - lo_b)
                if worst <= -cur_sl:
                    raw_f = -cur_sl
                    break
                if peak > best_p:
                    best_p = peak
                if best_p >= 1.15 * sl_pts:
                    cur_sl = min(cur_sl, -10.0)
            if raw_f is None:
                raw_f = d_sign * (tx_settle - en_p)
            net_f_ntd = int(round((raw_f - FUT_COST_PTS) * TMF_POINT_VALUE * lots_f))
            tr_f10.append({
                "wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly,
                "tactic": sub_tactic, "net_ntd": net_f_ntd,
                "mult": round(max(0.0, 1.0 + net_f_ntd / max(1.0, sl_pts * 10.0 * lots_f)), 2),
            })

            # 2. D10 選擇權替代卡：買方垂直價差 Debit Spread (買 0.16*P5 近價平 + 賣 0.60*P5 價外，對沖高 IV 與 Theta)
            k_long = round_to_strike(px10_spot + 0.16 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.16 * p5, step_k, "floor")
            k_short = round_to_strike(px10_spot + 0.60 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.60 * p5, step_k, "floor")
            if abs(k_short - k_long) < 2 * step_k:
                k_short = k_long + (2 * step_k if is_call else -2 * step_k)

            fair_long = bs_0dte_greeks(px10_spot, k_long, 3.5, dsig, iv_mult=entry_iv_m, use_smile=True, is_call=is_call)["price"]
            q_l = q_day.get((cp_c, k_long))
            if q_l and q_l.get("low", 0) > 0:
                fair_long = max(fair_long, float(q_l["low"]) + 0.5)
            fair_short = bs_0dte_greeks(px10_spot, k_short, 3.5, dsig, iv_mult=entry_iv_m * 0.97, use_smile=True, is_call=is_call)["price"]
            cost_deb = max(8.0, (fair_long - fair_short) + DEBIT_2LEG_SLIP_PTS)
            sets_d = 1 if (cost_deb * TXO_POINT_VALUE > attack_budget) else max(1, min(MAX_SPREAD_SETS, int(attack_budget // (cost_deb * TXO_POINT_VALUE))))
            pay_deb = (
                max(0.0, (opt_settle - k_long) if is_call else (k_long - opt_settle))
                - max(0.0, (opt_settle - k_short) if is_call else (k_short - opt_settle))
            )
            net_d_ntd = int(round((pay_deb - cost_deb) * TXO_POINT_VALUE * sets_d))
            tr_d10.append({
                "wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly,
                "tactic": f"DEBIT_{int(k_long)}_{int(k_short)}{cp_c}", "net_ntd": net_d_ntd,
                "mult": round(pay_deb / cost_deb, 2),
            })

            # 3. 淘汰對照組：單腿裸買微價外 (0.42*P5)
            k_otm = round_to_strike(px10_spot + 0.42 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.42 * p5, step_k, "floor")
            fair_otm = bs_0dte_greeks(px10_spot, k_otm, 3.5, dsig, iv_mult=entry_iv_m, use_smile=True, is_call=is_call)["price"]
            q_o = q_day.get((cp_c, k_otm))
            if q_o and q_o.get("low", 0) > 0:
                fair_otm = max(fair_otm, float(q_o["low"]) + 0.5)
            cost_otm = max(4.5, fair_otm + BUY_SINGLE_SLIP_PTS)
            lots_o = 1 if (cost_otm * TXO_POINT_VALUE > attack_budget) else max(1, min(MAX_SPREAD_SETS, int(attack_budget // (cost_otm * TXO_POINT_VALUE))))
            pay_otm = max(0.0, (opt_settle - k_otm) if is_call else (k_otm - opt_settle))
            tr_naked_otm.append({
                "wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly,
                "tactic": "NAKED_OTM", "net_ntd": int(round((pay_otm - cost_otm) * TXO_POINT_VALUE * lots_o)),
                "mult": round(pay_otm / cost_otm, 2),
            })

        elif state_code == "STATE_B_WEEKLY_SELLER":
            state_counts["STATE_B"] += 1
            post_hi_spot = p_post["hi_post10"] - eff_b
            post_lo_spot = p_post["lo_post10"] - eff_b
            wing_w = 200.0
            sell_iv = max(1.02, base_iv_m * 0.98)

            if sub_tactic == "SELLER_BEAR_CALL":
                k_sc = round_to_strike(max(hi10_spot + 0.30 * p5, px10_spot + 0.68 * p5), step_k, "ceil")
                k_lc = k_sc + wing_w
                credit = max(7.0, bs_0dte_price(px10_spot, k_sc, p5, 3.5, True, sell_iv) - bs_0dte_price(px10_spot, k_lc, p5, 3.5, True, sell_iv))
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(5, int(seller_budget // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, opt_settle - k_sc) - max(0.0, opt_settle - k_lc)
                raw_pts = min(credit - payout, -min(max_risk, 1.45 * credit)) if post_hi_spot >= k_sc + 0.60 * wing_w else (credit - payout)
                tr_s10.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "tactic": sub_tactic, "net_ntd": int(round((raw_pts - CREDIT_2LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})

            elif sub_tactic == "SELLER_BULL_PUT":
                k_sp = round_to_strike(min(lo10_spot - 0.30 * p5, px10_spot - 0.68 * p5), step_k, "floor")
                k_lp = k_sp - wing_w
                credit = max(7.0, bs_0dte_price(px10_spot, k_sp, p5, 3.5, False, sell_iv) - bs_0dte_price(px10_spot, k_lp, p5, 3.5, False, sell_iv))
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(5, int(seller_budget // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, k_sp - opt_settle) - max(0.0, k_lp - opt_settle)
                raw_pts = min(credit - payout, -min(max_risk, 1.45 * credit)) if post_lo_spot <= k_sp - 0.60 * wing_w else (credit - payout)
                tr_s10.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "tactic": sub_tactic, "net_ntd": int(round((raw_pts - CREDIT_2LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})

            elif sub_tactic == "SELLER_IRON_CONDOR":
                k_sc = round_to_strike(max(hi10_spot + 0.42 * p5, px10_spot + 0.72 * p5), step_k, "ceil")
                k_sp = round_to_strike(min(lo10_spot - 0.42 * p5, px10_spot - 0.72 * p5), step_k, "floor")
                k_lc, k_lp = k_sc + wing_w, k_sp - wing_w
                credit = (
                    max(6.0, bs_0dte_price(px10_spot, k_sc, p5, 3.5, True, sell_iv) - bs_0dte_price(px10_spot, k_lc, p5, 3.5, True, sell_iv))
                    + max(6.0, bs_0dte_price(px10_spot, k_sp, p5, 3.5, False, sell_iv) - bs_0dte_price(px10_spot, k_lp, p5, 3.5, False, sell_iv))
                )
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(4, int(seller_budget // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, opt_settle - k_sc) - max(0.0, opt_settle - k_lc) + max(0.0, k_sp - opt_settle) - max(0.0, k_lp - opt_settle)
                raw_pts = min(credit - payout, -min(max_risk, 1.40 * credit)) if ((post_hi_spot >= k_sc + 0.60 * wing_w) or (post_lo_spot <= k_sp - 0.60 * wing_w)) else (credit - payout)
                tr_s10.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "tactic": sub_tactic, "net_ntd": int(round((raw_pts - IC_4LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})

        elif state_code == "STATE_C_MONTHLY_WAIT":
            state_counts["STATE_C"] += 1

    def _summarize(trs):
        if not trs:
            return {"trades": 0, "win_rate": 0.0, "payoff": 0.0, "pf": 0.0, "sharpe": 0.0, "total_ntd": 0, "mdd_pct": 0.0, "mdd_ntd": 0, "max_mult": 0.0, "weekly_ntd": 0, "monthly_ntd": 0}
        arr = np.array([t["net_ntd"] for t in trs], float)
        w, l = arr[arr > 0], arr[arr < 0]
        gw = float(np.sum(w)) if len(w) else 0.0
        gl = float(np.abs(np.sum(l))) if len(l) else 0.0
        pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
        payoff = round((float(np.mean(w)) / float(np.abs(np.mean(l)))), 2) if (len(w) and len(l)) else 0.0
        s_wed = np.zeros(n_oos, float)
        for t in trs:
            s_wed[int(t["oos_idx"])] += float(t["net_ntd"])
        nav = ACCOUNT_EQUITY + np.cumsum(s_wed)
        pk = np.maximum.accumulate(np.maximum(nav, ACCOUNT_EQUITY))
        dd = nav - pk
        sd = float(np.std(s_wed / ACCOUNT_EQUITY, ddof=1)) if n_oos > 2 else 0.0
        sh = round(float(np.mean(s_wed / ACCOUNT_EQUITY) / sd * math.sqrt(50.0)), 2) if sd > 1e-9 else 0.0
        max_m = round(max(float(t.get("mult", 1.0)) for t in trs), 1)
        return {
            "trades": len(trs),
            "win_rate": round(len(w) / len(trs) * 100.0, 1),
            "payoff": payoff,
            "pf": pf,
            "sharpe": sh,
            "total_ntd": int(round(float(np.sum(arr)))),
            "mdd_ntd": int(round(float(np.min(dd)))),
            "mdd_pct": round(float(np.min(dd / pk) * 100.0), 2),
            "max_mult": max_m,
            "weekly_ntd": int(round(sum(t["net_ntd"] for t in trs if t["is_monthly"] == 0))),
            "monthly_ntd": int(round(sum(t["net_ntd"] for t in trs if t["is_monthly"] == 1))),
        }

    st_f10 = _summarize(tr_f10)
    st_d10 = _summarize(tr_d10)
    st_naked = _summarize(tr_naked_otm)
    st_s10 = _summarize(tr_s10)
    st_hyb_main = _summarize(tr_f10 + tr_s10)
    st_hyb_opt = _summarize(tr_d10 + tr_s10)

    # 5,000 次蒙地卡羅隨機選週三＋隨機方向置換檢定 (驗證 HYBRID_MAIN 真實選時與方向 Alpha)
    rng = np.random.default_rng(20261228)
    rem_moves = (oos["tx_settle"] - oos["px_1000"]).to_numpy(float)
    p5_oos = oos["p5"].to_numpy(float)
    rand_tots = np.zeros(5000, float)
    if tr_f10:
        nf = len(tr_f10)
        r_idx = rng.integers(0, n_oos, size=(5000, nf))
        r_dir = rng.choice([-1.0, 1.0], size=(5000, nf))
        sl_a = np.clip(0.38 * p5_oos[r_idx], 65.0, 500.0)
        lots_a = np.clip(attack_budget // (sl_a * TMF_POINT_VALUE), 1, MAX_TMF_LOTS)
        pts_a = np.maximum(-sl_a, r_dir * rem_moves[r_idx]) - FUT_COST_PTS
        rand_tots += np.sum(pts_a * TMF_POINT_VALUE * lots_a, axis=1)
    if tr_s10:
        uncond_ic = []
        for _, rr in oos.iterrows():
            mv_a = abs(float(rr["opt_settle"]) - (float(rr["px_1000"]) - float(rr["eff_basis"])))
            p5_v = float(rr["p5"])
            cr = 20.0
            pay = min(200.0, max(0.0, mv_a - 0.68 * p5_v))
            sets_u = max(1, min(4, int(seller_budget // ((200.0 - cr) * TXO_POINT_VALUE))))
            uncond_ic.append((cr - pay - IC_4LEG_COST_PTS) * TXO_POINT_VALUE * sets_u)
        ic_arr = np.array(uncond_ic, float)
        ns = len(tr_s10)
        r_idx2 = rng.integers(0, n_oos, size=(5000, ns))
        rand_tots += np.sum(ic_arr[r_idx2], axis=1)

    p_val_main = round(float((np.sum(rand_tots >= st_hyb_main["total_ntd"]) + 1) / 5001.0), 4) if (tr_f10 or tr_s10) else 1.0

    return {
        "state_counts": state_counts,
        "F10_squeeze_tmf": st_f10,
        "D10_squeeze_debit_spread": st_d10,
        "N10_rejected_naked_otm": st_naked,
        "S10_pure_weekly_seller": st_s10,
        "HYBRID_MAIN_F10_S10": {**st_hyb_main, "mc_p_value": p_val_main, "rand_mean_ntd": int(round(float(np.mean(rand_tots))))},
        "HYBRID_OPT_D10_S10": st_hyb_opt,
    }


def build_v32_three_state_telegram_card(
    tx_now, spot_now, p5, hours_left, is_monthly, state_code, sub_tactic,
    hi_spot_so_far=None, lo_spot_so_far=None, live_quotes=None
):
    """
    產生 v3.2 黃金三態 Telegram 實戰行動卡：
      - 狀態 A (穿牆倒莊)：主推『微台順勢單 (含硬停損價 & +1.15R移保本價)』＋ 附掛『買方垂直價差 Debit Spread 鎖風險替代卡』＋ 標明禁裸買價外
      - 狀態 B (未穿牆純週選)：主推『純週選 0DTE 安全側賣方價差 / 鐵兀鷹收租 (含防賤賣最低權利金門檻)』
      - 狀態 C (未穿牆月結算)：雙邊觀望休兵防外資轉倉穿價
    """
    step_k = calc_strike_step(spot_now)
    dsig = park5_to_day_sigma_pct(spot_now, p5)
    live_quotes = live_quotes or {}
    attack_budget = ACCOUNT_EQUITY * ATTACK_BUDGET_PCT
    seller_budget = ACCOUNT_EQUITY * SELLER_BUDGET_PCT

    if state_code == "STATE_A_WALL_SQUEEZE":
        is_long = (sub_tactic == "SQUEEZE_LONG")
        dir_txt = "順勢做多 (Long)" if is_long else "順勢放空 (Short)"
        cp_c = "C" if is_long else "P"
        cp_name = "Call" if is_long else "Put"

        # 🥇 主推首選：F10 微台順勢單
        sl_pts = round(float(np.clip(0.38 * p5, 65.0, 500.0)))
        tmf_lots = max(1, min(MAX_TMF_LOTS, int(attack_budget // (sl_pts * TMF_POINT_VALUE))))
        sl_px = round(tx_now - sl_pts) if is_long else round(tx_now + sl_pts)
        be_trig_pts = round(1.15 * sl_pts)
        be_trig_px = round(tx_now + be_trig_pts) if is_long else round(tx_now - be_trig_pts)
        be_lock_px = round(tx_now + 10) if is_long else round(tx_now - 10)

        # 🥈 選擇權鎖風險替代卡：D10 買方垂直價差 (買 0.16*P5 近價平 + 賣 0.60*P5 價外)
        k_long = round_to_strike(spot_now + 0.16 * p5, step_k, "ceil") if is_long else round_to_strike(spot_now - 0.16 * p5, step_k, "floor")
        k_short = round_to_strike(spot_now + 0.60 * p5, step_k, "ceil") if is_long else round_to_strike(spot_now - 0.60 * p5, step_k, "floor")
        if abs(k_short - k_long) < 2 * step_k:
            k_short = k_long + (2 * step_k if is_long else -2 * step_k)
        spread_width = abs(int(round(k_short - k_long)))

        g_l = bs_0dte_greeks(spot_now, k_long, hours_left, dsig, iv_mult=1.18, use_smile=True, is_call=is_long)
        g_s = bs_0dte_greeks(spot_now, k_short, hours_left, dsig, iv_mult=1.15, use_smile=True, is_call=is_long)
        fair_debit = round(max(8.0, g_l["price"] - g_s["price"]), 1)
        max_debit = round(min(spread_width * 0.48, max(fair_debit + 5.0, fair_debit * 1.22)), 1)

        ql_live = live_quotes.get((cp_c, float(k_long)))
        qs_live = live_quotes.get((cp_c, float(k_short)))
        live_note = ""
        ref_debit = fair_debit
        if ql_live and qs_live and ql_live["ask"] > 0 and qs_live["bid"] > 0:
            mkt_debit = round(max(1.0, ql_live["ask"] - qs_live["bid"]), 1)
            if mkt_debit <= max_debit:
                live_note = f"（🟢即時價差報價 <b>{mkt_debit}點</b> ≤ 上限，可執行）"
                ref_debit = mkt_debit
            else:
                live_note = f"（🔴即時價差報價 <b>{mkt_debit}點</b> 偏貴，請掛限價 ≤{max_debit}點 或直接打微台）"

        deb_sets = 1 if (ref_debit * TXO_POINT_VALUE > attack_budget) else max(1, min(MAX_SPREAD_SETS, int(attack_budget // (ref_debit * TXO_POINT_VALUE))))
        max_payoff_mult = round(spread_width / max(1.0, ref_debit), 1)
        be_spot = round(k_long + ref_debit) if is_long else round(k_long - ref_debit)

        return (
            f"🚀 <b>【狀態 A｜10:00 穿牆倒莊共振點火！（歷史微台勝率 70.6% / PF 3.27）】</b>\n"
            f"🥇 <b>主推首選：微台順勢單 (TMF) ➔ {dir_txt} <code>{tmf_lots}</code> 口</b>\n"
            f"  ├ 進場參考：台指 <b>{tx_now:,.0f}</b> ｜ 🛡️硬停損價 <b><code>{sl_px:,}</code></b> ({sl_pts}點・預算~{int(sl_pts*10*tmf_lots):,}元)\n"
            f"  └ 鎖利與出場：台指達 <b><code>{be_trig_px:,}</code></b> (+1.15R) 移停損至 <code>{be_lock_px:,}</code> 保本，一路抱至 <b>13:30 結算平倉</b>！\n"
            f"🥈 <b>選擇權替代（免盯洗盤停損・買方垂直價差 Debit Spread｜實測 PF 1.73）</b>：\n"
            f"  ├ 推薦組合：<b>買進 <code>{int(k_long)}</code> {cp_name} ＋ 賣出 <code>{int(k_short)}</code> {cp_name}</b>（建議 <b>{deb_sets} 組</b>・價差寬度 {spread_width} 點）\n"
            f"  ├ 合理淨支付：<b>{fair_debit} 點</b> ｜ 🚫<b>最高支付上限 ≤ {max_debit} 點</b>{live_note}\n"
            f"  └ 結算損益兩平：現貨 <code>{be_spot:,}</code>｜滿幅爆發倍率 <b>{max_payoff_mult}x</b>（賣出外圍腳已對沖高 IV 與 Theta；🚫<b>實證禁單腿裸買價外</b>！）"
        )

    if state_code == "STATE_C_MONTHLY_WAIT" or bool(is_monthly):
        return (
            f"🛑 <b>【狀態 C｜第 3 週三月結算日・未穿牆雙邊休兵觀望】</b>\n"
            f"• 盤態診斷：目前指數尚未實質穿破近端雙牆，未達微台/買方價差倒莊點火門檻。\n"
            f"• 實證風控鐵律：第 3 週三月結算午盤外資期貨大額轉倉易爆單邊穿價，<b>嚴禁執行週選賣方收租</b>，亦<b>嚴禁單腿裸買選擇權耗損 Theta</b>；若有早盤 <code>S8</code> 月結算多單依原紀律持有即可。"
        )

    # 狀態 B：未穿牆 ＋ 純週選日安全側賣方收租 (歷史勝率 98.9% / PF 6.36)
    hi_ref = hi_spot_so_far if hi_spot_so_far else spot_now + 0.15 * p5
    lo_ref = lo_spot_so_far if lo_spot_so_far else spot_now - 0.15 * p5
    wing_w = 200.0

    if sub_tactic == "SELLER_BEAR_CALL":
        k_sc = round_to_strike(max(hi_ref + 0.30 * p5, spot_now + 0.68 * p5), step_k, "ceil")
        k_lc = k_sc + wing_w
        cred = round(max(7.0, bs_0dte_price(spot_now, k_sc, p5, hours_left, True, 1.08) - bs_0dte_price(spot_now, k_lc, p5, hours_left, True, 1.08)), 1)
        min_cred = round(max(6.0, cred * 0.78), 1)
        sets = max(1, min(5, int(seller_budget // (max(40.0, wing_w - cred) * TXO_POINT_VALUE))))
        return (
            f"🛡️ <b>【狀態 B｜純週選空方安全側收租（Bear Call Spread｜實測 S10 勝率 98.9% / PF 6.36）】</b>\n"
            f"• 主推組合：<b>賣出 <code>{int(k_sc)}</code> Call ＋ 買進 <code>{int(k_lc)}</code> Call</b>（建議 <b>{sets} 組</b>・盤弱禁賣 Put 擋火車）\n"
            f"• 權利金門檻：合理淨收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>（外掛 200 點保護翅鎖死風險，抱至 13:30 現金結算；🚫禁單買耗損 Theta）"
        )

    if sub_tactic == "SELLER_BULL_PUT":
        k_sp = round_to_strike(min(lo_ref - 0.30 * p5, spot_now - 0.68 * p5), step_k, "floor")
        k_lp = k_sp - wing_w
        cred = round(max(7.0, bs_0dte_price(spot_now, k_sp, p5, hours_left, False, 1.08) - bs_0dte_price(spot_now, k_lp, p5, hours_left, False, 1.08)), 1)
        min_cred = round(max(6.0, cred * 0.78), 1)
        sets = max(1, min(5, int(seller_budget // (max(40.0, wing_w - cred) * TXO_POINT_VALUE))))
        return (
            f"🛡️ <b>【狀態 B｜純週選多方安全側收租（Bull Put Spread｜實測 S10 勝率 98.9% / PF 6.36）】</b>\n"
            f"• 主推組合：<b>賣出 <code>{int(k_sp)}</code> Put ＋ 買進 <code>{int(k_lp)}</code> Put</b>（建議 <b>{sets} 組</b>・盤強禁賣 Call 防軋空）\n"
            f"• 權利金門檻：合理淨收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>（外掛 200 點保護翅鎖死風險，抱至 13:30 現金結算；🚫禁單買耗損 Theta）"
        )

    if sub_tactic == "WIDE_CHOP_SKIP":
        return (
            f"⚪ <b>【狀態 B-觀望｜早盤寬幅刷洗但未穿破大牆】</b>\n"
            f"• 早盤振幅已超過 0.60×Parkinson5 但未確認穿牆趨勢，為防午盤雙巴，今日週三結算模組建議空手觀望（🚫禁單買亦不雙賣）。"
        )

    k_sc = round_to_strike(max(hi_ref + 0.42 * p5, spot_now + 0.72 * p5), step_k, "ceil")
    k_sp = round_to_strike(min(lo_ref - 0.42 * p5, spot_now - 0.72 * p5), step_k, "floor")
    cred = round(
        max(6.0, bs_0dte_price(spot_now, k_sc, p5, hours_left, True, 1.08) - bs_0dte_price(spot_now, k_sc + wing_w, p5, hours_left, True, 1.08))
        + max(6.0, bs_0dte_price(spot_now, k_sp, p5, hours_left, False, 1.08) - bs_0dte_price(spot_now, k_sp - wing_w, p5, hours_left, False, 1.08)),
        1,
    )
    min_cred = round(max(10.0, cred * 0.78), 1)
    sets = max(1, min(4, int(seller_budget // (max(40.0, wing_w - cred) * TXO_POINT_VALUE))))
    return (
        f"🛡️ <b>【狀態 B｜純週選 0DTE 鐵兀鷹雙賣收租（Iron Condor｜實測 S10 勝率 98.9% / PF 6.36）】</b>\n"
        f"• 主推組合：<b>賣 <code>{int(k_sp)}</code>P / 買 <code>{int(k_sp-wing_w)}</code>P ＋ 賣 <code>{int(k_sc)}</code>C / 買 <code>{int(k_sc+wing_w)}</code>C</b>（建議 <b>{sets} 組</b>）\n"
        f"• 權利金門檻：合理合計收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>（抱至 13:30 現金結算收割莊家正 Gamma 釘價時間價值；🚫禁追買方防歸零）"
    )


def wait_until_tw_checkpoint(target_hour, target_min=0, target_sec=3, max_wait_mins=20):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    target_dt = now_tw.replace(hour=target_hour, minute=target_min, second=target_sec, microsecond=0)
    diff_sec = (target_dt - now_tw).total_seconds()
    if 0 < diff_sec <= max_wait_mins * 60:
        print(f"⏳ 提前預熱就緒（目前 {now_tw.strftime('%H:%M:%S')}），倒數等待 {diff_sec:.1f} 秒至 {target_dt.strftime('%H:%M:%S')} 精準抓價...")
        time.sleep(diff_sec)
        now_tw = datetime.utcnow() + timedelta(hours=8)
    return now_tw


def _resolve_requested_slot(now_tw):
    for idx, arg in enumerate(sys.argv):
        if arg == "--slot" and idx + 1 < len(sys.argv):
            val = sys.argv[idx + 1].strip().lower()
            if val in ("tue_night", "wed_1000", "wed_1100"):
                return val
    if now_tw.weekday() == 1:
        return "tue_night"
    if now_tw.weekday() == 2:
        cur_hm = now_tw.hour * 60 + now_tw.minute
        if 9 * 60 + 35 <= cur_hm <= 10 * 60 + 34:
            return "wed_1000"
        if 10 * 60 + 35 <= cur_hm <= 11 * 60 + 40:
            return "wed_1100"
    return "auto"


def run_live_estimator_push(ds, stage_models):
    now_tw = datetime.utcnow() + timedelta(hours=8)
    slot = _resolve_requested_slot(now_tw)
    if slot == "wed_1000":
        now_tw = wait_until_tw_checkpoint(10, 0, 3, max_wait_mins=20)
    elif slot == "wed_1100":
        now_tw = wait_until_tw_checkpoint(11, 0, 3, max_wait_mins=20)

    today_str = now_tw.strftime("%Y-%m-%d")
    wd = now_tw.weekday()
    force_send = ("--force" in sys.argv)

    # 國定休市日自動靜音鎖
    if not force_send:
        if wd == 2 and (not is_twse_trading_day(today_str)):
            print(f"⏭️ 今日週三 ({today_str}) 為台股國定休市日，自動靜音略過結算推播。")
            return
        if wd == 1:
            tmr_str = (now_tw + timedelta(days=1)).strftime("%Y-%m-%d")
            if (not is_twse_trading_day(today_str)) or (not is_twse_trading_day(tmr_str)):
                print(f"⏭️ 明日週三 ({tmr_str}) 休市或今日休市，略過週二盤後結算預告。")
                return

    last_hist = ds.iloc[-1]
    p5 = float(last_hist["p5"])

    state = {}
    if os.path.exists(LIVE_STATE_PATH):
        try:
            with open(LIVE_STATE_PATH, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = {}
    sent_slots = set(state.get("sent_slots", []))
    slot_key = f"{today_str}_{slot}"
    if (not force_send) and (slot in ("tue_night", "wed_1000", "wed_1100")) and (slot_key in sent_slots):
        print(f"⏭️ 時段 {slot_key} 已推播過，自動去重靜音略過。")
        return

    if wd == 1 or (wd != 2 and "--tue-preview" in sys.argv):
        f_df = finmind_get("TaiwanFuturesDaily", data_id="TX", start_date=(now_tw - timedelta(days=10)).strftime("%Y-%m-%d"), end_date=today_str)
        sp_df = finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=(now_tw - timedelta(days=10)).strftime("%Y-%m-%d"), end_date=today_str)
        if f_df.empty or sp_df.empty:
            print("⚠️ 尚無週二最新期現貨收盤資料，略過預告。")
            return
        if "trading_session" in f_df.columns:
            f_df = f_df[f_df["trading_session"] == "position"]
        if "contract_date" in f_df.columns:
            cs = f_df["contract_date"].astype(str).str.strip()
            f_df = f_df[~cs.str.contains("/") & (cs.str.len() <= 6)]
        f_df["close"] = f_df["close"].apply(sfloat)
        f_df["volume"] = f_df.get("volume", pd.Series(1, index=f_df.index)).apply(sfloat)
        latest_f = f_df[f_df["close"] > 0].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date").iloc[-1]
        d_tue = str(latest_f["date"])[:10]
        tue_tx = float(latest_f["close"])
        tue_spot = sfloat(sp_df.sort_values("date").iloc[-1]["close"])

        nxt_wed = (datetime.strptime(d_tue, "%Y-%m-%d") + timedelta(days=1))
        is_m = is_third_wednesday(nxt_wed)
        eff_b = 0.0 if is_m else (tue_tx - tue_spot)

        ch_raw = normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=d_tue, end_date=d_tue))
        step_k = calc_strike_step(tue_spot)
        ch = extract_near_atm_gamma_walls(ch_raw, tue_spot, p5) or {
            "exp_contract": "週選近月",
            "call_wall": round_to_strike(tue_spot + 0.8 * p5, step_k, "ceil"),
            "put_wall": round_to_strike(tue_spot - 0.8 * p5, step_k, "floor"),
            "max_pain": round_to_strike(tue_spot, step_k, "nearest"),
            "oi_skew": 0.0, "near_pc_ratio": 1.0,
        }
        cw_tx, pw_tx, mp_tx = ch["call_wall"] + eff_b, ch["put_wall"] + eff_b, ch["max_pain"] + eff_b
        _, lin_m, tree_m, std_p5 = stage_models["S0_TUE_EOD"]
        x_vec = np.array([[(mp_tx - tue_tx) / p5, (cw_tx - tue_tx) / p5, (tue_tx - pw_tx) / p5, ch["oi_skew"], ch["near_pc_ratio"], 0.0, 0.0]], float)
        pred_off_pts = (0.55 * float(lin_m.predict(x_vec)[0]) + 0.45 * float(tree_m.predict(x_vec)[0])) * p5
        est_tx = round(tue_tx + pred_off_pts)
        est_spot = round(est_tx - eff_b)
        band = round(std_p5 * p5 * 0.85)

        dsig_t = park5_to_day_sigma_pct(tue_spot, p5)
        ann_hv = round(dsig_t * math.sqrt(252.0) * 100.0, 1)
        sl_tmf_est = round(float(np.clip(0.38 * p5, 65.0, 500.0)))

        # 預先計算明日 10:00 若穿牆之買方垂直價差預備履約價
        kc_l = round_to_strike(ch["call_wall"] + 0.16 * p5, step_k, "ceil")
        kc_s = round_to_strike(ch["call_wall"] + 0.60 * p5, step_k, "ceil")
        if abs(kc_s - kc_l) < 2 * step_k:
            kc_s = kc_l + 2 * step_k
        kp_l = round_to_strike(ch["put_wall"] - 0.16 * p5, step_k, "floor")
        kp_s = round_to_strike(ch["put_wall"] - 0.60 * p5, step_k, "floor")
        if abs(kp_l - kp_s) < 2 * step_k:
            kp_s = kp_l - 2 * step_k

        sent_slots.add(slot_key)
        state = {
            "tue_date": d_tue, "wed_date": nxt_wed.strftime("%Y-%m-%d"), "is_monthly": is_m,
            "exp_contract": ch["exp_contract"], "p5": p5, "eff_basis": eff_b,
            "call_wall": ch["call_wall"], "put_wall": ch["put_wall"], "max_pain": ch["max_pain"],
            "tue_est_tx": est_tx, "tue_est_spot": est_spot, "band": band,
            "sent_slots": sorted(list(sent_slots))[-15:],
        }
        os.makedirs("data", exist_ok=True)
        with open(LIVE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        mode_note = "月結算日・未穿牆禁做賣方" if is_m else "純週選日・10:00 黃金三態雙棲"
        msg = (
            f"🎯 <b>【週二盤後預告 ({VERSION_TAG})｜明日週三 ({state['wed_date']}) 結算初估 ＆ 三態劇本】</b>\n"
            f"👉 <b>初始預估結算：台指 <code>{est_tx:,}</code> / 現貨 <code>{est_spot:,}</code></b>（68%核心帶 <code>±{band}</code> 點）\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"• 到期合約：<code>{ch['exp_contract']}</code>（{mode_note}｜P5={p5:.0f}點 / 日盤HV={ann_hv}%）\n"
            f"• 近端實戰雙牆：<b>Put支撐牆 {ch['put_wall']:,.0f} ～ Call壓力牆 {ch['call_wall']:,.0f}</b>（近端MaxPain <b>{ch['max_pain']:,.0f}</b>）\n"
            f"⚔️ <b>明日 10:00 現貨攤牌黃金三態預備劇本（🚫夜盤與08:45禁單腿盲買選擇權）</b>：\n"
            f"  ├ 🚀 <b>狀態 A (10:00 穿破雙牆倒莊)</b>：首選<b>微台順勢單</b> (初損 {sl_tmf_est}點 / PF 3.27)；或組<b>買方垂直價差</b>（破上牆買{int(kc_l)}C/賣{int(kc_s)}C；破下牆買{int(kp_l)}P/賣{int(kp_s)}P）\n"
            f"  └ 🛡️ <b>狀態 B/C (10:00 未穿牆)</b>：{'月結算雙邊觀望休兵' if is_m else '純週選啟動安全側賣方價差 / 鐵兀鷹收租 (PF 6.36)'}"
        )
        print(msg)
        send_tg(msg)

    elif wd == 2 and tgn is not None and hasattr(tgn, "fetch_taifex_tx_intraday"):
        tx_q = tgn.fetch_taifex_tx_intraday(expected_trade_date=today_str)
        if not tx_q:
            print("⚠️ 無法取得期交所當日即時台指報價（可能休市），略過週三盤中重算。")
            return
        cur_p = float(tx_q["price"])
        op_p = float(tx_q["open"])
        hi_p = float(tx_q["high"])
        lo_p = float(tx_q["low"])
        vwap_est = (op_p + hi_p + lo_p + cur_p) / 4.0
        eff_b = float(state.get("eff_basis", 0.0))
        spot_now = cur_p - eff_b
        cw_s = float(state.get("call_wall", round_to_strike(spot_now + 0.8 * p5, 100.0, "ceil")))
        pw_s = float(state.get("put_wall", round_to_strike(spot_now - 0.8 * p5, 100.0, "floor")))
        mp_s = float(state.get("max_pain", round_to_strike(spot_now, 100.0, "nearest")))
        cw_tx, pw_tx, mp_tx = cw_s + eff_b, pw_s + eff_b, mp_s + eff_b

        is_11am = (now_tw.hour >= 11)
        st_key = "S3_WED_1100" if is_11am else "S2_WED_1000"
        hrs_left = 2.5 if is_11am else 3.5
        _, lin_m, tree_m, std_p5 = stage_models[st_key]
        w_br = max(0.0, (cur_p - cw_tx) / p5) - max(0.0, (pw_tx - cur_p) / p5)

        if st_key == "S2_WED_1000":
            x_v = np.array([[(cur_p - op_p) / p5, (cur_p - vwap_est) / p5, (hi_p - lo_p) / p5, (cur_p - lo_p) / max(1.0, hi_p - lo_p) - 0.5, (mp_tx - cur_p) / p5, w_br, 0.0, 0.0]], float)
        else:
            prev_10_p = float(state.get("px_1000", cur_p))
            near_k = round_to_strike(spot_now, 100.0, "nearest") + eff_b
            x_v = np.array([[(cur_p - prev_10_p) / p5, (cur_p - vwap_est) / p5, (hi_p - lo_p) / p5, (mp_tx - cur_p) / p5, (near_k - cur_p) / p5, w_br, (cur_p - op_p) / p5]], float)

        rem_pts = (0.55 * float(lin_m.predict(x_v)[0]) + 0.45 * float(tree_m.predict(x_v)[0])) * p5
        new_est_tx = round(cur_p + rem_pts)
        new_est_spot = round(new_est_tx - eff_b)
        band = round(std_p5 * p5 * 0.80)
        tue_est = state.get("tue_est_tx")
        diff_txt = f"（較週二初估 <b>{new_est_tx - int(tue_est):+d} 點</b>）" if tue_est else ""

        is_m_today = bool(state.get("is_monthly", is_third_wednesday(now_tw)))
        rem_p5_pred = rem_pts / max(1.0, p5)
        morn_ret_p5 = (cur_p - op_p) / max(1.0, p5)
        vwap_dev_p5 = (cur_p - vwap_est) / max(1.0, p5)
        morn_rng_p5 = (hi_p - lo_p) / max(1.0, p5)

        state_code, _, sub_tactic = classify_10am_three_state_regime(
            morn_ret_p5, vwap_dev_p5, morn_rng_p5, w_br, rem_p5_pred, is_m_today
        )
        live_opt_q = fetch_taifex_live_txo_quotes()
        action_card = build_v32_three_state_telegram_card(
            cur_p, spot_now, p5, hrs_left, is_m_today, state_code, sub_tactic,
            hi_spot_so_far=hi_p - eff_b, lo_spot_so_far=lo_p - eff_b, live_quotes=live_opt_q
        )

        sent_slots.add(slot_key)
        state["sent_slots"] = sorted(list(sent_slots))[-15:]
        if st_key == "S2_WED_1000":
            state["px_1000"] = cur_p
            state["est_1000_tx"] = new_est_tx
        os.makedirs("data", exist_ok=True)
        with open(LIVE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        hhmm = now_tw.strftime("%H:%M")
        exp_c_lbl = state.get("exp_contract", "當週TXO")
        role_lbl = "10:00 主戰決策雷達" if not is_11am else "11:00 終局落點校準"
        msg = (
            f"⏱️ <b>【週三 {hhmm} {role_lbl} ({VERSION_TAG})｜{exp_c_lbl} 結算預估 ＆ 三態指令】</b>\n"
            f"👉 <b>最新預估結算：台指 <code>{new_est_tx:,}</code> / 現貨 <code>{new_est_spot:,}</code></b>{diff_txt}｜區間 <code>±{band}</code> 點\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"{action_card}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"• 盤中台指：<b>{cur_p:,.0f}</b>（推算現貨 {spot_now:,.0f}｜08:45開 {op_p:,.0f}｜均價線 {vwap_est:,.0f}）\n"
            f"• 近端雙牆：Put牆 <b>{pw_s:,.0f}</b> ～ Call牆 <b>{cw_s:,.0f}</b>（近端MaxPain <b>{mp_s:,.0f}</b>）"
        )
        print(msg)
        send_tg(msg)


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")
    mode = "live" if ("--mode" in sys.argv and "live" in sys.argv) else "backtest"

    ds, wed_1m_after10, wed_opt_quotes = build_progressive_4stage_dataset(start_5y)
    oos, stage_models, warmup = fit_predict_4stage_walk_forward(ds)

    if mode == "live":
        run_live_estimator_push(ds, stage_models)
        return

    stage_mae = {}
    stage_hit = {}
    for st_code, *_ in STAGE_SPECS:
        err = np.abs(oos["tx_settle"] - oos[f"{st_code}_pred_tx"])
        stage_mae[st_code] = round(float(np.mean(err)), 1)
        stage_hit[st_code] = round(float(np.mean(err <= 0.35 * oos["p5"]) * 100.0), 1)

    ohlc_cov = round(float(oos["has_real_opt_ohlc"].mean() * 100.0), 1)
    ev = evaluate_v32_golden_three_state_system(oos, wed_1m_after10, wed_opt_quotes)
    f10 = ev["F10_squeeze_tmf"]
    d10 = ev["D10_squeeze_debit_spread"]
    nak = ev["N10_rejected_naked_otm"]
    s10 = ev["S10_pure_weekly_seller"]
    h_main = ev["HYBRID_MAIN_F10_S10"]
    h_opt = ev["HYBRID_OPT_D10_S10"]
    sc = ev["state_counts"]

    # 為最近一個週三 (如 2026-12-23) 產生 v3.2 正式版 10:00 推播預覽
    lw = oos.iloc[-1]
    lw_tx10 = float(lw["px_1000"])
    lw_spot10 = lw_tx10 - float(lw["eff_basis"])
    lw_state, _, lw_tactic = classify_10am_three_state_regime(
        float(lw["s2_morn_ret_p5"]), float(lw["s2_vwap_dev_p5"]), float(lw["s2_morn_rng_p5"]),
        float(lw["s2_wall_breach"]), float(lw["S2_WED_1000_pred_p5"]), int(lw["is_monthly"])
    )
    demo_card = build_v32_three_state_telegram_card(
        lw_tx10, lw_spot10, float(lw["p5"]), 3.5, bool(lw["is_monthly"]), lw_state, lw_tactic,
        hi_spot_so_far=float(lw["hi_1000"]) - float(lw["eff_basis"]),
        lo_spot_so_far=float(lw["lo_1000"]) - float(lw["eff_basis"]),
    )

    report = {
        "version": VERSION_TAG,
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "oos_period": f"{oos['wed_date'].iloc[0]} ~ {oos['wed_date'].iloc[-1]}",
        "oos_wednesdays": int(len(oos)),
        "real_opt_ohlc_coverage_pct": ohlc_cov,
        "progressive_mae_pts": stage_mae,
        "progressive_hit_035p5_pct": stage_hit,
        "three_state_evaluation": ev,
    }
    os.makedirs("data", exist_ok=True)
    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    tg_lines = [
        f"🏆 <b>【週三結算 ML 正式定案版 ({VERSION_TAG})｜10:00 黃金三態雙棲引擎驗收報告】</b>",
        f"👉 <b>主戰雙棲合體 (F10 微台穿牆 ＋ S10 純週選收租)：樣本外 {len(oos)} 週淨賺 {h_main['total_ntd']:+,}元（{h_main['trades']}筆｜勝率 {h_main['win_rate']}%｜PF {h_main['pf']}｜夏普 {h_main['sharpe']}｜MDD {h_main['mdd_pct']}%｜隨機檢定 p={h_main['mc_p_value']}）</b>",
        f"👉 <b>全選擇權替代合體 (D10 買方垂直價差 ＋ S10 純週選收租)：淨賺 {h_opt['total_ntd']:+,}元（{h_opt['trades']}筆｜勝率 {h_opt['win_rate']}%｜PF {h_opt['pf']}｜夏普 {h_opt['sharpe']}｜MDD {h_opt['mdd_pct']}%）</b>",
        f"🗓️ 樣本外：<code>{report['oos_period']}</code>（狀態A穿牆 {sc['STATE_A']}週 / 狀態B純週選收租 {sc['STATE_B']}週 / 狀態C月結算觀望 {sc['STATE_C']}週）",
        "━━━━━━━━━━━━━━━━━━",
        "📉 <b>【一、四時點預估結算價收斂精度（±0.35P5 命中率）】</b>",
        f"• 週二盤後 <b>{stage_mae['S0_TUE_EOD']}點</b> ({stage_hit['S0_TUE_EOD']}%) ➔ 08:45開盤 <b>{stage_mae['S1_WED_0845']}點</b> ({stage_hit['S1_WED_0845']}%) ➔ 10:00主戰 <b>{stage_mae['S2_WED_1000']}點</b> ({stage_hit['S2_WED_1000']}%) ➔ 11:00校準 <b>{stage_mae['S3_WED_1100']}點</b> ({stage_hit['S3_WED_1100']}%)",
        "━━━━━━━━━━━━━━━━━━",
        "⚔️ <b>【二、10:00 黃金三態各模組去水分獨立績效】</b>",
        f"• 🥇 <b>狀態A首選・F10 微台穿牆順勢 (預算5,000元)</b>：{f10['trades']}筆｜勝率 <b>{f10['win_rate']}%</b>｜PF <b>{f10['pf']}</b>｜夏普 <b>{f10['sharpe']}</b>｜淨利 <b>{f10['total_ntd']:+,}元</b>｜MDD {f10['mdd_pct']}%",
        f"• 🥈 <b>狀態A替代・D10 買方垂直價差 (Debit Spread)</b>：{d10['trades']}筆｜勝率 <b>{d10['win_rate']}%</b>｜PF <b>{d10['pf']}</b>｜最高 <b>{d10['max_mult']}x</b>｜淨利 <b>{d10['total_ntd']:+,}元</b>（對照：單腿裸買微價外 {nak['total_ntd']:+,}元 / PF {nak['pf']} 已淘汰）",
        f"• 🛡️ <b>狀態B首選・S10 純週選安全側賣方收租 (避月結算)</b>：{s10['trades']}筆｜勝率 <b>{s10['win_rate']}%</b>｜PF <b>{s10['pf']}</b>｜夏普 <b>{s10['sharpe']}</b>｜淨利 <b>{s10['total_ntd']:+,}元</b>｜MDD {s10['mdd_pct']}%",
        "━━━━━━━━━━━━━━━━━━",
        f"📲 <b>【三、{VERSION_TAG} 正式版週三 10:00 Telegram 推播預覽（以 {lw['wed_date']} 為例）】</b>",
        demo_card,
    ]
    msg = "\n".join(tg_lines)
    print(msg)
    send_tg(msg)

    md = [
        f"# 🏆 週三結算 ML 正式定案版 ({VERSION_TAG})：10:00 黃金三態雙棲引擎實證報告",
        f"- **樣本外盲測區間**：`{report['oos_period']}`（共 `{len(oos)}` 個週三｜真實 TXO 開高低覆蓋 `{ohlc_cov}%`｜耗時 `{time.time()-t0:.1f}s`）",
        f"- **三態分佈**：狀態 A 穿牆攻擊 `{sc['STATE_A']}` 週 ｜ 狀態 B 純週選收租 `{sc['STATE_B']}` 週 ｜ 狀態 C 月結算休兵 `{sc['STATE_C']}` 週\n",
        "## 一、四時點結算落點誤差收斂階梯",
        "| 推論時點 | 平均絕對誤差 MAE | ±0.35×Parkinson5 命中率 | 實戰角色 |",
        "| :--- | :---: | :---: | :--- |",
        f"| 1. 週二 `22:35` 盤後初估 | {stage_mae['S0_TUE_EOD']} 點 | {stage_hit['S0_TUE_EOD']}% | 鎖定近端有效雙牆與三態預備劇本 |",
        f"| 2. 週三 `08:45` 期貨開盤 | {stage_mae['S1_WED_0845']} 點 | {stage_hit['S1_WED_0845']}% | 觀察跳空幅度（現貨未開盤不盲追買方） |",
        f"| **3. 週三 `10:00` 現貨攤牌** | **{stage_mae['S2_WED_1000']} 點** | **{stage_hit['S2_WED_1000']}%** | **★ 黃金三態主戰進場決策時點** |",
        f"| **4. 週三 `11:00` 終局校準** | **{stage_mae['S3_WED_1100']} 點** | **{stage_hit['S3_WED_1100']}%** | **尾盤釘價落點校準與持倉監控** |\n",
        "## 二、10:00 黃金三態各模組與雙棲合體績效總表（日盤 4.75h 變異數時鐘去水分基準）",
        "| 模組 / 合體方案 | 筆數 | 勝率 | 賺賠比 | PF | 年化夏普 | 總淨利 (NTD) | 純週選貢獻 | 月結算貢獻 | MDD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| 🥇 **狀態A首選：`F10` 微台穿牆順勢 (預算5k)** | {f10['trades']} | **{f10['win_rate']}%** | {f10['payoff']}:1 | **{f10['pf']}** | **{f10['sharpe']}** | **{f10['total_ntd']:+,}** | {f10['weekly_ntd']:+,} | {f10['monthly_ntd']:+,} | {f10['mdd_pct']}% |",
        f"| 🥈 **狀態A替代：`D10` 買方垂直價差 (Debit Spread)** | {d10['trades']} | {d10['win_rate']}% | {d10['payoff']}:1 | **{d10['pf']}** | {d10['sharpe']} | **{d10['total_ntd']:+,}** | {d10['weekly_ntd']:+,} | {d10['monthly_ntd']:+,} | {d10['mdd_pct']}% |",
        f"| ❌ 淘汰對照：單腿裸買微價外 (`0.42×P5`) | {nak['trades']} | {nak['win_rate']}% | {nak['payoff']}:1 | {nak['pf']} | {nak['sharpe']} | {nak['total_ntd']:+,} | {nak['weekly_ntd']:+,} | {nak['monthly_ntd']:+,} | {nak['mdd_pct']}% |",
        f"| 🛡️ **狀態B首選：`S10` 純週選安全側收租 (避月結算)** | {s10['trades']} | **{s10['win_rate']}%** | {s10['payoff']}:1 | **{s10['pf']}** | **{s10['sharpe']}** | **{s10['total_ntd']:+,}** | {s10['weekly_ntd']:+,} | 0 | {s10['mdd_pct']}% |",
        f"| 🏆 **主戰雙棲合體 (`F10` 微台 + `S10` 純週選收租)** | **{h_main['trades']}** | **{h_main['win_rate']}%** | **{h_main['payoff']}:1** | **{h_main['pf']}** | **{h_main['sharpe']}** | **{h_main['total_ntd']:+,}** | **{h_main['weekly_ntd']:+,}** | **{h_main['monthly_ntd']:+,}** | **{h_main['mdd_pct']}%** |",
        f"| 🛡️ **全選擇權雙棲合體 (`D10` 買方價差 + `S10` 收租)** | **{h_opt['trades']}** | **{h_opt['win_rate']}%** | **{h_opt['payoff']}:1** | **{h_opt['pf']}** | **{h_opt['sharpe']}** | **{h_opt['total_ntd']:+,}** | **{h_opt['weekly_ntd']:+,}** | **{h_opt['monthly_ntd']:+,}** | **{h_opt['mdd_pct']}%** |\n",
        f"> 5,000 次蒙地卡羅隨機選週三＋隨機方向置換檢定：主戰雙棲合體 `p = {h_main['mc_p_value']}`（隨機無條件對照均值 `{h_main['rand_mean_ntd']:+,}` 元）。",
    ]
    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
