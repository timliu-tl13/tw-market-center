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

TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
TXO_RAW_PATH = "data/txo_daily_raw_5y.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
WED_CHAIN_CACHE_PATH = "data/txo_wed_chain_cache.parquet"
LIVE_STATE_PATH = "data/wed_settlement_live_state.json"
OUT_REPORT_JSON = "data/wednesday_settlement_ml_v31_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TAIFEX_MIS_OPT_URL = "https://mis.taifex.com.tw/futures/api/getQuoteListOption"

TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
TXO_POINT_VALUE = 50.0
MAX_TMF_LOTS = 15

FUT_COST_PTS = 6.0
BUY_SINGLE_SLIP_PTS = 2.0     # 0DTE 突破追價買方單腿點差與手續費摩擦成本 (2.0 點 = 100 元/口)
DEBIT_2LEG_SLIP_PTS = 2.8     # 買方垂直價差 (2腳) 點差與手續費摩擦成本 (2.8 點 = 140 元/組)
SPREAD_2LEG_COST_PTS = 1.8    # 賣方垂直價差 (2腳) 摩擦成本 (點)
IC_4LEG_COST_PTS = 3.2        # 賣方四腳鐵兀鷹 (4腳) 摩擦成本 (點)

BUYER_BUDGET_PCT = 0.0050     # 週三 0DTE 買方單次風險預算 0.50% (5,000 元，適配 38,000 高點位微價外單口權利金)
BUYER_MAX_LOTS = 6            # 買方單次上限口數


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
# v3.1 核心校準：日盤 4.75 小時真實變異數時鐘 (Day-Session Variance Clock) ＋ OTM 微笑偏度
# 修正 v3.0 將日盤 Parkinson5 誤除以全日夜盤 19 小時導致 10:00 買方權利金被低估逾半之假象
# ==============================================================================
def park5_to_day_sigma_pct(spot, p5_pts):
    """
    Parkinson5 由日盤 (08:45~13:45) 高低點計得，約對應 1.58 * 日盤單日標準差。
    回傳日盤完整時段 1 標準差百分比 day_sigma_pct。
    """
    return max(0.0035, (float(p5_pts) / max(float(spot), 1000.0)) / 1.58)


def park5_to_annualized_hv(spot, p5_pts):
    return float(park5_to_day_sigma_pct(spot, p5_pts) * math.sqrt(252.0))


def bs_0dte_greeks(spot, strike, hours_left, day_sigma_pct, iv_mult=1.12, use_smile=True, is_call=True):
    """
    以台股日盤結算時鐘 (08:45 -> 13:30 共 4.75 小時) 精確計算 0DTE 選擇權定價與 Greeks：
      - 剩餘變異數比例 var_frac = min(1.05, (hours_left / 4.75) ** 0.88)
        (08:45 H=4.75 -> 100% 變異數；10:00 H=3.50 -> 76.4% 變異數 / 87.4% 標準差；11:00 H=2.50 -> 56.8% 變異數)
      - 0DTE 價外波動率微笑 (OTM Volatility Smile / Put Skew)：價外履約價帶有造市商尾部風險溢價
    """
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

    # 預估若結算順向走出 1.5 倍剩餘標準差 (倒莊單邊日) 之權利金爆發倍數
    test_move = max(140.0, base_std_rem * 1.55)
    pay_move = max(0.0, (S + test_move - K) if is_call else (K - (S - test_move)))
    explosive_mult = round(pay_move / max(1.0, px), 1)

    ann_hv_pct = round(dsig * math.sqrt(252.0) * 100.0, 1)
    ann_iv_pct = round(dsig * float(iv_mult) * smile * math.sqrt(252.0) * 100.0, 1)

    return {
        "price": round(px, 1),
        "delta": round(delta, 2),
        "gamma_100": round(gamma_100, 3),
        "theta_1h": round(theta_1h, 1),
        "explosive_mult": explosive_mult,
        "std_rem_pts": round(eff_std, 0),
        "ann_hv_pct": ann_hv_pct,
        "ann_iv_pct": ann_iv_pct,
    }


def bs_0dte_price(spot, strike, p5_pts, hours_left=3.5, is_call=True, iv_mult=1.10, use_smile=True):
    dsig = park5_to_day_sigma_pct(spot, p5_pts)
    return bs_0dte_greeks(spot, strike, hours_left, dsig, iv_mult=iv_mult, use_smile=use_smile, is_call=is_call)["price"]


def invert_0dte_iv_mult(mkt_price, spot, strike, hours_left, day_sigma_pct, is_call=True):
    """由市場實際成交價反推當下市場隱波相對於日盤歷史波幅之真實溢價倍數 (iv_mult = IV / HV)"""
    intrinsic = max(0.0, (spot - strike) if is_call else (strike - spot))
    target = float(mkt_price)
    if target <= intrinsic + 0.6:
        return 0.65
    lo_m, hi_m = 0.45, 3.20
    for _ in range(26):
        mid = 0.5 * (lo_m + hi_m)
        est = bs_0dte_greeks(spot, strike, hours_left, day_sigma_pct, iv_mult=mid, use_smile=False, is_call=is_call)["price"]
        if est > target:
            hi_m = mid
        else:
            lo_m = mid
    return round(0.5 * (lo_m + hi_m), 3)


def fetch_taifex_live_txo_quotes():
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
    """
    v3.1 強化：若既有 txo_daily_raw_5y.parquet 僅存收盤與 OI (缺少週三 open/high/low 實際成交價)，
    自動向 FinMind 補抓那 247 個週三之完整 OHLC 報價並寫入 txo_wed_chain_cache.parquet！
    """
    frames = []
    covered_any = set()
    covered_with_ohlc = set()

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
                        ohlc_d = norm_d[norm_d["open"] > 0]["date"].unique().tolist()
                        covered_with_ohlc.update(ohlc_d)
            except Exception:
                pass

    wed_set = wed_only_dates_set or set()
    missing_dates = sorted((target_dates_set - covered_any) | (wed_set - covered_with_ohlc))
    if missing_dates:
        test_d = missing_dates[-1]
        probe_df = normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=test_d, end_date=test_d))
        if not probe_df.empty and (probe_df["open"] > 0).any():
            print(f"📥 從 FinMind 補齊週三 TXO 完整開高低收報價 ({len(missing_dates)} 天)...")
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

    # 排序確保含有真實 open > 0 的紀錄優先保留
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

    # 若週二盤後有收盤價 close > 0，同步反推週二收盤隱波溢價比作為備援基準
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
    """優先由週三 08:45 真實開盤價反推市場 IV/HV 溢價比；若缺 open 則用週二收盤 IV + VIX 變化校準"""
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
        if len(w1m) < 120:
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

        t5_post = after_1001["t5"].astype(str)
        mins_post = t5_post.str.slice(0, 2).astype(int) * 60 + t5_post.str.slice(3, 5).astype(int)
        hrs_left_arr = np.maximum(0.05, (13 * 60 + 30 - mins_post.to_numpy(float)) / 60.0)

        wed_1m_after10[d_wed] = {
            "op_1001": float(after_1001.iloc[0]["open"]),
            "hi_post10": float(after_1001["max"].max()),
            "lo_post10": float(after_1001["min"].min()),
            "op_arr": after_1001["open"].to_numpy(float),
            "hi_arr": after_1001["max"].to_numpy(float),
            "lo_arr": after_1001["min"].to_numpy(float),
            "hrs_left_arr": hrs_left_arr,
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


def _sim_single_0dte_buyer_trade(
    px10_spot, opt_settle, p_post, eff_b, strike_k, is_call, day_sigma_pct, entry_iv_mult,
    day_opt_quote=None, scale_out_3x=False, sell_cap_strike=None, budget_ntd=5000.0
):
    """
    以日盤 4.75h 真實變異數時鐘 + 價外微笑 + 突破時段隱波膨脹模擬 10:00 買進 0DTE 選擇權：
      - 若單口權利金超過 budget_ntd，嚴格按比例或拒絕過度槓桿 (不偷吃超額預算！)
    """
    fair_10 = bs_0dte_greeks(px10_spot, strike_k, 3.5, day_sigma_pct, iv_mult=entry_iv_mult, use_smile=True, is_call=is_call)["price"]
    if day_opt_quote and day_opt_quote.get("low", 0) > 0:
        fair_10 = max(fair_10, float(day_opt_quote["low"]) + 1.0)
    if day_opt_quote and day_opt_quote.get("high", 0) > 0:
        # 10:00 成交價亦不可能超過當日全日最高價
        fair_10 = min(fair_10, max(float(day_opt_quote["low"]) + 1.0, float(day_opt_quote["high"]) * 0.92))

    if sell_cap_strike is not None:
        short_10 = bs_0dte_greeks(px10_spot, sell_cap_strike, 3.5, day_sigma_pct, iv_mult=entry_iv_mult * 0.97, use_smile=True, is_call=is_call)["price"]
        entry_cost_pts = max(6.0, (fair_10 - short_10) + DEBIT_2LEG_SLIP_PTS)
        settle_val = (
            max(0.0, (opt_settle - strike_k) if is_call else (strike_k - opt_settle))
            - max(0.0, (opt_settle - sell_cap_strike) if is_call else (sell_cap_strike - opt_settle))
        )
    else:
        entry_cost_pts = max(4.5, fair_10 + BUY_SINGLE_SLIP_PTS)
        settle_val = max(0.0, (opt_settle - strike_k) if is_call else (strike_k - opt_settle))

    cost_per_lot_ntd = entry_cost_pts * TXO_POINT_VALUE
    # 嚴格預算公平性：若單口權利金 > budget_ntd * 1.4 (如極高點位買價平)，最多只准下 1 口，且真實記錄超支風險；一般微價外按 floor(budget / cost) 下單
    if cost_per_lot_ntd > budget_ntd:
        lots = 1
    else:
        lots = max(1, min(BUYER_MAX_LOTS, int(budget_ntd // max(250.0, cost_per_lot_ntd))))

    hit_3x = False
    if scale_out_3x and (sell_cap_strike is None) and p_post is not None:
        target_3x_pts = 3.0 * entry_cost_pts
        spot_ext_arr = (p_post["hi_arr"] - eff_b) if is_call else (p_post["lo_arr"] - eff_b)
        hrs_arr = p_post["hrs_left_arr"]
        max_intr_post10 = float(np.max(spot_ext_arr - strike_k)) if is_call else float(np.max(strike_k - spot_ext_arr))
        if max_intr_post10 >= 2.0 * entry_cost_pts:
            for sp_m, h_m in zip(spot_ext_arr[::3], hrs_arr[::3]):
                if h_m <= 0.40:
                    break
                v_m = bs_0dte_greeks(float(sp_m), strike_k, float(h_m), day_sigma_pct, iv_mult=entry_iv_mult, use_smile=True, is_call=is_call)["price"]
                if day_opt_quote and day_opt_quote.get("high", 0) > 0:
                    v_m = min(v_m, float(day_opt_quote["high"]))
                if v_m >= target_3x_pts:
                    hit_3x = True
                    break

    if hit_3x:
        avg_exit_pts = 0.5 * (3.0 * entry_cost_pts - 1.0) + 0.5 * settle_val
    else:
        avg_exit_pts = settle_val

    net_pts_per_lot = avg_exit_pts - entry_cost_pts
    net_ntd = round(float(net_pts_per_lot * TXO_POINT_VALUE * lots), 0)
    gross_mult = round(float(avg_exit_pts / max(0.5, entry_cost_pts)), 2)
    return {
        "entry_pts": round(entry_cost_pts, 1),
        "exit_pts": round(avg_exit_pts, 1),
        "lots": lots,
        "spent_ntd": int(round(cost_per_lot_ntd * lots)),
        "net_ntd": int(net_ntd),
        "mult": gross_mult,
        "hit_3x": hit_3x,
    }


def evaluate_buyer_vs_seller_vs_futures(oos, wed_1m_after10, wed_opt_quotes):
    """
    v3.1 真實物理時鐘 A/B 對決：
      - B0: 每週三 10:00 無腦雙買微價外勒式 (測謊對照組：真實波動率時鐘下必因 IV 溢價與 Theta 呈現虧損或低 PF)
      - B1: 10:00 穿牆買『近價平』(0.18*P5, |Delta|~0.36)
      - B2: 10:00 穿牆買『微價外甜蜜區』(0.48*P5, |Delta|~0.19・全抱結算)
      - B3: 10:00 穿牆買『深價外樂透區』(0.68*P5, |Delta|~0.11・全抱結算)
      - B4: 10:00 穿牆微價外 (0.48*P5) ＋ 防買貴 IV 轉垂直價差 (entry_iv_mult > 1.32) ＋ 翻3倍平半倉 (穩健版)
      - B5: 10:00 穿牆微價外 (0.48*P5) ＋ 防買貴 IV 轉垂直價差 (entry_iv_mult > 1.32) ＋ 全抱結算 (暴擊版)
      - F10: 同等 0.50% (5,000元) 風險預算微台順勢單
      - S10: 未穿牆純週選賣方收租 (真實日盤時鐘權利金・避開月結算)
    """
    n_oos = len(oos)
    tr_blind, tr_b1, tr_b2, tr_b3, tr_b4, tr_b5, tr_fut, tr_sell = [], [], [], [], [], [], [], []
    iv_guard_triggered_cnt = 0

    for idx_o, r in oos.iterrows():
        d_wed = str(r["wed_date"])
        p5 = float(r["p5"])
        eff_b = float(r["eff_basis"])
        px10_tx = float(r["px_1000"])
        px10_spot = px10_tx - eff_b
        hi10_spot = float(r["hi_1000"]) - eff_b
        lo10_spot = float(r["lo_1000"]) - eff_b
        opt_settle = float(r["opt_settle"])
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

        # 10:00 急殺/急拉穿牆時，造市商會隨早盤振幅動態拉高隱波 (Momentum IV Surge)
        surge_add = max(0.0, (abs(morn_ret_p5) - 0.20) * 0.35)
        entry_iv_m = round(max(1.08, base_iv_m * 1.04 + surge_add), 3)

        # 對照組 B0：每週三 10:00 無腦雙買 0.48*P5 微價外勒式 (各 2,500 元)
        k_bl_c = round_to_strike(px10_spot + 0.48 * p5, step_k, "ceil")
        k_bl_p = round_to_strike(px10_spot - 0.48 * p5, step_k, "floor")
        rc0 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_bl_c, True, dsig, entry_iv_m, q_day.get(("C", k_bl_c)), False, None, 2500.0)
        rp0 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_bl_p, False, dsig, entry_iv_m, q_day.get(("P", k_bl_p)), False, None, 2500.0)
        tr_blind.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, "net_ntd": rc0["net_ntd"] + rp0["net_ntd"], "mult": max(rc0["mult"], rp0["mult"])})

        bear_trend_10 = (morn_ret_p5 <= -0.22 and vwap_dev_p5 <= -0.06) or (wall_br10 <= -0.05)
        bull_trend_10 = (morn_ret_p5 >= 0.22 and vwap_dev_p5 >= 0.06) or (wall_br10 >= 0.05)
        calm_pin_10 = (not bear_trend_10) and (not bull_trend_10) and (morn_rng_p5 <= 0.60)

        wall_squeeze_long = bull_trend_10 and (wall_br10 >= 0.05) and (ml_rem_p5 > 0.03)
        wall_squeeze_short = bear_trend_10 and (wall_br10 <= -0.05) and (ml_rem_p5 < -0.03)

        if wall_squeeze_long or wall_squeeze_short:
            is_call = bool(wall_squeeze_long)
            d_sign = 1 if is_call else -1
            cp_c = "C" if is_call else "P"
            budget = ACCOUNT_EQUITY * BUYER_BUDGET_PCT  # 5,000 元

            # B1: 近價平 (0.18 * P5, |Delta| ~ 0.36)
            k_b1 = round_to_strike(px10_spot + 0.18 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.18 * p5, step_k, "floor")
            r1 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_b1, is_call, dsig, entry_iv_m, q_day.get((cp_c, k_b1)), False, None, budget)
            tr_b1.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, **r1})

            # B2: 微價外甜蜜區 (0.48 * P5, |Delta| ~ 0.19)
            k_b2 = round_to_strike(px10_spot + 0.48 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.48 * p5, step_k, "floor")
            if k_b2 == k_b1:
                k_b2 = k_b1 + (step_k if is_call else -step_k)
            r2 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_b2, is_call, dsig, entry_iv_m, q_day.get((cp_c, k_b2)), False, None, budget)
            tr_b2.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, **r2})

            # B3: 深價外樂透區 (0.68 * P5, |Delta| ~ 0.11)
            k_b3 = round_to_strike(px10_spot + 0.68 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.68 * p5, step_k, "floor")
            if abs(k_b3 - k_b2) < step_k:
                k_b3 = k_b2 + (step_k if is_call else -step_k)
            r3 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_b3, is_call, dsig, entry_iv_m, q_day.get((cp_c, k_b3)), False, None, budget)
            tr_b3.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, **r3})

            # 防買貴 IV 濾網：若當下隱波溢價比 entry_iv_m > 1.32，自動加賣 0.90*P5 遠價外組垂直價差 (Debit Spread) 抗殺隱波
            cap_k = None
            if entry_iv_m > 1.32:
                iv_guard_triggered_cnt += 1
                cap_k = round_to_strike(px10_spot + 0.90 * p5, step_k, "ceil") if is_call else round_to_strike(px10_spot - 0.90 * p5, step_k, "floor")
                if abs(cap_k - k_b2) < 2 * step_k:
                    cap_k = k_b2 + (2 * step_k if is_call else -2 * step_k)

            r4 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_b2, is_call, dsig, entry_iv_m, q_day.get((cp_c, k_b2)), True, cap_k, budget)
            tr_b4.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, "used_debit": cap_k is not None, **r4})

            r5 = _sim_single_0dte_buyer_trade(px10_spot, opt_settle, p_post, eff_b, k_b2, is_call, dsig, entry_iv_m, q_day.get((cp_c, k_b2)), False, cap_k, budget)
            tr_b5.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, "used_debit": cap_k is not None, **r5})

            # F10: 同等 5,000 元風險預算微台順勢單
            sl_pts = round(float(np.clip(0.38 * p5, 65.0, 500.0)), 0)
            lots_f = max(1, min(MAX_TMF_LOTS, int(budget // (sl_pts * TMF_POINT_VALUE))))
            en_p = p_post["op_1001"]
            cur_sl, best_p, raw_f = sl_pts, 0.0, None
            for hi_b, lo_b in zip(p_post["hi_arr"], p_post["lo_arr"]):
                worst = (lo_b - en_p) if d_sign == 1 else (en_p - hi_b)
                peak = (hi_b - en_p) if d_sign == 1 else (en_p - lo_b)
                if worst <= -cur_sl:
                    raw_f = -cur_sl
                    break
                if peak > best_p:
                    best_p = peak
                if best_p >= 1.15 * sl_pts:
                    cur_sl = min(cur_sl, -10.0)
            if raw_f is None:
                raw_f = d_sign * (float(r["tx_settle"]) - en_p)
            net_f_ntd = round((raw_f - FUT_COST_PTS) * TMF_POINT_VALUE * lots_f, 0)
            tr_fut.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": is_monthly, "net_ntd": int(net_f_ntd), "mult": round(max(0.0, 1.0 + net_f_ntd / max(1.0, sl_pts * 10.0 * lots_f)), 2)})

        elif is_monthly == 0:
            # 純週選日賣方安全側收租 (距離拉開至 ~0.68~0.75 * P5，對齊真實日盤時鐘 ~12%~15% Delta 安全賣方區！)
            post_hi_spot = p_post["hi_post10"] - eff_b
            post_lo_spot = p_post["lo_post10"] - eff_b
            wing_w = 200.0
            sell_iv = max(1.02, base_iv_m * 0.98)
            if bear_trend_10:
                k_sc = round_to_strike(max(hi10_spot + 0.30 * p5, px10_spot + 0.68 * p5), step_k, "ceil")
                k_lc = k_sc + wing_w
                credit = max(7.0, bs_0dte_price(px10_spot, k_sc, p5, 3.5, True, sell_iv) - bs_0dte_price(px10_spot, k_lc, p5, 3.5, True, sell_iv))
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(5, int((ACCOUNT_EQUITY * 0.0060) // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, opt_settle - k_sc) - max(0.0, opt_settle - k_lc)
                raw_pts = min(credit - payout, -min(max_risk, 1.45 * credit)) if post_hi_spot >= k_sc + 0.60 * wing_w else (credit - payout)
                tr_sell.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "net_ntd": int(round((raw_pts - SPREAD_2LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})
            elif bull_trend_10:
                k_sp = round_to_strike(min(lo10_spot - 0.30 * p5, px10_spot - 0.68 * p5), step_k, "floor")
                k_lp = k_sp - wing_w
                credit = max(7.0, bs_0dte_price(px10_spot, k_sp, p5, 3.5, False, sell_iv) - bs_0dte_price(px10_spot, k_lp, p5, 3.5, False, sell_iv))
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(5, int((ACCOUNT_EQUITY * 0.0060) // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, k_sp - opt_settle) - max(0.0, k_lp - opt_settle)
                raw_pts = min(credit - payout, -min(max_risk, 1.45 * credit)) if post_lo_spot <= k_sp - 0.60 * wing_w else (credit - payout)
                tr_sell.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "net_ntd": int(round((raw_pts - SPREAD_2LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})
            elif calm_pin_10:
                k_sc = round_to_strike(max(hi10_spot + 0.42 * p5, px10_spot + 0.72 * p5), step_k, "ceil")
                k_sp = round_to_strike(min(lo10_spot - 0.42 * p5, px10_spot - 0.72 * p5), step_k, "floor")
                k_lc, k_lp = k_sc + wing_w, k_sp - wing_w
                credit = (
                    max(6.0, bs_0dte_price(px10_spot, k_sc, p5, 3.5, True, sell_iv) - bs_0dte_price(px10_spot, k_lc, p5, 3.5, True, sell_iv))
                    + max(6.0, bs_0dte_price(px10_spot, k_sp, p5, 3.5, False, sell_iv) - bs_0dte_price(px10_spot, k_lp, p5, 3.5, False, sell_iv))
                )
                max_risk = max(40.0, wing_w - credit)
                sets = max(1, min(4, int((ACCOUNT_EQUITY * 0.0060) // (max_risk * TXO_POINT_VALUE))))
                payout = max(0.0, opt_settle - k_sc) - max(0.0, opt_settle - k_lc) + max(0.0, k_sp - opt_settle) - max(0.0, k_lp - opt_settle)
                raw_pts = min(credit - payout, -min(max_risk, 1.40 * credit)) if ((post_hi_spot >= k_sc + 0.60 * wing_w) or (post_lo_spot <= k_sp - 0.60 * wing_w)) else (credit - payout)
                tr_sell.append({"wed_date": d_wed, "oos_idx": idx_o, "is_monthly": 0, "net_ntd": int(round((raw_pts - IC_4LEG_COST_PTS) * TXO_POINT_VALUE * sets)), "mult": 1.0})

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

    return {
        "iv_guard_triggered_count": iv_guard_triggered_cnt,
        "B0_blind_strangle": _summarize(tr_blind),
        "B1_near_atm_buyer": _summarize(tr_b1),
        "B2_sweet_otm_buyer": _summarize(tr_b2),
        "B3_deep_otm_buyer": _summarize(tr_b3),
        "B4_smart_otm_3x_iv_guard": _summarize(tr_b4),
        "B5_explosive_otm_hold_iv_guard": _summarize(tr_b5),
        "F10_equal_risk_tmf": _summarize(tr_fut),
        "S10_pure_weekly_seller": _summarize(tr_sell),
        "ALL_STAR_HYBRID_B5_S10": _summarize(tr_b5 + tr_sell),
    }


def build_option_recommendation_card(spot_now, p5, hours_left, is_monthly, mode_tag, is_call_dir=True, hi_so_far=None, lo_so_far=None, live_quotes=None):
    step_k = calc_strike_step(spot_now)
    dsig = park5_to_day_sigma_pct(spot_now, p5)
    live_quotes = live_quotes or {}

    if mode_tag == "BUYER_SQUEEZE":
        cp_c = "C" if is_call_dir else "P"
        cp_name = "Call (買權)" if is_call_dir else "Put (賣權)"
        # 真實日盤變異數時鐘下，0.48 * P5 對應 |Delta| ~ 0.18~0.22 的高 Gamma 爆發微價外甜蜜區！
        k_otm = round_to_strike(spot_now + 0.48 * p5, step_k, "ceil") if is_call_dir else round_to_strike(spot_now - 0.48 * p5, step_k, "floor")
        k_atm = round_to_strike(spot_now, step_k, "nearest")
        if k_otm == k_atm:
            k_otm = k_atm + (step_k if is_call_dir else -step_k)
        k_cap = round_to_strike(spot_now + 0.90 * p5, step_k, "ceil") if is_call_dir else round_to_strike(spot_now - 0.90 * p5, step_k, "floor")
        if abs(k_cap - k_otm) < 2 * step_k:
            k_cap = k_otm + (2 * step_k if is_call_dir else -2 * step_k)

        g_fair = bs_0dte_greeks(spot_now, k_otm, hours_left, dsig, iv_mult=1.12, use_smile=True, is_call=is_call_dir)
        fair_px = g_fair["price"]
        max_pay_px = round(max(fair_px + 5.0, fair_px * 1.25), 1)
        otm_dist = abs(int(round(k_otm - spot_now)))

        q_live = live_quotes.get((cp_c, float(k_otm)))
        if q_live and q_live["ask"] > 0:
            mkt_p = q_live["ask"]
            iv_m_live = invert_0dte_iv_mult(mkt_p, spot_now, k_otm, hours_left, dsig, is_call=is_call_dir)
            mkt_iv_pct = round(g_fair["ann_hv_pct"] * iv_m_live, 1)
            if iv_m_live <= 1.20:
                iv_badge = f"🟢 隱波划算 (市價 {mkt_p}點｜IV {mkt_iv_pct}% vs HV {g_fair['ann_hv_pct']}%) ➔ 可直接單買！"
            elif iv_m_live <= 1.35:
                iv_badge = f"🟡 隱波合理偏高 (市價 {mkt_p}點｜IV/HV={iv_m_live:.2f}x) ➔ 請掛限價 ≤{max_pay_px}點 勿追市價"
            else:
                iv_badge = f"🔴 隱波過貴警戒 (市價 {mkt_p}點 > 上限 {max_pay_px}點｜IV溢價 {(iv_m_live-1)*100:.0f}%) ➔ 禁單買！改組下方價差單抗殺IV"
            ref_entry = min(mkt_p, max_pay_px)
        else:
            iv_badge = f"📐 日盤歷史波幅 HV={g_fair['ann_hv_pct']}% / 含偏度合理 IV={g_fair['ann_iv_pct']}%（下單軟體若報價 ＞ <b>{max_pay_px}點</b> 代表隱波過貴，請改組價差單！）"
            ref_entry = fair_px

        budget_ntd = ACCOUNT_EQUITY * BUYER_BUDGET_PCT
        lots_rec = 1 if (ref_entry * TXO_POINT_VALUE > budget_ntd) else max(1, min(BUYER_MAX_LOTS, int(budget_ntd // max(250.0, ref_entry * TXO_POINT_VALUE))))
        be_settle = round(k_otm + ref_entry) if is_call_dir else round(k_otm - ref_entry)
        tp_3x_fair = round(ref_entry * 3.0)
        tp_3x_max = round(max_pay_px * 3.0)
        tp_txt = f"約 {tp_3x_fair} 點" if tp_3x_fair == tp_3x_max else f"約 {tp_3x_fair}~{tp_3x_max} 點"

        return (
            f"🎰 <b>【最推薦選擇權：0DTE 微價外買方狙擊（Delta≈0.20 高 Gamma 甜蜜區）】</b>\n"
            f"• 推薦買進：<b><code>{int(k_otm)}</code> {cp_name}</b>（微價外 {otm_dist} 點｜建議 <b>{lots_rec} 口</b>・最大風險鎖死 ~{int(round(ref_entry*50*lots_rec)):,}元）\n"
            f"• 定價與防買貴上限：日盤時鐘合理價 <b>{fair_px} 點</b> ｜ 🚫<b>最高追價上限 {max_pay_px} 點</b>\n"
            f"• Greeks ＆ 隱波體檢：Delta <b>{g_fair['delta']:+.2f}</b> ｜ 百點Gamma <b>+{g_fair['gamma_100']:.3f}</b> ｜ 預估爆發力 <b>{g_fair['explosive_mult']}x</b> ｜ Theta <b>{g_fair['theta_1h']}點/時</b>\n"
            f"• 隱波判讀：{iv_badge}\n"
            f"• 實戰紀律：結算損益兩平 <code>{be_settle:,}</code>｜穩健派達進場價 <b>3 倍 ({tp_txt})</b> 可先平半倉鎖本金，暴擊派全抱 13:30 結算；若市價逾 {max_pay_px} 點，改組<b>垂直價差（買 {int(k_otm)}{cp_c} + 賣 {int(k_cap)}{cp_c}）</b>抵銷高隱波！"
        )

    if is_monthly:
        k_c = round_to_strike(spot_now + 0.48 * p5, step_k, "ceil")
        k_p = round_to_strike(spot_now - 0.48 * p5, step_k, "floor")
        fc = bs_0dte_greeks(spot_now, k_c, hours_left, dsig, iv_mult=1.12, use_smile=True, is_call=True)
        fp = bs_0dte_greeks(spot_now, k_p, hours_left, dsig, iv_mult=1.12, use_smile=True, is_call=False)
        return (
            f"🛑 <b>【選擇權指引：月結算轉倉觀望（禁做賣方・等穿牆才打買方）】</b>\n"
            f"• 原因：第3週三月結算外資轉倉易爆尾盤穿價（實證賣方月結算負期望值），且目前未穿牆，買方進場易遭 Theta ({fc['theta_1h']}點/時) 磨損。\n"
            f"• 預備買方埋伏單：若帶量突破 Call牆 ➔ 買 <b><code>{int(k_c)}</code> Call</b> (合理 {fc['price']}點 / 上限 <b>{round(fc['price']*1.25,1)}點</b>)；若跌破 Put牆 ➔ 買 <b><code>{int(k_p)}</code> Put</b> (合理 {fp['price']}點 / 上限 <b>{round(fp['price']*1.25,1)}點</b>)。"
        )

    hi_ref = hi_so_far if hi_so_far else spot_now + 0.15 * p5
    lo_ref = lo_so_far if lo_so_far else spot_now - 0.15 * p5
    wing_w = 200.0
    if mode_tag == "SELLER_BEAR_CALL":
        k_sc = round_to_strike(max(hi_ref + 0.30 * p5, spot_now + 0.68 * p5), step_k, "ceil")
        k_lc = k_sc + wing_w
        cred = round(max(7.0, bs_0dte_price(spot_now, k_sc, p5, hours_left, True, 1.08) - bs_0dte_price(spot_now, k_lc, p5, hours_left, True, 1.08)), 1)
        min_cred = round(max(6.0, cred * 0.78), 1)
        return (
            f"🛡️ <b>【最推薦選擇權：純週選 Bear Call 空方安全側收租（盤弱禁賣Put）】</b>\n"
            f"• 推薦組合：<b>賣出 <code>{int(k_sc)}</code> Call ＋ 買進 <code>{int(k_lc)}</code> Call</b>（上方保護翅鎖死 200 點風險）\n"
            f"• 權利金防賤賣門檻：日盤時鐘合理收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>"
        )
    if mode_tag == "SELLER_BULL_PUT":
        k_sp = round_to_strike(min(lo_ref - 0.30 * p5, spot_now - 0.68 * p5), step_k, "floor")
        k_lp = k_sp - wing_w
        cred = round(max(7.0, bs_0dte_price(spot_now, k_sp, p5, hours_left, False, 1.08) - bs_0dte_price(spot_now, k_lp, p5, hours_left, False, 1.08)), 1)
        min_cred = round(max(6.0, cred * 0.78), 1)
        return (
            f"🛡️ <b>【最推薦選擇權：純週選 Bull Put 多方安全側收租（盤強禁賣Call）】</b>\n"
            f"• 推薦組合：<b>賣出 <code>{int(k_sp)}</code> Put ＋ 買進 <code>{int(k_lp)}</code> Put</b>（下方保護翅鎖死 200 點風險）\n"
            f"• 權利金防賤賣門檻：日盤時鐘合理收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>"
        )

    k_sc = round_to_strike(max(hi_ref + 0.42 * p5, spot_now + 0.72 * p5), step_k, "ceil")
    k_sp = round_to_strike(min(lo_ref - 0.42 * p5, spot_now - 0.72 * p5), step_k, "floor")
    cred = round(
        max(6.0, bs_0dte_price(spot_now, k_sc, p5, hours_left, True, 1.08) - bs_0dte_price(spot_now, k_sc + wing_w, p5, hours_left, True, 1.08))
        + max(6.0, bs_0dte_price(spot_now, k_sp, p5, hours_left, False, 1.08) - bs_0dte_price(spot_now, k_sp - wing_w, p5, hours_left, False, 1.08)),
        1,
    )
    min_cred = round(max(10.0, cred * 0.78), 1)
    return (
        f"🛡️ <b>【最推薦選擇權：純週選 0DTE 鐵兀鷹雙賣收租（⚠️死水盤禁追買方防Theta歸零）】</b>\n"
        f"• 推薦組合：<b>賣 <code>{int(k_sp)}</code>P / 買 <code>{int(k_sp-wing_w)}</code>P ＋ 賣 <code>{int(k_sc)}</code>C / 買 <code>{int(k_sc+wing_w)}</code>C</b>\n"
        f"• 權利金防賤賣門檻：日盤時鐘合計收租 <b>{cred} 點</b> ｜ 🚫<b>最低收租門檻 ≥ {min_cred} 點</b>（抱至 13:30 現金結算收乾時間價值）"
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

    wd = now_tw.weekday()
    last_hist = ds.iloc[-1]
    p5 = float(last_hist["p5"])
    force_send = ("--force" in sys.argv)

    state = {}
    if os.path.exists(LIVE_STATE_PATH):
        try:
            with open(LIVE_STATE_PATH, "r", encoding="utf-8") as f:
                state = json.load(f)
        except Exception:
            state = {}
    sent_slots = set(state.get("sent_slots", []))
    slot_key = f"{now_tw.strftime('%Y-%m-%d')}_{slot}"
    if (not force_send) and (slot in ("tue_night", "wed_1000", "wed_1100")) and (slot_key in sent_slots):
        print(f"⏭️ 時段 {slot_key} 已推播過，自動去重靜音略過。")
        return

    if wd == 1 or (wd != 2 and "--tue-preview" in sys.argv):
        today_s = now_tw.strftime("%Y-%m-%d")
        f_df = finmind_get("TaiwanFuturesDaily", data_id="TX", start_date=(now_tw - timedelta(days=10)).strftime("%Y-%m-%d"), end_date=today_s)
        sp_df = finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=(now_tw - timedelta(days=10)).strftime("%Y-%m-%d"), end_date=today_s)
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
        k_buy_c = round_to_strike(ch["call_wall"] + 0.42 * p5, step_k, "ceil")
        k_buy_p = round_to_strike(ch["put_wall"] - 0.42 * p5, step_k, "floor")
        fc_10 = bs_0dte_greeks(ch["call_wall"] + 0.05 * p5, k_buy_c, 3.5, dsig_t, iv_mult=1.15, use_smile=True, is_call=True)
        fp_10 = bs_0dte_greeks(ch["put_wall"] - 0.05 * p5, k_buy_p, 3.5, dsig_t, iv_mult=1.15, use_smile=True, is_call=False)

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

        msg = (
            f"🎯 <b>【週二盤後預告｜明日週三 ({state['wed_date']}) 結算初估 ＆ 選擇權劇本】</b>\n"
            f"👉 <b>初始預估結算：台指 <code>{est_tx:,}</code> / 現貨 <code>{est_spot:,}</code></b>（核心區間 <code>±{band}</code> 點）\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"• 到期合約：<code>{ch['exp_contract']}</code>（{'月結算日・禁做賣方' if is_m else '純週選日・雙棲皆宜'}｜P5={p5:.0f}點 / HV={fc_10['ann_hv_pct']}%）\n"
            f"• 近端實戰雙牆：<b>Put支撐牆 {ch['put_wall']:,.0f} ～ Call壓力牆 {ch['call_wall']:,.0f}</b>（近端MaxPain <b>{ch['max_pain']:,.0f}</b>）\n"
            f"🎰 <b>明日 10:00 穿牆買方微價外預備單（勿在 08:45 高隱波盲買）</b>：\n"
            f"  ├ 若 10:00 突破 Call牆 <code>{ch['call_wall']:,.0f}</code> ➔ 鎖定買進 <b><code>{int(k_buy_c)}</code> Call</b>（合理 ~{fc_10['price']}點 / 🚫追價上限 <b>{round(fc_10['price']*1.25,1)}點</b>）\n"
            f"  └ 若 10:00 跌破 Put牆 <code>{ch['put_wall']:,.0f}</code> ➔ 鎖定買進 <b><code>{int(k_buy_p)}</code> Put</b>（合理 ~{fp_10['price']}點 / 🚫追價上限 <b>{round(fp_10['price']*1.25,1)}點</b>）"
        )
        print(msg)
        send_tg(msg)

    elif wd == 2 and tgn is not None and hasattr(tgn, "fetch_taifex_tx_intraday"):
        tx_q = tgn.fetch_taifex_tx_intraday(expected_trade_date=now_tw.strftime("%Y-%m-%d"))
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

        live_opt_q = fetch_taifex_live_txo_quotes()

        squeeze_long = (morn_ret_p5 >= 0.22 and cur_p > vwap_est) and (w_br >= 0.05) and (rem_p5_pred > 0.03)
        squeeze_short = (morn_ret_p5 <= -0.22 and cur_p < vwap_est) and (w_br <= -0.05) and (rem_p5_pred < -0.03)

        if squeeze_long or squeeze_short:
            opt_card = build_option_recommendation_card(spot_now, p5, hrs_left, is_m_today, "BUYER_SQUEEZE", is_call_dir=squeeze_long, live_quotes=live_opt_q)
        elif is_m_today:
            opt_card = build_option_recommendation_card(spot_now, p5, hrs_left, True, "MONTHLY_WAIT", live_quotes=live_opt_q)
        elif morn_ret_p5 <= -0.22 and cur_p < vwap_est:
            opt_card = build_option_recommendation_card(spot_now, p5, hrs_left, False, "SELLER_BEAR_CALL", hi_so_far=hi_p - eff_b, lo_so_far=lo_p - eff_b, live_quotes=live_opt_q)
        elif morn_ret_p5 >= 0.22 and cur_p > vwap_est:
            opt_card = build_option_recommendation_card(spot_now, p5, hrs_left, False, "SELLER_BULL_PUT", hi_so_far=hi_p - eff_b, lo_so_far=lo_p - eff_b, live_quotes=live_opt_q)
        else:
            opt_card = build_option_recommendation_card(spot_now, p5, hrs_left, False, "SELLER_IC", hi_so_far=hi_p - eff_b, lo_so_far=lo_p - eff_b, live_quotes=live_opt_q)

        sent_slots.add(slot_key)
        state["sent_slots"] = sorted(list(sent_slots))[-15:]
        if st_key == "S2_WED_1000":
            state["px_1000"] = cur_p
        os.makedirs("data", exist_ok=True)
        with open(LIVE_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)

        hhmm = now_tw.strftime("%H:%M")
        exp_c_lbl = state.get("exp_contract", "當週TXO")
        msg = (
            f"⏱️ <b>【週三 {hhmm} 盤中動態重估｜{exp_c_lbl} 結算落點 ＆ 選擇權最佳策略】</b>\n"
            f"👉 <b>最新預估結算：台指 <code>{new_est_tx:,}</code> / 現貨 <code>{new_est_spot:,}</code></b>{diff_txt}｜區間 <code>±{band}</code> 點\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"{opt_card}\n"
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

    stage_mae = {
        st_code: round(float(np.mean(np.abs(oos["tx_settle"] - oos[f"{st_code}_pred_tx"]))), 1)
        for st_code, *_ in STAGE_SPECS
    }
    ohlc_cov = round(float(oos["has_real_opt_ohlc"].mean() * 100.0), 1)
    ab = evaluate_buyer_vs_seller_vs_futures(oos, wed_1m_after10, wed_opt_quotes)
    b0 = ab["B0_blind_strangle"]
    b1 = ab["B1_near_atm_buyer"]
    b2 = ab["B2_sweet_otm_buyer"]
    b3 = ab["B3_deep_otm_buyer"]
    b4 = ab["B4_smart_otm_3x_iv_guard"]
    b5 = ab["B5_explosive_otm_hold_iv_guard"]
    f10 = ab["F10_equal_risk_tmf"]
    s10 = ab["S10_pure_weekly_seller"]
    hyb = ab["ALL_STAR_HYBRID_B5_S10"]
    iv_cnt = ab["iv_guard_triggered_count"]

    lw = oos.iloc[-1]
    lw_spot10 = float(lw["px_1000"]) - float(lw["eff_basis"])
    lw_sqz_l = (float(lw["s2_morn_ret_p5"]) >= 0.22 and float(lw["s2_vwap_dev_p5"]) >= -0.06) and float(lw["s2_wall_breach"]) >= 0.05
    lw_sqz_s = (float(lw["s2_morn_ret_p5"]) <= -0.22 and float(lw["s2_vwap_dev_p5"]) <= -0.06) or float(lw["s2_wall_breach"]) <= -0.05
    demo_card = build_option_recommendation_card(
        lw_spot10, float(lw["p5"]), 3.5, bool(lw["is_monthly"]),
        "BUYER_SQUEEZE" if (lw_sqz_l or lw_sqz_s) else "SELLER_IC",
        is_call_dir=lw_sqz_l,
    )

    report = {
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "oos_period": f"{oos['wed_date'].iloc[0]} ~ {oos['wed_date'].iloc[-1]}",
        "oos_wednesdays": int(len(oos)),
        "real_opt_ohlc_coverage_pct": ohlc_cov,
        "progressive_mae_pts": stage_mae,
        "buyer_seller_futures_ab": ab,
    }
    os.makedirs("data", exist_ok=True)
    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    tg_lines = [
        "🎰 <b>【週三結算 ML v3.1｜日盤 4.75h 真實變異數時鐘校準 ＆ 選擇權買賣方去水分實證】</b>",
        f"👉 <b>測謊對照組校準通過：B0 無腦雙買由虛胖轉為真實 {b0['total_ntd']:+,}元 (PF {b0['pf']})</b>",
        f"👉 <b>同風險(5,000元)穿牆對決：微價外買方暴擊版 B5 {b5['total_ntd']:+,}元 (PF {b5['pf']} / 最高 {b5['max_mult']}x)｜穩健版 B4 {b4['total_ntd']:+,}元 (PF {b4['pf']})｜微台順勢 F10 {f10['total_ntd']:+,}元 (PF {f10['pf']})</b>",
        f"👉 <b>週三雙棲合體 (穿牆買方 B5 ＋ 未穿牆純週選賣方 S10)：總淨利 {hyb['total_ntd']:+,}元｜勝率 {hyb['win_rate']}%｜PF {hyb['pf']}｜夏普 {hyb['sharpe']}｜MDD {hyb['mdd_pct']}%</b>",
        f"🗓️ 樣本外：<code>{report['oos_period']}</code>（{len(oos)} 週｜真實TXO開高低覆蓋 {ohlc_cov}%｜高IV轉價差觸發 {iv_cnt} 次）",
        "━━━━━━━━━━━━━━━━━━",
        "🔬 <b>【一、真實日盤時鐘下 10:00 買方各 Delta 檔位 vs 微台 vs 賣方】</b>",
        f"• 🧪 <b>B0 每週無腦雙買勒式 (測謊組)</b>：{b0['trades']}筆｜勝率 {b0['win_rate']}%｜PF <b>{b0['pf']}</b>｜淨利 <b>{b0['total_ntd']:+,}元</b>",
        f"• <b>B1 穿牆買近價平 (0.18×P5, Δ≈0.36)</b>：{b1['trades']}筆｜勝率 {b1['win_rate']}%｜賺賠比 {b1['payoff']}:1｜最高 {b1['max_mult']}x｜PF <b>{b1['pf']}</b>｜淨利 <b>{b1['total_ntd']:+,}元</b>",
        f"• <b>B2 穿牆買微價外 (0.48×P5, Δ≈0.19)</b>：{b2['trades']}筆｜勝率 {b2['win_rate']}%｜賺賠比 <b>{b2['payoff']}:1</b>｜最高 <b>{b2['max_mult']}x</b>｜PF <b>{b2['pf']}</b>｜淨利 <b>{b2['total_ntd']:+,}元</b>",
        f"• <b>B3 穿牆買深價外 (0.68×P5, Δ≈0.11)</b>：{b3['trades']}筆｜勝率 {b3['win_rate']}%｜賺賠比 {b3['payoff']}:1｜最高 {b3['max_mult']}x｜PF <b>{b3['pf']}</b>｜淨利 <b>{b3['total_ntd']:+,}元</b>",
        f"• 🏆 <b>B4 微價外＋防買貴IV＋翻3倍平半倉</b>：{b4['trades']}筆｜勝率 <b>{b4['win_rate']}%</b>｜賺賠比 <b>{b4['payoff']}:1</b>｜最高 <b>{b4['max_mult']}x</b>｜PF <b>{b4['pf']}</b>｜夏普 <b>{b4['sharpe']}</b>｜淨利 <b>{b4['total_ntd']:+,}元</b>｜MDD {b4['mdd_pct']}%",
        f"• 🔥 <b>B5 微價外＋防買貴IV＋全抱結算</b>：{b5['trades']}筆｜勝率 <b>{b5['win_rate']}%</b>｜賺賠比 <b>{b5['payoff']}:1</b>｜最高 <b>{b5['max_mult']}x</b>｜PF <b>{b5['pf']}</b>｜夏普 <b>{b5['sharpe']}</b>｜淨利 <b>{b5['total_ntd']:+,}元</b>（純週選 {b5['weekly_ntd']:+,} / 月結算 {b5['monthly_ntd']:+,}）｜MDD {b5['mdd_pct']}%",
        f"• ⚖️ <b>F10 同風險(5,000元)微台順勢對照</b>：{f10['trades']}筆｜勝率 {f10['win_rate']}%｜PF <b>{f10['pf']}</b>｜淨利 <b>{f10['total_ntd']:+,}元</b>",
        f"• 🛡️ <b>S10 未穿牆純週選賣方收租(避月結算)</b>：{s10['trades']}筆｜勝率 <b>{s10['win_rate']}%</b>｜PF <b>{s10['pf']}</b>｜淨利 <b>{s10['total_ntd']:+,}元</b>",
        "━━━━━━━━━━━━━━━━━━",
        f"📲 <b>【二、校準後週三 10:00 Telegram 實戰推播預覽（以 {lw['wed_date']} 為例）】</b>",
        demo_card,
    ]
    msg = "\n".join(tg_lines)
    print(msg)
    send_tg(msg)

    md = [
        "# 🎰 週三結算 ML v3.1：日盤 4.75h 真實變異數時鐘校準 ＆ 選擇權買賣方去水分實證",
        f"- **樣本外盲測區間**：`{report['oos_period']}`（共 `{len(oos)}` 個週三｜真實 TXO 開高低報價覆蓋 `{ohlc_cov}%`｜高 IV 轉價差觸發 `{iv_cnt}` 次｜耗時 `{time.time()-t0:.1f}s`）\n",
        "## 一、真實日盤變異數時鐘下 10:00 買方 vs. 微台 vs. 賣方總表",
        "| 策略方案 | 筆數 | 勝率 | 賺賠比 | 單筆最高倍數 | PF | 夏普 | 總淨利 (NTD) | 純週選貢獻 | 月結算貢獻 | MDD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| 🧪 `B0` 每週無腦雙買勒式 (測謊對照組) | {b0['trades']} | {b0['win_rate']}% | {b0['payoff']}:1 | {b0['max_mult']}x | {b0['pf']} | {b0['sharpe']} | {b0['total_ntd']:+,} | {b0['weekly_ntd']:+,} | {b0['monthly_ntd']:+,} | {b0['mdd_pct']}% |",
        f"| `B1` 穿牆買近價平 (`0.18×P5`, Δ≈0.36) | {b1['trades']} | {b1['win_rate']}% | {b1['payoff']}:1 | {b1['max_mult']}x | {b1['pf']} | {b1['sharpe']} | {b1['total_ntd']:+,} | {b1['weekly_ntd']:+,} | {b1['monthly_ntd']:+,} | {b1['mdd_pct']}% |",
        f"| `B2` 穿牆買微價外 (`0.48×P5`, Δ≈0.19) | {b2['trades']} | {b2['win_rate']}% | {b2['payoff']}:1 | {b2['max_mult']}x | {b2['pf']} | {b2['sharpe']} | {b2['total_ntd']:+,} | {b2['weekly_ntd']:+,} | {b2['monthly_ntd']:+,} | {b2['mdd_pct']}% |",
        f"| `B3` 穿牆買深價外 (`0.68×P5`, Δ≈0.11) | {b3['trades']} | {b3['win_rate']}% | {b3['payoff']}:1 | {b3['max_mult']}x | {b3['pf']} | {b3['sharpe']} | {b3['total_ntd']:+,} | {b3['weekly_ntd']:+,} | {b3['monthly_ntd']:+,} | {b3['mdd_pct']}% |",
        f"| 🏆 **`B4` 微價外＋防買貴IV＋翻3倍平半倉** | **{b4['trades']}** | **{b4['win_rate']}%** | **{b4['payoff']}:1** | **{b4['max_mult']}x** | **{b4['pf']}** | **{b4['sharpe']}** | **{b4['total_ntd']:+,}** | **{b4['weekly_ntd']:+,}** | **{b4['monthly_ntd']:+,}** | **{b4['mdd_pct']}%** |",
        f"| 🔥 **`B5` 微價外＋防買貴IV＋全抱結算** | **{b5['trades']}** | **{b5['win_rate']}%** | **{b5['payoff']}:1** | **{b5['max_mult']}x** | **{b5['pf']}** | **{b5['sharpe']}** | **{b5['total_ntd']:+,}** | **{b5['weekly_ntd']:+,}** | **{b5['monthly_ntd']:+,}** | **{b5['mdd_pct']}%** |",
        f"| ⚖️ `F10` 同風險 (5,000元) 微台順勢 | {f10['trades']} | {f10['win_rate']}% | {f10['payoff']}:1 | {f10['max_mult']}x | {f10['pf']} | {f10['sharpe']} | {f10['total_ntd']:+,} | {f10['weekly_ntd']:+,} | {f10['monthly_ntd']:+,} | {f10['mdd_pct']}% |",
        f"| 🛡️ `S10` 未穿牆純週選賣方收租 (避月結算) | {s10['trades']} | {s10['win_rate']}% | {s10['payoff']}:1 | - | {s10['pf']} | {s10['sharpe']} | {s10['total_ntd']:+,} | {s10['weekly_ntd']:+,} | 0 | {s10['mdd_pct']}% |",
        f"| 🌟 **`HYBRID` 週三雙棲合體 (`B5` + `S10`)** | **{hyb['trades']}** | **{hyb['win_rate']}%** | **{hyb['payoff']}:1** | **{b5['max_mult']}x** | **{hyb['pf']}** | **{hyb['sharpe']}** | **{hyb['total_ntd']:+,}** | **{hyb['weekly_ntd']:+,}** | **{hyb['monthly_ntd']:+,}** | **{hyb['mdd_pct']}%** |\n",
    ]
    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
