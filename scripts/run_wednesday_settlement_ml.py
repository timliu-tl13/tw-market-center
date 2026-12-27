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
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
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
BREADTH_DAILY_PATH = getattr(dal, "BREADTH_FEAT_CACHE", "data/weight_breadth_5y.parquet")
TXO_RAW_PATH = "data/txo_daily_raw_5y.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
WED_CHAIN_CACHE_PATH = "data/txo_wed_chain_cache.parquet"
OUT_REPORT_JSON = "data/wednesday_settlement_ml_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0      # 微台每點 10 元
TXO_POINT_VALUE = 50.0      # 台指選擇權每點 50 元
MAX_TMF_LOTS = 15
FUT_COST_PTS = 6.0          # 台指期單趟摩擦成本 (點)
IC_COST_PTS = 3.0           # 週選四腳鐵兀鷹 (Iron Condor) 總滑價與手續費折合點數 (約 150 元/組)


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
    """
    將台指選擇權合約代碼轉為嚴格時間序鍵值 (YYYYMM, week_rank)：
      W1 -> 1, W2 -> 2, 月選(無後綴6碼 YYYYMM 必為第3週三) -> 3, W4 -> 4, W5 -> 5。
      排除跨式/勒式價差組合單 (含 '/' 或 '-' 字元)。
    """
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


def bs_0dte_price(spot, strike, p5_pts, hours_left=4.5, is_call=True):
    """當某履約價缺少 08:45 開盤實際成交價時，以 Parkinson5 校準之 0DTE 選擇權保守理論價備援"""
    # P5 約對應 1.6 * 日標準差 -> 年化隱波近似
    daily_sigma = max(0.004, (p5_pts / max(spot, 1000.0)) / 1.55)
    t_days = max(0.05, hours_left / 19.0)
    std_pts = max(15.0, spot * daily_sigma * math.sqrt(t_days))
    d1 = (spot - strike) / std_pts
    if is_call:
        val = (spot - strike) * norm.cdf(d1) + std_pts * norm.pdf(d1)
    else:
        val = (strike - spot) * norm.cdf(-d1) + std_pts * norm.pdf(d1)
    return max(0.5, round(float(val), 1))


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


def load_wednesday_txo_chains(target_dates_set):
    """優先載入本地 txo_daily_raw_5y / txo_wed_chain_cache，缺漏之週二/週三自動併發向 FinMind 補齊"""
    frames = []
    covered_dates = set()

    for p_cand in (TXO_RAW_PATH, WED_CHAIN_CACHE_PATH):
        if os.path.exists(p_cand):
            try:
                raw = pd.read_parquet(p_cand)
                norm_d = normalize_option_chain_df(raw)
                if not norm_d.empty:
                    norm_d = norm_d[norm_d["date"].isin(target_dates_set)]
                    if not norm_d.empty:
                        frames.append(norm_d)
                        covered_dates.update(norm_d["date"].unique().tolist())
            except Exception as e:
                print(f"⚠️ 讀取 {p_cand} 略過: {e}")

    missing_dates = sorted(target_dates_set - covered_dates)
    if missing_dates:
        # Probe 1 recent date first to verify FinMind TaiwanOptionDaily accessibility
        test_d = missing_dates[-1]
        probe_df = normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=test_d, end_date=test_d))
        if not probe_df.empty:
            print(f"📥 從 FinMind 併發補抓週二/週三 TXO 履約價選擇權鏈 ({len(missing_dates)} 個交易日)...")
            frames.append(probe_df)
            rem = [d for d in missing_dates[:-1]]

            def _fetch_one(d_str):
                return normalize_option_chain_df(finmind_get("TaiwanOptionDaily", data_id="TXO", start_date=d_str, end_date=d_str))

            with ThreadPoolExecutor(max_workers=14) as ex:
                for fut in as_completed([ex.submit(_fetch_one, d) for d in rem]):
                    r = fut.result()
                    if not r.empty:
                        frames.append(r)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True).drop_duplicates(["date", "contract_date", "cp", "strike"], keep="last").reset_index(drop=True)
    try:
        os.makedirs("data", exist_ok=True)
        combined.to_parquet(WED_CHAIN_CACHE_PATH, index=False)
    except Exception:
        pass
    return combined


def extract_expiring_chain_features(chain_day_df, spot_ref, p5_ref):
    """從週二盤後選擇權鏈自動鎖定『明日週三到期合約』，計算 Call/Put 大牆、OI 重心與莊家 Max Pain"""
    if chain_day_df is None or chain_day_df.empty:
        return None

    # 依各合約總 OI 過濾有效合約，選取時間序最早到期之合約
    by_c = chain_day_df.groupby("contract_date", as_index=False)["oi"].sum()
    by_c = by_c[by_c["oi"] >= 500].copy()
    if by_c.empty:
        return None
    by_c["rk"] = by_c["contract_date"].apply(parse_txo_contract_rank)
    by_c = by_c[by_c["rk"].notna()].sort_values("rk")
    if by_c.empty:
        return None

    exp_contract = str(by_c.iloc[0]["contract_date"])
    sub = chain_day_df[chain_day_df["contract_date"] == exp_contract].copy()
    # 聚焦距現貨 ±18% 內之有效履約價，避免極遠價外殭屍 OI 干擾
    sub = sub[(sub["strike"] >= spot_ref * 0.82) & (sub["strike"] <= spot_ref * 1.18)]
    calls = sub[(sub["cp"] == "C") & (sub["strike"] >= spot_ref - 0.5 * p5_ref)].sort_values("oi", ascending=False)
    puts = sub[(sub["cp"] == "P") & (sub["strike"] <= spot_ref + 0.5 * p5_ref)].sort_values("oi", ascending=False)
    if calls.empty or puts.empty:
        return None

    call_wall = float(calls.iloc[0]["strike"])
    put_wall = float(puts.iloc[0]["strike"])
    if call_wall <= put_wall:
        call_wall = max(call_wall, round_to_strike(spot_ref + 0.6 * p5_ref, 50.0))
        put_wall = min(put_wall, round_to_strike(spot_ref - 0.6 * p5_ref, 50.0))

    top3_c = calls.head(3)
    top3_p = puts.head(3)
    call_center = float(np.average(top3_c["strike"], weights=np.maximum(top3_c["oi"], 1.0)))
    put_center = float(np.average(top3_p["strike"], weights=np.maximum(top3_p["oi"], 1.0)))

    # 計算 Max Pain (莊家買方總履約價值最小之履約價)
    all_strikes = np.sort(sub["strike"].unique())
    c_all = sub[sub["cp"] == "C"][["strike", "oi"]].to_numpy(float)
    p_all = sub[sub["cp"] == "P"][["strike", "oi"]].to_numpy(float)
    best_k, min_payout = float(spot_ref), 1e18
    for k_cand in all_strikes:
        if k_cand < spot_ref - 2.5 * p5_ref or k_cand > spot_ref + 2.5 * p5_ref:
            continue
        c_pay = float(np.sum(c_all[:, 1] * np.maximum(0.0, k_cand - c_all[:, 0]))) if len(c_all) else 0.0
        p_pay = float(np.sum(p_all[:, 1] * np.maximum(0.0, p_all[:, 0] - k_cand))) if len(p_all) else 0.0
        if (c_pay + p_pay) < min_payout:
            min_payout = c_pay + p_pay
            best_k = float(k_cand)

    tot_c_oi = float(sub[sub["cp"] == "C"]["oi"].sum())
    tot_p_oi = float(sub[sub["cp"] == "P"]["oi"].sum())
    exp_pc_ratio = tot_p_oi / max(1.0, tot_c_oi)

    atm_band = sub[(sub["strike"] >= spot_ref - 1.25 * p5_ref) & (sub["strike"] <= spot_ref + 1.25 * p5_ref)]
    atm_c_oi = float(atm_band[atm_band["cp"] == "C"]["oi"].sum())
    atm_p_oi = float(atm_band[atm_band["cp"] == "P"]["oi"].sum())
    atm_pc_ratio = atm_p_oi / max(1.0, atm_c_oi)

    c_conc = float(calls.iloc[0]["oi"]) / max(1.0, tot_c_oi)
    p_conc = float(puts.iloc[0]["oi"]) / max(1.0, tot_p_oi)

    return {
        "exp_contract": exp_contract,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "call_center": round(call_center, 1),
        "put_center": round(put_center, 1),
        "max_pain": best_k,
        "exp_pc_ratio": round(exp_pc_ratio, 3),
        "atm_pc_ratio": round(atm_pc_ratio, 3),
        "wall_conc": round(0.5 * (c_conc + p_conc), 4),
    }


def build_5y_wednesday_dataset(start_date, m1_override=None, spot_override=None, inst_override=None, chain_override=None):
    """建構 5 年全週三結算樣本集（嚴格對齊：週二 13:45 盤後籌碼/OI牆 ＋ 週二 15:00~週三 05:00 夜盤 ➔ 預測週三 08:45~13:30 結算）"""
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
        if not os.path.exists(TX_1M_PATH):
            raise FileNotFoundError(f"找不到 {TX_1M_PATH}")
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

    # 偵測 1m 夜盤 15:00 時戳為『日曆日』或『歸屬交易日』
    op15 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = True
    if len(chk) >= 5:
        is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    end_str = str(day_ohlc["date"].max())
    taiex = spot_override if spot_override is not None else finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_str)
    spot_map = {}
    if not taiex.empty and "close" in taiex.columns:
        for _, r in taiex.iterrows():
            spot_map[str(r["date"])[:10]] = sfloat(r["close"])

    inst = inst_override if inst_override is not None else finmind_get("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_str)
    f_yi_map, inst_yi_map = {}, {}
    if not inst.empty and {"date", "buy", "sell", "name"}.issubset(set(inst.columns)):
        inst = inst.copy()
        inst["d"] = inst["date"].astype(str).str.slice(0, 10)
        inst["yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        inst_yi_map = inst.groupby("d")["yi"].sum().to_dict()
        f_yi_map = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("d")["yi"].sum().to_dict()

    txo_agg_map = {}
    if os.path.exists(TXO_FEAT_PATH):
        try:
            tf = pd.read_parquet(TXO_FEAT_PATH)
            tf["date"] = tf["date"].astype(str).str.slice(0, 10)
            txo_agg_map = tf.drop_duplicates("date").set_index("date").to_dict("index")
        except Exception:
            pass

    td_list = day_ohlc["date"].tolist()
    wed_pairs = []
    needed_chain_dates = set()
    for idx in range(20, len(td_list)):
        d_cur = td_list[idx]
        dt_c = datetime.strptime(d_cur, "%Y-%m-%d")
        if dt_c.weekday() == 2:  # Wednesday!
            d_prv = td_list[idx - 1]
            wed_pairs.append((idx, d_prv, d_cur, is_third_wednesday(dt_c)))
            needed_chain_dates.add(d_prv)
            needed_chain_dates.add(d_cur)

    chain_all = chain_override if chain_override is not None else load_wednesday_txo_chains(needed_chain_dates)
    chain_by_date = {d: grp for d, grp in chain_all.groupby("date")} if (chain_all is not None and not chain_all.empty) else {}
    m1_by_date = {d: grp for d, grp in m1.groupby("date")}

    rows = []
    wed_1m_paths = {}
    wed_opt_quotes = {}

    for idx, d_prv, d_wed, is_monthly in wed_pairs:
        prv_row = day_ohlc.iloc[idx - 1]
        cur_row = day_ohlc.iloc[idx]
        p5 = float(prv_row["park5"])
        tue_tx_cl = float(prv_row["d_cl"])
        tue_spot_cl = float(spot_map.get(d_prv) or tue_tx_cl)
        tue_basis = tue_tx_cl - tue_spot_cl

        # 擷取週三當日 08:45 ~ 13:30 1m 棒線與 13:00~13:30 結算均價
        g_wed = m1_by_date.get(d_wed)
        if g_wed is None:
            continue
        wed_day_1m = g_wed[(g_wed["t5"] >= "08:45") & (g_wed["t5"] <= "13:30")].sort_values("t5")
        if len(wed_day_1m) < 120:
            continue
        wed_op_0845 = float(wed_day_1m.iloc[0]["open"])
        wed_hi_1330 = float(wed_day_1m["max"].max())
        wed_lo_1330 = float(wed_day_1m["min"].min())
        settle_window = wed_day_1m[(wed_day_1m["t5"] >= "13:00") & (wed_day_1m["t5"] <= "13:30")]
        if len(settle_window) < 10:
            continue
        tx_settle_1330 = float(settle_window["close"].mean())
        tx_cl_1330 = float(settle_window.iloc[-1]["close"])

        # 重建週選現金結算基準價 (TAIEX Spot 13:00~13:30 平均價，消除除權息逆價差失真)
        wed_spot_cl = float(spot_map.get(d_wed) or (tx_cl_1330 - (0.0 if is_monthly else tue_basis)))
        opt_settle_1330 = wed_spot_cl + (tx_settle_1330 - tx_cl_1330)

        # 擷取週二 15:00 ~ 週三 05:00 夜盤 1m 軌跡 (嚴格在週三 08:45 前確立)
        if is_cal_ts:
            g_prv = m1_by_date.get(d_prv, pd.DataFrame())
            aft = g_prv[g_prv["t5"] >= "15:00"] if not g_prv.empty else pd.DataFrame()
            # 涵蓋跨假日時中間日期至 d_wed 05:00
            morn_list = []
            dt_it = datetime.strptime(d_prv, "%Y-%m-%d") + timedelta(days=1)
            dt_end = datetime.strptime(d_wed, "%Y-%m-%d")
            while dt_it <= dt_end:
                gm = m1_by_date.get(dt_it.strftime("%Y-%m-%d"))
                if gm is not None:
                    morn_list.append(gm[gm["t5"] <= "05:00"])
                dt_it += timedelta(days=1)
            night_1m = pd.concat([aft] + morn_list, ignore_index=True) if (not aft.empty or morn_list) else pd.DataFrame()
        else:
            night_1m = pd.concat([g_wed[g_wed["t5"] >= "15:00"], g_wed[g_wed["t5"] <= "05:00"]], ignore_index=True)

        if len(night_1m) >= 20:
            n_hi = float(night_1m["max"].max())
            n_lo = float(night_1m["min"].min())
            n_cl = float(night_1m.iloc[-1]["close"])
            late_sub = night_1m[(night_1m["t5"] >= "02:00") & (night_1m["t5"] <= "05:00")]
            late_mom = (n_cl - float(late_sub.iloc[0]["open"])) if len(late_sub) >= 5 else 0.0
        else:
            n_cl = wed_op_0845
            n_hi = max(tue_tx_cl, wed_op_0845) + 0.15 * p5
            n_lo = min(tue_tx_cl, wed_op_0845) - 0.15 * p5
            late_mom = 0.0

        implied_spot_0500 = n_cl - (0.0 if is_monthly else tue_basis)
        implied_spot_0845 = wed_op_0845 - (0.0 if is_monthly else tue_basis)

        # 解析週二盤後選擇權雙牆與 Max Pain
        ch_feat = extract_expiring_chain_features(chain_by_date.get(d_prv), tue_spot_cl, p5)
        has_real_chain = (ch_feat is not None)
        if ch_feat is None:
            step_k = calc_strike_step(tue_spot_cl)
            agg_f = txo_agg_map.get(d_prv, {})
            pc_b = float(agg_f.get("txo_pc_bias20", 0.0) or 0.0)
            pc_est = float(np.clip(1.0 + pc_b / 100.0, 0.55, 1.65))
            ch_feat = {
                "exp_contract": "PROXY",
                "call_wall": round_to_strike(tue_spot_cl + 0.90 * p5, step_k, "ceil"),
                "put_wall": round_to_strike(tue_spot_cl - 0.90 * p5, step_k, "floor"),
                "call_center": tue_spot_cl + 0.95 * p5,
                "put_center": tue_spot_cl - 0.95 * p5,
                "max_pain": round_to_strike(tue_spot_cl, step_k, "nearest"),
                "exp_pc_ratio": pc_est,
                "atm_pc_ratio": pc_est,
                "wall_conc": 0.16,
            }

        # 儲存週三當日到期合約各履約價實際開高低報價 (僅供回測結算損益，絕不進入特徵)
        exp_c_code = ch_feat["exp_contract"]
        if has_real_chain and d_wed in chain_by_date:
            w_ch = chain_by_date[d_wed]
            w_exp = w_ch[w_ch["contract_date"] == exp_c_code]
            if not w_exp.empty:
                wed_opt_quotes[d_wed] = {
                    (str(r["cp"]), float(r["strike"])): {
                        "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
                        "close": float(r["close"]), "vol": float(r["vol"]),
                    }
                    for _, r in w_exp.iterrows()
                }

        wed_1m_paths[d_wed] = {
            "op": wed_day_1m["open"].to_numpy(float),
            "hi": wed_day_1m["max"].to_numpy(float),
            "lo": wed_day_1m["min"].to_numpy(float),
            "cl": wed_day_1m["close"].to_numpy(float),
        }

        dist_cw_p5 = (ch_feat["call_wall"] - implied_spot_0500) / p5
        dist_pw_p5 = (implied_spot_0500 - ch_feat["put_wall"]) / p5
        dist_mp_p5 = (ch_feat["max_pain"] - implied_spot_0500) / p5
        wall_w_p5 = (ch_feat["call_wall"] - ch_feat["put_wall"]) / p5
        night_ret_p5 = (n_cl - tue_tx_cl) / p5
        night_rng_p5 = (n_hi - n_lo) / p5
        night_pos = (n_cl - n_lo) / max(1.0, (n_hi - n_lo))

        # 穿牆負 Gamma 逼倉壓力 (>0 代表夜盤逼近/穿破上檔 Call 牆軋空；<0 代表逼近/跌破下檔 Put 牆殺多)
        breach_up = max(0.0, 0.28 - dist_cw_p5)
        breach_dn = max(0.0, 0.28 - dist_pw_p5)
        wall_breach_pressure = (breach_up - breach_dn) * (1.0 + 2.0 * ch_feat["wall_conc"])

        inside_corridor = float(
            (dist_cw_p5 >= 0.22) and (dist_pw_p5 >= 0.22) and (night_rng_p5 <= 0.70)
        )

        # 真實目標變數 (08:45 開盤 -> 13:00~13:30 結算均價)
        actual_tx_move_pts = tx_settle_1330 - wed_op_0845
        actual_move_p5 = actual_tx_move_pts / p5
        actual_day_rng_p5 = (wed_hi_1330 - wed_lo_1330) / p5
        is_squeeze = int((abs(actual_move_p5) >= 0.40) or (actual_day_rng_p5 >= 0.88))

        rows.append({
            "tue_date": d_prv,
            "wed_date": d_wed,
            "is_monthly": int(is_monthly),
            "has_real_chain": int(has_real_chain),
            "exp_contract": exp_c_code,
            "p5": round(p5, 1),
            "tue_tx_cl": tue_tx_cl,
            "tue_spot_cl": tue_spot_cl,
            "tue_basis": round(tue_basis, 1),
            "night_cl": n_cl,
            "implied_spot_0500": round(implied_spot_0500, 1),
            "wed_op_0845": wed_op_0845,
            "implied_spot_0845": round(implied_spot_0845, 1),
            "wed_hi_1330": wed_hi_1330,
            "wed_lo_1330": wed_lo_1330,
            "tx_settle_1330": round(tx_settle_1330, 1),
            "opt_settle_1330": round(opt_settle_1330, 1),
            "call_wall": ch_feat["call_wall"],
            "put_wall": ch_feat["put_wall"],
            "max_pain": ch_feat["max_pain"],
            # 18 個零偷看 ML 特徵
            "f_night_ret_p5": night_ret_p5,
            "f_night_rng_p5": night_rng_p5,
            "f_night_pos": night_pos,
            "f_late_mom_p5": late_mom / p5,
            "f_dist_cw_p5": dist_cw_p5,
            "f_dist_pw_p5": dist_pw_p5,
            "f_dist_mp_p5": dist_mp_p5,
            "f_wall_breach": wall_breach_pressure,
            "f_inside_corridor": inside_corridor,
            "f_wall_width_p5": wall_w_p5,
            "f_exp_pc_ratio": ch_feat["exp_pc_ratio"],
            "f_atm_pc_ratio": ch_feat["atm_pc_ratio"],
            "f_wall_conc": ch_feat["wall_conc"],
            "f_tue_foreign_yi": float(f_yi_map.get(d_prv, 0.0)),
            "f_tue_inst_yi": float(inst_yi_map.get(d_prv, 0.0)),
            "f_tue_bias20": float(prv_row["bias20"]),
            "f_tue_basis_pct": (tue_basis / max(1.0, tue_spot_cl)) * 100.0,
            "f_is_monthly": float(is_monthly),
            # Targets
            "y_move_pts": actual_tx_move_pts,
            "y_move_p5": actual_move_p5,
            "y_day_rng_p5": actual_day_rng_p5,
            "y_squeeze": is_squeeze,
        })

    ds = pd.DataFrame(rows).sort_values("wed_date").reset_index(drop=True)
    return ds, wed_1m_paths, wed_opt_quotes


FEATURE_COLS = [
    "f_night_ret_p5", "f_night_rng_p5", "f_night_pos", "f_late_mom_p5",
    "f_dist_cw_p5", "f_dist_pw_p5", "f_dist_mp_p5", "f_wall_breach",
    "f_inside_corridor", "f_wall_width_p5", "f_exp_pc_ratio", "f_atm_pc_ratio",
    "f_wall_conc", "f_tue_foreign_yi", "f_tue_inst_yi", "f_tue_bias20",
    "f_tue_basis_pct", "f_is_monthly",
]


def run_walk_forward_ml_and_strategies(ds, wed_1m_paths, wed_opt_quotes):
    """
    錨定擴展視窗 Walk-Forward 盲測 (前 ~35% 暖機訓練，後續每 8 個週三滾動重訓，嚴格 train_idx < test_idx)：
      - 雙頭淺層防過擬合集成：50% 正則化線性模型 (Ridge / L2-LogReg) + 50% 淺層樹 (LightGBM max_depth=2)
      - 策略 W1 (ML 倒莊順勢台指日內波 08:45->13:30)
      - 策略 W2 (ML 莊家壓結算週選 0DTE 鐵兀鷹雙賣收租 Iron Condor 08:45->13:30 現金結算)
      - 策略 W3 (週三雙棲切換總引擎 W1 + W2)
    """
    n = len(ds)
    warmup = max(45, min(80, int(n * 0.35)))
    if n < warmup + 15:
        raise RuntimeError(f"週三樣本數不足 ({n} 筆)，無法執行滾動盲測。")

    X_all = ds[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(float)
    y_reg_all = np.clip(ds["y_move_p5"].to_numpy(float), -1.8, 1.8)
    y_cls_all = ds["y_squeeze"].to_numpy(int)

    pred_move_p5 = np.full(n, np.nan, dtype=float)
    pred_sqz_prob = np.full(n, np.nan, dtype=float)
    feat_imp_acc = np.zeros(len(FEATURE_COLS), dtype=float)
    imp_cnt = 0

    ridge_m = None
    lgb_reg = None
    logit_m = None
    lgb_cls = None

    for i in range(warmup, n):
        if (i == warmup) or ((i - warmup) % 8 == 0):
            X_tr = X_all[:i]
            yr_tr = y_reg_all[:i]
            yc_tr = y_cls_all[:i]

            ridge_m = make_pipeline(StandardScaler(), Ridge(alpha=30.0))
            ridge_m.fit(X_tr, yr_tr)

            if lgb is not None:
                lgb_reg = lgb.LGBMRegressor(
                    objective="huber", alpha=0.8, max_depth=2, num_leaves=4,
                    learning_rate=0.04, n_estimators=65, min_child_samples=max(10, i // 7),
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                    reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1, n_jobs=1,
                )
            else:
                lgb_reg = GradientBoostingRegressor(
                    loss="huber", alpha=0.8, max_depth=2, learning_rate=0.04,
                    n_estimators=65, min_samples_leaf=max(10, i // 7), subsample=0.8, random_state=42
                )
            lgb_reg.fit(X_tr, yr_tr)

            if len(np.unique(yc_tr)) >= 2:
                logit_m = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, max_iter=300))
                logit_m.fit(X_tr, yc_tr)
                if lgb is not None:
                    lgb_cls = lgb.LGBMClassifier(
                        objective="binary", max_depth=2, num_leaves=4,
                        learning_rate=0.04, n_estimators=60, min_child_samples=max(10, i // 7),
                        subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
                        reg_alpha=2.0, reg_lambda=8.0, random_state=42, verbose=-1, n_jobs=1,
                    )
                else:
                    lgb_cls = GradientBoostingClassifier(
                        max_depth=2, learning_rate=0.04, n_estimators=60,
                        min_samples_leaf=max(10, i // 7), subsample=0.8, random_state=42
                    )
                lgb_cls.fit(X_tr, yc_tr)
            else:
                logit_m, lgb_cls = None, None

            imp_r = lgb_reg.feature_importances_.astype(float)
            if imp_r.sum() > 0:
                feat_imp_acc += imp_r / imp_r.sum()
                imp_cnt += 1

        xi = X_all[i:i + 1]
        pr_lin = float(ridge_m.predict(xi)[0])
        pr_tree = float(lgb_reg.predict(xi)[0])
        pred_move_p5[i] = 0.50 * pr_lin + 0.50 * pr_tree

        if logit_m is not None and lgb_cls is not None:
            pc_lin = float(logit_m.predict_proba(xi)[0, 1])
            pc_tree = float(lgb_cls.predict_proba(xi)[0, 1])
            pred_sqz_prob[i] = 0.50 * pc_lin + 0.50 * pc_tree
        else:
            pred_sqz_prob[i] = 0.40

    oos = ds.iloc[warmup:].copy().reset_index(drop=True)
    oos["pred_move_p5"] = pred_move_p5[warmup:]
    oos["pred_sqz_prob"] = pred_sqz_prob[warmup:]
    oos["pred_move_pts"] = oos["pred_move_p5"] * oos["p5"]
    oos["pred_tx_settle"] = oos["wed_op_0845"] + oos["pred_move_pts"]
    oos["pred_opt_settle"] = oos["implied_spot_0845"] + oos["pred_move_pts"]

    # 1. 結算落點預測誤差與區間命中率比較
    mae_ml = float(np.mean(np.abs(oos["tx_settle_1330"] - oos["pred_tx_settle"])))
    mae_open = float(np.mean(np.abs(oos["tx_settle_1330"] - oos["wed_op_0845"])))
    mae_tue = float(np.mean(np.abs(oos["tx_settle_1330"] - oos["tue_tx_cl"])))
    mae_mp = float(np.mean(np.abs(oos["opt_settle_1330"] - oos["max_pain"])))

    zone_half = 0.45 * oos["p5"]
    hit_zone_ml = float(np.mean(np.abs(oos["tx_settle_1330"] - oos["pred_tx_settle"]) <= zone_half) * 100.0)
    hit_zone_mp = float(np.mean(np.abs(oos["opt_settle_1330"] - oos["max_pain"]) <= zone_half) * 100.0)

    confident_dir = oos[oos["pred_move_p5"].abs() >= 0.10]
    dir_acc = float(np.mean(np.sign(confident_dir["pred_move_p5"]) == np.sign(confident_dir["y_move_p5"])) * 100.0) if len(confident_dir) >= 5 else 50.0

    # 2. 模擬 W1 (倒莊順勢台指波段) & W2 (壓結算週選 0DTE 鐵兀鷹雙賣收租) & W3 (雙棲合體)
    w1_trades, w2_trades, w3_trades = [], [], []

    for idx_o, r in oos.iterrows():
        d_wed = str(r["wed_date"])
        p5 = float(r["p5"])
        pm = float(r["pred_move_p5"])
        psqz = float(r["pred_sqz_prob"])
        wall_br = float(r["f_wall_breach"])

        # 動態決策規則 (僅根據歷史滾動分位與物理穿牆訊號，零未來偷看)：
        # 倒莊順勢條件：預測位移顯著 (|pm| >= 0.11) 且 (爆破機率 >= 0.46 或 夜盤已逼近/穿破大牆 |wall_br| > 0.03)
        is_w1_squeeze = (abs(pm) >= 0.11) and ((psqz >= 0.46) or (abs(wall_br) > 0.03))
        # 莊家壓結算雙賣條件：未觸發倒莊警報 且 爆破機率低 (psqz <= 0.47) 且 預測位移溫和 (|pm| <= 0.14) 且 夜盤未穿牆
        is_w2_pin = (not is_w1_squeeze) and (psqz <= 0.47) and (abs(pm) <= 0.14) and (r["f_dist_cw_p5"] >= 0.12) and (r["f_dist_pw_p5"] >= 0.12)

        if is_w1_squeeze:
            d_sign = 1 if pm > 0 else -1
            sl_pts = round(float(np.clip(0.45 * p5, 70.0, 600.0)), 0)
            r_pct = 0.0075
            tmf_lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_pts * TMF_POINT_VALUE))))

            p1m = wed_1m_paths.get(d_wed)
            en_p = float(r["wed_op_0845"])
            cur_sl = sl_pts
            best_p = 0.0
            raw_pts, rsn = None, "13:30結算平倉"
            if p1m is not None:
                ops, his, los = p1m["op"], p1m["hi"], p1m["lo"]
                # 08:45 進場追蹤至 13:00 (進入結算算術平均窗後抱完結算價)
                n_b = min(len(ops), 256)
                for b in range(n_b):
                    worst = (los[b] - en_p) if d_sign == 1 else (en_p - his[b])
                    peak = (his[b] - en_p) if d_sign == 1 else (en_p - los[b])
                    if worst <= -cur_sl:
                        raw_pts = -cur_sl
                        rsn = "保本鎖利" if cur_sl <= 0 else "盤中觸損"
                        break
                    if peak > best_p:
                        best_p = peak
                    if best_p >= 1.20 * sl_pts:
                        cur_sl = min(cur_sl, -10.0)
            if raw_pts is None:
                raw_pts = d_sign * (float(r["tx_settle_1330"]) - en_p)

            net_pts = round(float(raw_pts - FUT_COST_PTS), 1)
            net_ntd = round(net_pts * TMF_POINT_VALUE * tmf_lots, 0)
            rec1 = {
                "wed_date": d_wed, "oos_idx": idx_o, "mode": "W1_SQUEEZE_FUT",
                "is_monthly": int(r["is_monthly"]), "dir_sign": d_sign,
                "direction": "做多" if d_sign == 1 else "放空",
                "lots": tmf_lots, "raw_pts": round(float(raw_pts), 1),
                "net_pts": net_pts, "net_ntd": net_ntd, "reason": rsn,
            }
            w1_trades.append(rec1)
            w3_trades.append(rec1)

        elif is_w2_pin:
            # 建構 0DTE 週選風險封頂鐵兀鷹 (Iron Condor)：依 ML 微幅方向偏移微調雙賣安全距離，並以 200 點價外買方翅膀鎖死最大虧損
            spot_0845 = float(r["implied_spot_0845"])
            step_k = calc_strike_step(spot_0845)
            wing_w = 200.0 if step_k == 100.0 else 200.0

            up_buf = (0.58 + max(0.0, pm) * 0.5) * p5
            dn_buf = (0.58 + max(0.0, -pm) * 0.5) * p5
            k_sc = round_to_strike(max(spot_0845 + up_buf, min(float(r["call_wall"]), spot_0845 + 0.85 * p5)), step_k, "ceil")
            k_sp = round_to_strike(min(spot_0845 - dn_buf, max(float(r["put_wall"]), spot_0845 - 0.85 * p5)), step_k, "floor")
            k_lc = k_sc + wing_w
            k_lp = k_sp - wing_w

            q_day = wed_opt_quotes.get(d_wed, {})

            def _get_opt_open(cp_c, k_val):
                q = q_day.get((cp_c, float(k_val)))
                if q and q["open"] > 0 and q["vol"] >= 5:
                    return float(q["open"]), True
                return bs_0dte_price(spot_0845, k_val, p5, hours_left=4.5, is_call=(cp_c == "C")), False

            p_sc, real_sc = _get_opt_open("C", k_sc)
            p_lc, _ = _get_opt_open("C", k_lc)
            p_sp, real_sp = _get_opt_open("P", k_sp)
            p_lp, _ = _get_opt_open("P", k_lp)

            gross_credit = max(12.0, (p_sc - p_lc) + (p_sp - p_lp))
            max_risk_pts = max(40.0, wing_w - gross_credit)

            # 0.60% 風險預算決定組數 (每組最大風險 max_risk_pts * 50 元，上限 4 組)
            ic_sets = max(1, min(4, int((ACCOUNT_EQUITY * 0.0060) // (max_risk_pts * TXO_POINT_VALUE))))

            # 檢核 13:30 現金結算內含價值 + 盤中極端穿價防禦 (若盤中現貨高低點穿破保護翅中線，提前於 2.2x 權利金停損)
            opt_settle = float(r["opt_settle_1330"])
            wed_spot_hi = spot_0845 + (float(r["wed_hi_1330"]) - float(r["wed_op_0845"]))
            wed_spot_lo = spot_0845 - (float(r["wed_op_0845"]) - float(r["wed_lo_1330"]))

            settle_payout = (
                max(0.0, opt_settle - k_sc) - max(0.0, opt_settle - k_lc)
                + max(0.0, k_sp - opt_settle) - max(0.0, k_lp - opt_settle)
            )
            intraday_stop_loss = -min(max_risk_pts, 1.35 * gross_credit)
            if (wed_spot_hi >= k_sc + 0.55 * wing_w) or (wed_spot_lo <= k_sp - 0.55 * wing_w):
                # 盤中大穿價觸發風控回補 (取盤中風控停損與結算損益中較真實保守者)
                raw_ic_pts = min(gross_credit - settle_payout, intraday_stop_loss)
                rsn_ic = "盤中穿牆風控停損"
            else:
                raw_ic_pts = gross_credit - settle_payout
                rsn_ic = "13:30壓結算收乾權利金" if settle_payout == 0 else "13:30結算部分穿價"

            net_ic_pts = round(float(raw_ic_pts - IC_COST_PTS), 1)
            net_ntd = round(net_ic_pts * TXO_POINT_VALUE * ic_sets, 0)
            rec2 = {
                "wed_date": d_wed, "oos_idx": idx_o, "mode": "W2_PIN_TXO_IC",
                "is_monthly": int(r["is_monthly"]), "dir_sign": 0,
                "direction": f"雙賣IC({int(k_sp)}P/{int(k_sc)}C)",
                "lots": ic_sets, "raw_pts": round(float(raw_ic_pts), 1),
                "net_pts": net_ic_pts, "net_ntd": net_ntd,
                "used_real_opt_quote": bool(real_sc and real_sp), "reason": rsn_ic,
            }
            w2_trades.append(rec2)
            w3_trades.append(rec2)

    def _eval_wed_strat(trs, n_oos_weds):
        if not trs:
            return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "sharpe": 0.0, "total_ntd": 0, "mdd_ntd": 0, "mdd_pct": 0.0, "weekly_ntd": 0, "monthly_ntd": 0}
        ntds = np.array([t["net_ntd"] for t in trs], dtype=float)
        wins = ntds[ntds > 0]
        losses = ntds[ntds < 0]
        gw = float(np.sum(wins)) if len(wins) else 0.0
        gl = float(np.abs(np.sum(losses))) if len(losses) else 0.0
        pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)

        wed_series = np.zeros(n_oos_weds, dtype=float)
        for t in trs:
            wed_series[int(t["oos_idx"])] += float(t["net_ntd"])
        nav = ACCOUNT_EQUITY + np.cumsum(wed_series)
        pk = np.maximum.accumulate(np.maximum(nav, ACCOUNT_EQUITY))
        dd = nav - pk
        mdd_ntd = int(round(float(np.min(dd))))
        mdd_pct = round(float(np.min(dd / pk) * 100.0), 2)
        # 每年約 50 個週三交易日
        sd = float(np.std(wed_series / ACCOUNT_EQUITY, ddof=1)) if n_oos_weds > 2 else 0.0
        sh = round(float(np.mean(wed_series / ACCOUNT_EQUITY) / sd * math.sqrt(50.0)), 2) if sd > 1e-9 else 0.0

        wk_ntd = int(round(sum(t["net_ntd"] for t in trs if t["is_monthly"] == 0)))
        mo_ntd = int(round(sum(t["net_ntd"] for t in trs if t["is_monthly"] == 1)))
        return {
            "trades": len(trs),
            "win_rate": round(len(wins) / len(trs) * 100.0, 1),
            "pf": pf,
            "sharpe": sh,
            "total_ntd": int(round(float(np.sum(ntds)))),
            "mdd_ntd": mdd_ntd,
            "mdd_pct": mdd_pct,
            "weekly_ntd": wk_ntd,
            "monthly_ntd": mo_ntd,
        }

    n_oos = len(oos)
    st_w1 = _eval_wed_strat(w1_trades, n_oos)
    st_w2 = _eval_wed_strat(w2_trades, n_oos)
    st_w3 = _eval_wed_strat(w3_trades, n_oos)

    # 5,000 次蒙地卡羅隨機置換檢定 (對 W1 隨機翻轉多空與隨機挑週三；對 W3 隨機打亂進場週三)
    rng = np.random.default_rng(20261228)
    all_oos_moves = oos["y_move_pts"].to_numpy(float)
    p5_oos = oos["p5"].to_numpy(float)
    rand_w3_tots = np.zeros(5000, dtype=float)
    if w1_trades:
        n1 = len(w1_trades)
        r_idx1 = rng.integers(0, n_oos, size=(5000, n1))
        r_dir1 = rng.choice([-1.0, 1.0], size=(5000, n1))
        sl_1 = np.clip(0.45 * p5_oos[r_idx1], 70.0, 600.0)
        lots_1 = np.clip((ACCOUNT_EQUITY * 0.0075) // (sl_1 * TMF_POINT_VALUE), 1, MAX_TMF_LOTS)
        sim_pts1 = np.maximum(-sl_1, r_dir1 * all_oos_moves[r_idx1]) - FUT_COST_PTS
        rand_w3_tots += np.sum(sim_pts1 * TMF_POINT_VALUE * lots_1, axis=1)
    if w2_trades:
        # 隨機挑週三無腦雙賣對照組 (證明 ML 避開倒莊爆破日之選日 Alpha！)
        all_ic_uncond = []
        for _, r in oos.iterrows():
            mv_abs = abs(float(r["opt_settle_1330"]) - float(r["implied_spot_0845"]))
            p5_v = float(r["p5"])
            cr = 34.0
            pay = min(200.0, max(0.0, mv_abs - 0.58 * p5_v))
            sets = max(1, min(4, int((ACCOUNT_EQUITY * 0.0060) // ((200.0 - cr) * TXO_POINT_VALUE))))
            all_ic_uncond.append((cr - pay - IC_COST_PTS) * TXO_POINT_VALUE * sets)
        all_ic_arr = np.array(all_ic_uncond, dtype=float)
        n2 = len(w2_trades)
        r_idx2 = rng.integers(0, n_oos, size=(5000, n2))
        rand_w3_tots += np.sum(all_ic_arr[r_idx2], axis=1)

    p_val_w3 = round(float((np.sum(rand_w3_tots >= st_w3["total_ntd"]) + 1) / 5001.0), 4) if w3_trades else 1.0

    imp_norm = (feat_imp_acc / max(1, imp_cnt)) * 100.0
    top_features = sorted(
        [{"feature": f, "importance_pct": round(float(w), 1)} for f, w in zip(FEATURE_COLS, imp_norm)],
        key=lambda x: -x["importance_pct"]
    )

    latest_rec = oos.iloc[-1].to_dict()
    return {
        "total_wednesdays": n,
        "warmup_wednesdays": warmup,
        "oos_wednesdays": n_oos,
        "oos_period": f"{oos['wed_date'].iloc[0]} ~ {oos['wed_date'].iloc[-1]}",
        "real_chain_coverage_pct": round(float(ds["has_real_chain"].mean() * 100.0), 1),
        "settlement_accuracy": {
            "ml_mae_pts": round(mae_ml, 1),
            "open0845_mae_pts": round(mae_open, 1),
            "tue_close_mae_pts": round(mae_tue, 1),
            "max_pain_mae_pts": round(mae_mp, 1),
            "ml_zone_hit_045p5_pct": round(hit_zone_ml, 1),
            "max_pain_zone_hit_045p5_pct": round(hit_zone_mp, 1),
            "directional_acc_confident_pct": round(dir_acc, 1),
        },
        "strat_w1_squeeze_fut": st_w1,
        "strat_w2_pin_txo_ic": st_w2,
        "strat_w3_hybrid": {**st_w3, "mc_p_value": p_val_w3, "rand_uncond_mean_ntd": int(round(float(np.mean(rand_w3_tots))))},
        "top_features": top_features[:8],
        "latest_wed_sample": {
            "wed_date": str(latest_rec["wed_date"]),
            "exp_contract": str(latest_rec["exp_contract"]),
            "call_wall": float(latest_rec["call_wall"]),
            "put_wall": float(latest_rec["put_wall"]),
            "max_pain": float(latest_rec["max_pain"]),
            "wed_op_0845": float(latest_rec["wed_op_0845"]),
            "pred_tx_settle": round(float(latest_rec["pred_tx_settle"]), 0),
            "actual_tx_settle": round(float(latest_rec["tx_settle_1330"]), 0),
            "pred_sqz_prob_pct": round(float(latest_rec["pred_sqz_prob"]) * 100.0, 1),
        },
    }


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")

    print(f"🚀 啟動【週二盤後＋夜盤預測週三台指／週選結算 ML 雙棲引擎 Walk-Forward 實證】({start_5y} ~ )...")
    ds, wed_1m_paths, wed_opt_quotes = build_5y_wednesday_dataset(start_5y)
    res = run_walk_forward_ml_and_strategies(ds, wed_1m_paths, wed_opt_quotes)

    os.makedirs("data", exist_ok=True)
    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    acc = res["settlement_accuracy"]
    w1 = res["strat_w1_squeeze_fut"]
    w2 = res["strat_w2_pin_txo_ic"]
    w3 = res["strat_w3_hybrid"]
    lw = res["latest_wed_sample"]
    top_f_str = "、".join([f"<code>{x['feature'].replace('f_','')}</code>({x['importance_pct']}%)" for x in res["top_features"][:5]])

    tg_lines = [
        "🎯 <b>【週二盤後＋夜盤 ➔ 預測週三台指／週選結算 ML 盲測報告】</b>",
        f"👉 <b>雙棲合體結論 (W3)：樣本外 {res['oos_wednesdays']} 個週三淨賺 {w3['total_ntd']:+,}元（勝率 {w3['win_rate']}% / PF {w3['pf']} / 夏普 {w3['sharpe']} / MDD {w3['mdd_pct']}% / 隨機檢定 p={w3['mc_p_value']}）</b>",
        f"👉 <b>落點精準度：ML 結算誤差 MAE {acc['ml_mae_pts']}點（優於週二收盤 {acc['tue_close_mae_pts']}點 & MaxPain {acc['max_pain_mae_pts']}點）｜±0.45P5 結算區間命中率 {acc['ml_zone_hit_045p5_pct']}%｜強訊號方向準確率 {acc['directional_acc_confident_pct']}%</b>",
        f"🗓️ 樣本外盲測區間：<code>{res['oos_period']}</code>（總週三 {res['total_wednesdays']} 週｜真實履約價鏈覆蓋 {res['real_chain_coverage_pct']}%）",
        "━━━━━━━━━━━━━━━━━━",
        "⚔️ <b>【一、週三 ML 雙棲分工：倒莊順勢 vs. 壓結算週選收租】</b>",
        f"1. 🚀 <b>W1 倒莊順勢台指波段 (08:45➔13:30)</b>：{w1['trades']}筆｜勝率 <b>{w1['win_rate']}%</b>｜PF <b>{w1['pf']}</b>｜夏普 <b>{w1['sharpe']}</b>｜淨利 <b>{w1['total_ntd']:+,}元</b>（純週選日 {w1['weekly_ntd']:+,} / 月結算日 {w1['monthly_ntd']:+,}）｜MDD {w1['mdd_pct']}%",
        f"2. 🛡️ <b>W2 壓結算 0DTE 週選鐵兀鷹雙賣 (上限風險鎖死200點)</b>：{w2['trades']}筆｜勝率 <b>{w2['win_rate']}%</b>｜PF <b>{w2['pf']}</b>｜夏普 <b>{w2['sharpe']}</b>｜淨利 <b>{w2['total_ntd']:+,}元</b>（純週選日 {w2['weekly_ntd']:+,} / 月結算日 {w2['monthly_ntd']:+,}）｜MDD {w2['mdd_pct']}%",
        f"3. 🏆 <b>W3 週三雙棲總引擎 (W1+W2)</b>：{w3['trades']}筆｜PF <b>{w3['pf']}</b>｜夏普 <b>{w3['sharpe']}</b>｜總淨利 <b>{w3['total_ntd']:+,}元</b>（無腦盲做對照均值 {w3['rand_uncond_mean_ntd']:+,}元｜p={w3['mc_p_value']}）",
        "━━━━━━━━━━━━━━━━━━",
        "🧬 <b>【二、機器學習抓出的 Top 5 週三結算關鍵因子】</b>",
        f"• {top_f_str}",
        "━━━━━━━━━━━━━━━━━━",
        f"🔎 <b>【三、最近一週三 ({lw['wed_date']}・合約 {lw['exp_contract']}) 實戰驗收範例】</b>",
        f"• 週二盤後雙牆：Put牆 <b>{lw['put_wall']:.0f}</b> ～ Call牆 <b>{lw['call_wall']:.0f}</b>（MaxPain <b>{lw['max_pain']:.0f}</b>）",
        f"• 週三 08:45 開盤 <b>{lw['wed_op_0845']:.0f}</b>｜ML 倒莊爆破率 <b>{lw['pred_sqz_prob_pct']}%</b>｜ML 預測結算 <b>{lw['pred_tx_settle']:.0f}</b> vs 實際 13:30 結算 <b>{lw['actual_tx_settle']:.0f}</b>",
    ]
    tg_msg = "\n".join(tg_lines)
    print(tg_msg)
    send_tg(tg_msg)

    md = [
        "# 🎯 週二盤後＋夜盤 ➔ 預測週三台指／週選結算 ML 專案盲測報告",
        f"- **樣本外盲測區間**：`{res['oos_period']}`（共 `{res['total_wednesdays']}` 個週三，暖機 `{res['warmup_wednesdays']}` 週，樣本外 `{res['oos_wednesdays']}` 週｜耗時 `{time.time()-t0:.1f}s`）",
        f"- **雙棲總引擎 (W3) 成績**：`{w3['trades']}` 筆｜勝率 **`{w3['win_rate']}%`**｜PF **`{w3['pf']}`**｜年化夏普 **`{w3['sharpe']}`**｜累計淨利 **`{w3['total_ntd']:+,}` 元**｜MDD **`{w3['mdd_pct']}%`**｜5,000次隨機置換 **`p = {w3['mc_p_value']}`**（無條件盲做均值 `{w3['rand_uncond_mean_ntd']:+,}` 元）\n",
        "## 一、結算點位與區間預測準確度對照（13:00~13:30 平均結算價）",
        "| 預測基準 | 平均絕對誤差 MAE (點) | ±0.45×Parkinson5 結算區間命中率 | 強訊號多空方向準確率 |",
        "| :--- | :---: | :---: | :---: |",
        f"| **🤖 ML 雙頭淺層集成 (週二OI牆+夜盤)** | **{acc['ml_mae_pts']} 點** | **{acc['ml_zone_hit_045p5_pct']}%** | **{acc['directional_acc_confident_pct']}%** |",
        f"| 週三 08:45 開盤價平推 | {acc['open0845_mae_pts']} 點 | - | - |",
        f"| 週二盤後 Max Pain 最大痛點 | {acc['max_pain_mae_pts']} 點 | {acc['max_pain_zone_hit_045p5_pct']}% | - |",
        f"| 週二 13:45 日盤收盤價 | {acc['tue_close_mae_pts']} 點 | - | - |\n",
        "## 二、週三專屬交易策略樣本外績效拆解（區分『每週週選』與『第3週三月結算』）",
        "| 策略代號與邏輯 | 交易次數 | 勝率 | 獲利因子 PF | 年化夏普 | 總淨利 (NTD) | 純週選日貢獻 | 月結算日貢獻 | 最大回撤 MDD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **W1 倒莊順勢台指日內波** (`08:45->13:30`) | {w1['trades']} | {w1['win_rate']}% | {w1['pf']} | {w1['sharpe']} | **{w1['total_ntd']:+,}** | {w1['weekly_ntd']:+,} | {w1['monthly_ntd']:+,} | {w1['mdd_pct']}% ({w1['mdd_ntd']:+,}) |",
        f"| **W2 壓結算 0DTE 週選鐵兀鷹雙賣** (鎖死200點保護翅) | {w2['trades']} | {w2['win_rate']}% | {w2['pf']} | {w2['sharpe']} | **{w2['total_ntd']:+,}** | {w2['weekly_ntd']:+,} | {w2['monthly_ntd']:+,} | {w2['mdd_pct']}% ({w2['mdd_ntd']:+,}) |",
        f"| **★ W3 週三雙棲切換總引擎 (W1 + W2)** | **{w3['trades']}** | **{w3['win_rate']}%** | **{w3['pf']}** | **{w3['sharpe']}** | **{w3['total_ntd']:+,}** | **{w3['weekly_ntd']:+,}** | **{w3['monthly_ntd']:+,}** | **{w3['mdd_pct']}% ({w3['mdd_ntd']:+,})** |\n",
        "## 三、機器學習特徵重要性排行 (Top 8)",
        "| 排名 | 特徵代號 | 權重佔比 |",
        "| :---: | :--- | :---: |",
    ]
    for r_i, fi in enumerate(res["top_features"], 1):
        md.append(f"| {r_i} | `{fi['feature']}` | {fi['importance_pct']}% |")

    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
