import os
import re
import sys
import json
import time
import warnings
from glob import glob
from concurrent.futures import ThreadPoolExecutor, as_completed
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

TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
BREADTH_DAILY_PATH = getattr(dal, "BREADTH_FEAT_CACHE", "data/weight_breadth_5y.parquet")
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
KBAR_5M_DIR = "data/kbar5m"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
OUT_AUDIT_JSON = "data/i7_intraday_wave_audit.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
MAX_TMF_LOTS = 15
COST_PTS = 6.0
STRESS_2X_COST_PTS = 12.0

TSMC_CODE = "2330"
CORE_TECH_6 = ["2317", "2454", "2308", "2382", "3711", "2303"]
CORE_FIN_4 = ["2881", "2882", "2891", "2886"]

# I7 主戰版預設風控與日內熔斷參數
I7_DEFAULT_CFG = {
    "risk_pct": 0.0075,           # A級 0.75% 單筆風險預算 (7,500元)
    "room_cap_p5": 0.55,          # 首筆早盤箱體未透支上限 (<= 0.55 * P5)
    "run_cap_first_p5": 0.75,     # 首筆觸發前當日累積振幅上限
    "run_cap_reentry_p5": 0.90,   # 二次/三次重進場前當日累積振幅上限
    "brk_buf_p5": 0.06,           # 突破早盤箱頂/箱底緩衝 (0.06 * P5)
    "re_brk_buf_p5": 0.04,        # 重進場突破當日盤中前極值緩衝 (0.04 * P5)
    "body_min_p5": 0.04,          # 點火1m實體K棒最低動能
    "sl_mult_p5": 0.40,           # 初段硬停損 (0.40 * P5，夾限 65~600 點)
    "be_trig_r": 1.15,            # 中段移至保本鎖利 (+10點) 觸發門檻 (1.15R)
    "be_lock_pts": 10.0,          # 保本鎖利點數 (扣6點滑價成本後淨賺 +4點，不計入停損敗場)
    "tr_trig_r": 2.00,            # 末段無上限移動吊燈啟動門檻 (2.00R)
    "tr_back_r": 1.15,            # 末段極值回吐吊燈寬度 (1.15R，未觸及則直抱 13:30 收盤)
    "cooldown_mins": 15,          # 出場後重進場最低冷卻分鐘數
    "max_daily_trades": 3,        # 每日最多允許出手次數
    "max_real_sl_strikes": 2,     # 熔斷一：當日實質停損達 2 次立即停機 (保本出場不計敗場)
    "daily_loss_limit_ntd": -12000.0,  # 熔斷二：當日日內累計已實現虧損達 -1.2% (-1.2萬元) 立即停機
    "use_circuit_breaker": True,  # 是否啟用三道日內防雙巴熔斷
}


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
                r = requests.post(url, json=payload, timeout=20)
                if r.status_code == 200:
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


def ensure_intraday_caches():
    if not os.path.exists(TX_1M_PATH) and dal is not None:
        for fn_name in ("ensure_tx_1m_cache", "load_or_update_tx_1m", "sync_tx_1m_cache"):
            fn = getattr(dal, fn_name, None)
            if callable(fn):
                try:
                    print(f"🔄 呼叫 daily_alpha_lab.{fn_name}() 補齊台指 1m 快取...")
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
                    print(f"🔄 呼叫 build_and_backtest_intraday_breadth.{fn_name}()...")
                    fn()
                    if os.path.exists(INTRADAY_FEAT_PATH):
                        break
                except Exception:
                    pass


def build_tx_1m_day_matrices(start_date):
    """
    將台指期日盤 1m (08:45 ~ 13:45) 轉為對齊之二維 NumPy 矩陣：
      m = 0..285 對應 08:45..13:30 (共 286 個 1分K 時點)，並計算嚴格取自 T-1 之 Parkinson5、MA20、昨收與星期幾。
    """
    if not os.path.exists(TX_1M_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_PATH}，請確認倉庫或快取已包含台指 1m 資料。")

    raw = pd.read_parquet(TX_1M_PATH)
    clean_fn = getattr(bbib, "_clean_tx_1m_frame", None)
    df = clean_fn(raw) if callable(clean_fn) else raw.copy()
    df["date"] = df["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    df["t5"] = df["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    day_df = df[(df["close"] > 0) & (df["t5"] >= "08:45") & (df["t5"] <= "13:45")].copy()
    day_df["m_idx"] = (
        day_df["t5"].str.slice(0, 2).astype(int) * 60
        + day_df["t5"].str.slice(3, 5).astype(int)
        - (8 * 60 + 45)
    )
    day_df = day_df.sort_values(["date", "m_idx"]).drop_duplicates(["date", "m_idx"], keep="last")

    d_agg = day_df.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    d_agg = d_agg[d_agg["cnt"] >= 120].sort_values("date").reset_index(drop=True)
    if len(d_agg) < 60:
        raise RuntimeError(f"有效台指 1m 日盤天數不足 ({len(d_agg)} 天)")

    d_agg["park5_eod"] = compute_rolling_park5(d_agg["d_hi"], d_agg["d_lo"], d_agg["d_cl"])
    d_agg["ma20_eod"] = d_agg["d_cl"].rolling(20, min_periods=10).mean().bfill()
    d_agg["bias20_eod"] = ((d_agg["d_cl"] - d_agg["ma20_eod"]) / d_agg["ma20_eod"].replace(0, np.nan) * 100.0).fillna(0.0)

    # 嚴格零偷看：第 T 日僅能引用 T-1 日收盤後已知之 Parkinson5、MA20、昨收與跨日電子失血特徵
    d_agg["prev_p5"] = d_agg["park5_eod"].shift(1).bfill()
    d_agg["prev_ma20"] = d_agg["ma20_eod"].shift(1).bfill()
    d_agg["prev_cl"] = d_agg["d_cl"].shift(1).bfill()
    d_agg["prev_bias20"] = d_agg["bias20_eod"].shift(1).fillna(0.0)

    if os.path.exists(BREADTH_DAILY_PATH):
        try:
            bdf = pd.read_parquet(BREADTH_DAILY_PATH)
            bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
            bdf["drain_eod"] = pd.to_numeric(bdf.get("tech_bk_ratio", 0), errors="coerce") - pd.to_numeric(bdf.get("tech_up_ratio", 0), errors="coerce")
            bdf["ef_yi_eod"] = pd.to_numeric(bdf.get("elec_fin_foreign_yi", 0), errors="coerce")
            d_agg = d_agg.merge(bdf[["date", "drain_eod", "ef_yi_eod"]].drop_duplicates("date"), on="date", how="left")
        except Exception:
            pass
    if "drain_eod" not in d_agg.columns:
        d_agg["drain_eod"] = 0.0
        d_agg["ef_yi_eod"] = 0.0
    d_agg["prev_drain"] = d_agg["drain_eod"].shift(1).fillna(0.0)
    d_agg["prev_ef_yi"] = d_agg["ef_yi_eod"].shift(1).fillna(0.0)

    eval_meta = d_agg[d_agg["date"] >= start_date].iloc[1:].reset_index(drop=True)
    valid_dates = eval_meta["date"].tolist()
    n_days = len(valid_dates)
    date_to_row = {d: idx for idx, d in enumerate(valid_dates)}

    sub_1m = day_df[(day_df["date"].isin(set(valid_dates))) & (day_df["m_idx"] >= 0) & (day_df["m_idx"] <= 285)]

    op_mat = np.full((n_days, 286), np.nan, dtype=np.float64)
    hi_mat = np.full((n_days, 286), np.nan, dtype=np.float64)
    lo_mat = np.full((n_days, 286), np.nan, dtype=np.float64)
    cl_mat = np.full((n_days, 286), np.nan, dtype=np.float64)

    r_idx = sub_1m["date"].map(date_to_row).to_numpy(int)
    c_idx = sub_1m["m_idx"].to_numpy(int)
    op_mat[r_idx, c_idx] = sub_1m["open"].to_numpy(float)
    hi_mat[r_idx, c_idx] = sub_1m["max"].to_numpy(float)
    lo_mat[r_idx, c_idx] = sub_1m["min"].to_numpy(float)
    cl_mat[r_idx, c_idx] = sub_1m["close"].to_numpy(float)

    # 補齊極少數缺秒/缺分棒線（以前一分鐘收盤價平推，不偷看未來）
    for d_i in range(n_days):
        row_cl = cl_mat[d_i]
        if np.isnan(row_cl[0]):
            first_ok = np.flatnonzero(~np.isnan(row_cl))
            fill0 = op_mat[d_i, first_ok[0]] if len(first_ok) else float(eval_meta["d_op"].iloc[d_i])
            op_mat[d_i, 0] = hi_mat[d_i, 0] = lo_mat[d_i, 0] = cl_mat[d_i, 0] = fill0
        for m in range(1, 286):
            if np.isnan(cl_mat[d_i, m]):
                prv = cl_mat[d_i, m - 1]
                op_mat[d_i, m] = hi_mat[d_i, m] = lo_mat[d_i, m] = cl_mat[d_i, m] = prv

    eval_meta["weekday"] = [datetime.strptime(d, "%Y-%m-%d").weekday() for d in valid_dates]
    eval_meta["gap_pct"] = (op_mat[:, 0] - eval_meta["prev_cl"].to_numpy(float)) / np.maximum(eval_meta["prev_cl"].to_numpy(float), 1.0) * 100.0
    return eval_meta, op_mat, hi_mat, lo_mat, cl_mat


def _load_5m_weight_bars(valid_dates_set, min_date_str):
    """嘗試從 data/kbar5m 或 data/stock_5m 載入 2330 + 6大電子 + 4大金融 5m K棒"""
    needed = {TSMC_CODE} | set(CORE_TECH_6) | set(CORE_FIN_4)
    frames = []

    if os.path.isdir(KBAR_5M_DIR):
        for fp in sorted(glob(os.path.join(KBAR_5M_DIR, "*.parquet"))):
            bn = os.path.basename(fp).replace(".parquet", "").strip()
            try:
                tmp = pd.read_parquet(fp)
                if "code" not in tmp.columns and "stock_id" not in tmp.columns:
                    if bn[:4].isdigit():
                        tmp["code"] = bn[:4]
                    else:
                        continue
                else:
                    ic = "code" if "code" in tmp.columns else "stock_id"
                    tmp["code"] = tmp[ic].astype(str).str.strip()
                tmp = tmp[tmp["code"].isin(needed)]
                if not tmp.empty:
                    frames.append(tmp)
            except Exception:
                pass

    if not frames:
        m_files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet")))
        d_files = sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))[-25:]
        for fp in (m_files + d_files):
            try:
                tmp = pd.read_parquet(fp)
                ic = "code" if "code" in tmp.columns else ("stock_id" if "stock_id" in tmp.columns else None)
                if not ic:
                    continue
                tmp["code"] = tmp[ic].astype(str).str.strip()
                tmp = tmp[tmp["code"].isin(needed)]
                if not tmp.empty:
                    frames.append(tmp)
            except Exception:
                pass

    if not frames:
        return pd.DataFrame()

    all_5m = pd.concat(frames, ignore_index=True)
    if "date" not in all_5m.columns and "datetime" in all_5m.columns:
        dt_s = all_5m["datetime"].astype(str)
        all_5m["date"] = dt_s.str.slice(0, 10)
        all_5m["time"] = dt_s.str.slice(11, 16)
    elif "time" not in all_5m.columns and "Time" in all_5m.columns:
        all_5m["time"] = all_5m["Time"]

    op_c = next((c for c in ("open", "Open") if c in all_5m.columns), None)
    cl_c = next((c for c in ("close", "Close") if c in all_5m.columns), None)
    if not op_c or not cl_c or "date" not in all_5m.columns or "time" not in all_5m.columns:
        return pd.DataFrame()

    out = pd.DataFrame({
        "code": all_5m["code"].astype(str).str.strip(),
        "date": all_5m["date"].astype(str).str.replace("/", "-", regex=False).str.slice(0, 10),
        "t5": all_5m["time"].astype(str).str.strip().str.slice(0, 5),
        "open": pd.to_numeric(all_5m[op_c], errors="coerce"),
        "close": pd.to_numeric(all_5m[cl_c], errors="coerce"),
    })
    out = out[
        (out["date"] >= min_date_str)
        & out["date"].isin(valid_dates_set)
        & (out["close"] > 0)
        & (out["t5"] >= "09:00")
        & (out["t5"] <= "13:30")
    ].sort_values(["code", "date", "t5"]).drop_duplicates(["code", "date", "t5"], keep="last").reset_index(drop=True)
    return out


def build_zero_lookahead_breadth_matrices(eval_meta):
    """
    建立 (N_days, 286) 之盤中權值廣度矩陣（嚴格防未來函數）：
      1. 優先以 5m K棒 (kbar5m / stock_5m) 合成每 5 分鐘動態更新之台積電與 6 大電子漲幅/破開盤比例
         （若 5m K棒起算時戳含 09:00，代表 HH:MM 棒線於 HH:MM+5 收盤確立，自動平移 +5 分鐘才生效！）
      2. 對 5m 未覆蓋之早期交易日，無縫融合 intraday_breadth_features.parquet：
         - m < 30 (< 09:15): breadth_ready = False (嚴禁於 09:15 前偷看 s15 特徵！)
         - 30 <= m < 45 (09:15~09:29): 引用 09:15 已確立之 s15_*
         - m >= 45 (09:30~13:30): 引用 09:30 已確立之 s30_*
    """
    valid_dates = eval_meta["date"].tolist()
    n_days = len(valid_dates)
    d2i = {d: idx for idx, d in enumerate(valid_dates)}

    ready_mat = np.zeros((n_days, 286), dtype=bool)
    tsmc_ret_mat = np.zeros((n_days, 286), dtype=np.float64)
    tech_ret_mat = np.zeros((n_days, 286), dtype=np.float64)
    tech_bk_mat = np.full((n_days, 286), 0.5, dtype=np.float64)
    core_bk_mat = np.full((n_days, 286), 0.5, dtype=np.float64)

    # 先載入 intraday_breadth_features.parquet 作為 09:15 / 09:30 零偷看基準底層
    feat_covered_days = 0
    s15_cache = {}
    if os.path.exists(INTRADAY_FEAT_PATH):
        try:
            fdf = pd.read_parquet(INTRADAY_FEAT_PATH)
            fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
            for _, r in fdf.drop_duplicates("date").iterrows():
                ds = str(r["date"])
                if ds not in d2i:
                    continue
                di = d2i[ds]
                t15 = float(r.get("s15_tsmc_ret", 0.0) or 0.0)
                tbk15 = float(r.get("s15_tech_bk", 0.5) if pd.notna(r.get("s15_tech_bk")) else 0.5)
                tret15 = float(r.get("s15_tech_ret", (0.45 - tbk15) * 1.2) if pd.notna(r.get("s15_tech_ret")) else (0.45 - tbk15) * 1.2)
                cbk15 = float(r.get("s15_core_bk", tbk15) if pd.notna(r.get("s15_core_bk")) else tbk15)

                t30 = float(r.get("s30_tsmc_ret", t15) if pd.notna(r.get("s30_tsmc_ret")) else t15)
                tret30 = float(r.get("s30_tech_ret", tret15) if pd.notna(r.get("s30_tech_ret")) else tret15)
                cbk30 = float(r.get("s30_core_bk", cbk15) if pd.notna(r.get("s30_core_bk")) else cbk15)
                tbk30 = float(r.get("s30_tech_bk", cbk30) if pd.notna(r.get("s30_tech_bk")) else cbk30)

                ready_mat[di, 30:] = True
                tsmc_ret_mat[di, 30:45] = t15
                tech_ret_mat[di, 30:45] = tret15
                tech_bk_mat[di, 30:45] = tbk15
                core_bk_mat[di, 30:45] = cbk15

                tsmc_ret_mat[di, 45:] = t30
                tech_ret_mat[di, 45:] = tret30
                tech_bk_mat[di, 45:] = tbk30
                core_bk_mat[di, 45:] = cbk30
                s15_cache[ds] = {
                    "s15_tsmc_ret": t15, "s15_tech_bk": tbk15,
                    "s30_tech_ret": tret30, "s30_core_bk": cbk30,
                }
                feat_covered_days += 1
        except Exception as e:
            print(f"⚠️ 讀取 {INTRADAY_FEAT_PATH} 警告: {e}")

    # 再疊加 5m 原始權值 K 棒（若有 kbar5m / stock_5m，升級為 09:05~13:30 每 5 分鐘動態廣度！）
    k5 = _load_5m_weight_bars(set(valid_dates), valid_dates[0])
    k5_covered_days = 0
    if not k5.empty:
        has_0900_bar = bool((k5["t5"] == "09:00").sum() > len(k5["date"].unique()) * 0.2)
        shift_mins = 5 if has_0900_bar else 0

        d_open_df = k5.groupby(["code", "date"], as_index=False)["open"].first().rename(columns={"open": "d_open"})
        k5 = k5.merge(d_open_df, on=["code", "date"], how="left")
        k5["ret_from_op"] = (k5["close"] - k5["d_open"]) / k5["d_open"].replace(0, np.nan) * 100.0
        k5["is_bk"] = (k5["close"] < k5["d_open"]).astype(float)
        k5["avail_m"] = (
            k5["t5"].str.slice(0, 2).astype(int) * 60
            + k5["t5"].str.slice(3, 5).astype(int)
            + shift_mins
            - (8 * 60 + 45)
        )
        k5 = k5[(k5["avail_m"] >= 20) & (k5["avail_m"] <= 285)]

        tsmc_5m = k5[k5["code"] == TSMC_CODE]
        tech_5m = k5[k5["code"].isin(set(CORE_TECH_6))].groupby(["date", "avail_m"], as_index=False).agg(
            t_ret=("ret_from_op", "mean"), t_bk=("is_bk", "mean"), n_stk=("code", "count")
        )
        core_5m = k5[k5["code"].isin(set(CORE_TECH_6) | set(CORE_FIN_4))].groupby(["date", "avail_m"], as_index=False).agg(
            c_bk=("is_bk", "mean")
        )
        merged_5m = tech_5m[tech_5m["n_stk"] >= 4].merge(
            tsmc_5m[["date", "avail_m", "ret_from_op"]].rename(columns={"ret_from_op": "tsmc_r"}),
            on=["date", "avail_m"], how="inner"
        ).merge(core_5m, on=["date", "avail_m"], how="left")

        for ds, grp in merged_5m.groupby("date"):
            di = d2i.get(str(ds))
            if di is None:
                continue
            grp = grp.sort_values("avail_m")
            ms = grp["avail_m"].to_numpy(int)
            tr_a = grp["tsmc_r"].to_numpy(float)
            er_a = grp["t_ret"].to_numpy(float)
            tb_a = grp["t_bk"].to_numpy(float)
            cb_a = grp["c_bk"].fillna(grp["t_bk"]).to_numpy(float)
            for idx_k in range(len(ms)):
                m_start = int(ms[idx_k])
                m_end = int(ms[idx_k + 1]) if (idx_k + 1 < len(ms)) else 286
                ready_mat[di, m_start:m_end] = True
                tsmc_ret_mat[di, m_start:m_end] = tr_a[idx_k]
                tech_ret_mat[di, m_start:m_end] = er_a[idx_k]
                tech_bk_mat[di, m_start:m_end] = tb_a[idx_k]
                core_bk_mat[di, m_start:m_end] = cb_a[idx_k]
                if m_start <= 30 < m_end and ds not in s15_cache:
                    s15_cache[ds] = {"s15_tsmc_ret": float(tr_a[idx_k]), "s15_tech_bk": float(tb_a[idx_k])}
                if m_start <= 45 < m_end and ds in s15_cache and "s30_tech_ret" not in s15_cache[ds]:
                    s15_cache[ds]["s30_tech_ret"] = float(er_a[idx_k])
                    s15_cache[ds]["s30_core_bk"] = float(cb_a[idx_k])
            k5_covered_days += 1

    src_desc = f"5m動態廣度 {k5_covered_days} 天 ＋ 定時廣度快取 {feat_covered_days} 天"
    print(f"🧭 盤中權值廣度矩陣就緒：{src_desc}（共 {n_days} 交易日）")
    return ready_mat, tsmc_ret_mat, tech_ret_mat, tech_bk_mat, core_bk_mat, s15_cache, src_desc


def _run_1m_uncapped_exit(op_row, hi_row, lo_row, cl_row, en_m, d_sign, init_sl, be_trig_r, be_lock_pts, tr_trig_r, tr_back_r, tp_r=None):
    """單筆 1m 逐棒三段式出場引擎（支援固定 tp_r 對照或 tp_r=None 無上限移動吊燈直抱 13:30 收盤）"""
    en_p = float(op_row[en_m])
    cur_sl = float(init_sl)
    best_pnl = 0.0
    tp_pts = (init_sl * tp_r) if (tp_r is not None) else 1e12

    for j in range(en_m, 286):
        if j > en_m:
            op_pnl = d_sign * (float(op_row[j]) - en_p)
            if op_pnl <= -cur_sl:
                rsn = "跳空保本/吊燈鎖利" if cur_sl <= 0 else "跳空觸初損"
                return float(op_pnl), j, rsn
            if op_pnl >= tp_pts:
                return float(op_pnl), j, f"跳空達{tp_r}R停利"

        worst_pnl = (float(lo_row[j]) - en_p) if d_sign == 1 else (en_p - float(hi_row[j]))
        peak_bar = (float(hi_row[j]) - en_p) if d_sign == 1 else (en_p - float(lo_row[j]))

        if worst_pnl <= -cur_sl:
            if cur_sl < -be_lock_pts - 1.0:
                rsn = "移動吊燈鎖利"
            elif cur_sl <= 0:
                rsn = "保本鎖利出場"
            else:
                rsn = "觸初段硬停損"
            return float(-cur_sl), j, rsn

        if peak_bar >= tp_pts:
            return float(tp_pts), j, f"達{tp_r}R停利"

        if peak_bar > best_pnl:
            best_pnl = peak_bar
        if be_trig_r is not None and best_pnl >= be_trig_r * init_sl:
            cur_sl = min(cur_sl, -float(be_lock_pts))
        if tr_trig_r is not None and best_pnl >= tr_trig_r * init_sl:
            cur_sl = min(cur_sl, -round(best_pnl - tr_back_r * init_sl, 1))

    raw_eod = d_sign * (float(cl_row[285]) - en_p)
    return float(raw_eod), 285, "13:30收盤平倉"


def simulate_existing_i2b_i6_1m(eval_meta, op_mat, hi_mat, lo_mat, cl_mat, s15_cache, uncapped_mode=False):
    """回測現役 I2b v2.0 (09:16) 與 I6 (09:31)：支援原版 1.5R 停利 vs. 改無上限三段式吊燈 A/B 對照"""
    trades = []
    dates = eval_meta["date"].tolist()
    p5_arr = eval_meta["prev_p5"].to_numpy(float)
    wds = eval_meta["weekday"].to_numpy(int)
    gaps = eval_meta["gap_pct"].to_numpy(float)
    drains = eval_meta["prev_drain"].to_numpy(float)
    ef_yis = eval_meta["prev_ef_yi"].to_numpy(float)
    b20s = eval_meta["prev_bias20"].to_numpy(float)

    for di, ds in enumerate(dates):
        bf = s15_cache.get(ds)
        if not bf:
            continue
        p5 = float(p5_arr[di])
        gap_v = float(gaps[di])

        # 1. I2b v2.0 (09:15 訊號 -> 09:16 m=31 開盤進場)
        t2_armed = (drains[di] >= 0.25) and (ef_yis[di] <= -15.0) and (b20s[di] < 2.5)
        tsmc15 = float(bf.get("s15_tsmc_ret", 0.0))
        tbk15 = float(bf.get("s15_tech_bk", 0.5))
        hit_t1 = (gap_v >= 0.15) and (tsmc15 <= 0.0) and (tbk15 >= 0.65)
        hit_t2 = t2_armed and (gap_v > -0.35) and (tbk15 >= 0.50)

        if wds[di] != 2 and (hit_t1 or hit_t2):
            r_pct = 0.0100 if hit_t1 else 0.0075
            sl_pts = round(float(np.clip(p5 * 0.55, 70.0, 900.0)), 0)
            lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_pts * TMF_POINT_VALUE))))
            if uncapped_mode:
                raw_p, ex_m, rsn = _run_1m_uncapped_exit(op_mat[di], hi_mat[di], lo_mat[di], cl_mat[di], 31, -1, sl_pts, 1.15, 10.0, 2.0, 1.15, tp_r=None)
            else:
                raw_p, ex_m, rsn = _run_1m_uncapped_exit(op_mat[di], hi_mat[di], lo_mat[di], cl_mat[di], 31, -1, sl_pts, None, 0.0, None, 0.0, tp_r=1.5)
            net_pts = round(raw_p - COST_PTS, 1)
            trades.append({
                "strat_id": "I2b", "date": ds, "day_idx": di, "dir_sign": -1, "direction": "放空",
                "en_m": 31, "ex_m": ex_m, "init_sl": sl_pts, "lots": lots,
                "raw_pts": round(raw_p, 1), "net_pts": net_pts,
                "net_ntd": round(net_pts * TMF_POINT_VALUE * lots, 0), "exit_reason": rsn,
            })

        # 2. I6 (09:30 訊號 -> 09:31 m=46 開盤進場)
        if "s30_tech_ret" in bf and "s30_core_bk" in bf:
            hi30 = float(np.max(hi_mat[di, :46]))
            lo30 = float(np.min(lo_mat[di, :46]))
            pos30 = (float(cl_mat[di, 45]) - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
            if (-0.25 < gap_v <= 0.80) and (pos30 >= 0.65) and (float(bf["s30_tech_ret"]) >= 0.35) and (float(bf["s30_core_bk"]) <= 0.25):
                sl_pts = round(float(np.clip(p5 * 0.55, 70.0, 900.0)), 0)
                lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * 0.0075) // (sl_pts * TMF_POINT_VALUE))))
                if uncapped_mode:
                    raw_p, ex_m, rsn = _run_1m_uncapped_exit(op_mat[di], hi_mat[di], lo_mat[di], cl_mat[di], 46, 1, sl_pts, 1.15, 10.0, 2.0, 1.15, tp_r=None)
                else:
                    raw_p, ex_m, rsn = _run_1m_uncapped_exit(op_mat[di], hi_mat[di], lo_mat[di], cl_mat[di], 46, 1, sl_pts, None, 0.0, None, 0.0, tp_r=1.5)
                net_pts = round(raw_p - COST_PTS, 1)
                trades.append({
                    "strat_id": "I6", "date": ds, "day_idx": di, "dir_sign": 1, "direction": "做多",
                    "en_m": 46, "ex_m": ex_m, "init_sl": sl_pts, "lots": lots,
                    "raw_pts": round(raw_p, 1), "net_pts": net_pts,
                    "net_ntd": round(net_pts * TMF_POINT_VALUE * lots, 0), "exit_reason": rsn,
                })
    return trades


def simulate_i7_intraday_wave(
    eval_meta, op_mat, hi_mat, lo_mat, cl_mat,
    ready_mat, tsmc_ret_mat, tech_ret_mat, tech_bk_mat,
    cfg=None, cost_pts=COST_PTS, existing_intraday_by_day=None
):
    """
    I7 無停利上限・權值共振日內波回測核心（支援單發 / 多發重進場 / 三道日內防雙巴熔斷 / 與 I2b+I6 同向不疊倉協同）
    """
    c = {**I7_DEFAULT_CFG, **(cfg or {})}
    dates = eval_meta["date"].tolist()
    p5_arr = eval_meta["prev_p5"].to_numpy(float)
    ma20_arr = eval_meta["prev_ma20"].to_numpy(float)
    prv_cl_arr = eval_meta["prev_cl"].to_numpy(float)
    wds = eval_meta["weekday"].to_numpy(int)

    trades = []
    cb_saved_count = 0

    for di, ds in enumerate(dates):
        p5 = float(p5_arr[di])
        d_ma20 = float(ma20_arr[di])
        prv_cl = float(prv_cl_arr[di])
        wd = int(wds[di])

        op_r, hi_r, lo_r, cl_r = op_mat[di], hi_mat[di], lo_mat[di], cl_mat[di]
        rdy_r = ready_mat[di]
        tsmc_r, tret_r, tbk_r = tsmc_ret_mat[di], tech_ret_mat[di], tech_bk_mat[di]

        # 預先計算當日逐分鐘累積均價線 (近似日內 VWAP 中軸) 與累積高低極值 (零偷看)
        typ_p = (hi_r + lo_r + cl_r) / 3.0
        mid_vwap = np.cumsum(typ_p) / np.arange(1, 287, dtype=np.float64)
        run_hi = np.maximum.accumulate(hi_r)
        run_lo = np.minimum.accumulate(lo_r)

        orb05_hi, orb05_lo = float(run_hi[19]), float(run_lo[19])   # 08:45~09:04
        orb15_hi, orb15_lo = float(run_hi[29]), float(run_lo[29])   # 08:45~09:14

        init_sl = round(float(np.clip(p5 * c["sl_mult_p5"], 65.0, 600.0)), 0)
        lots = max(1, min(MAX_TMF_LOTS, int((ACCOUNT_EQUITY * c["risk_pct"]) // (init_sl * TMF_POINT_VALUE))))

        brk_buf = c["brk_buf_p5"] * p5
        re_buf = c["re_brk_buf_p5"] * p5
        body_min = c["body_min_p5"] * p5

        ext_trades = (existing_intraday_by_day or {}).get(di, [])

        entries_today = 0
        real_sl_strikes = 0
        last_sl_dir = 0
        i7_realized_ntd = 0.0
        next_scan_m = 20  # 09:05 起掃描

        m = 20
        while m <= 180:  # 最晚進場訊號 11:45 (11:46 開盤進場)
            if m < next_scan_m or (not rdy_r[m]):
                m += 1
                continue
            if entries_today >= int(c["max_daily_trades"]):
                break

            # 計算截至目前分鐘 m 已平倉之日內總損益 (含 I2b / I6 已結算單)
            ext_realized_ntd = sum(et["net_ntd"] for et in ext_trades if et["ex_m"] <= m)
            day_tot_ntd = i7_realized_ntd + ext_realized_ntd

            # 判定錨定箱體與未透支空間濾網
            if entries_today == 0:
                if m < 30:
                    box_hi, box_lo = orb05_hi, orb05_lo
                else:
                    box_hi, box_lo = orb15_hi, orb15_lo
                if (box_hi - box_lo) > c["room_cap_p5"] * p5:
                    m += 1
                    continue
                if (float(run_hi[m - 1]) - float(run_lo[m - 1])) > c["run_cap_first_p5"] * p5:
                    m += 1
                    continue
                up_trig = box_hi + brk_buf
                dn_trig = box_lo - brk_buf
            else:
                # 第 2 / 第 3 筆重進場：必須重新突破截至 m-1 之當日盤中前波最高 / 最低極值！
                if (float(run_hi[m - 1]) - float(run_lo[m - 1])) > c["run_cap_reentry_p5"] * p5:
                    m += 1
                    continue
                up_trig = float(run_hi[m - 1]) + re_buf
                dn_trig = float(run_lo[m - 1]) - re_buf

            sig_dir = 0
            # 多方突破共振檢核
            if (
                float(cl_r[m]) > up_trig
                and float(cl_r[m - 1]) <= up_trig
                and (float(cl_r[m]) - float(op_r[m])) >= body_min
                and float(cl_r[m]) > float(mid_vwap[m])
                and float(tsmc_r[m]) >= -0.05
                and float(tbk_r[m]) <= 0.34
                and float(tret_r[m]) >= 0.18
                and (prv_cl >= d_ma20 * 0.985 or float(tret_r[m]) >= 0.45)
            ):
                sig_dir = 1
            # 空方破底共振檢核 (週三結算例行避開順勢追空)
            elif (
                wd != 2
                and float(cl_r[m]) < dn_trig
                and float(cl_r[m - 1]) >= dn_trig
                and (float(op_r[m]) - float(cl_r[m])) >= body_min
                and float(cl_r[m]) < float(mid_vwap[m])
                and float(tsmc_r[m]) <= 0.05
                and float(tbk_r[m]) >= 0.50
                and float(tret_r[m]) <= -0.12
            ):
                sig_dir = -1

            if sig_dir == 0:
                m += 1
                continue

            # 與既有 I2b / I6 協同模式：若同方向既有單仍在場內 (en_m <= m+1 <= ex_m)，不重複疊倉
            if ext_trades:
                same_dir_active = any(
                    (et["dir_sign"] == sig_dir) and (et["en_m"] <= (m + 1) <= et["ex_m"])
                    for et in ext_trades
                )
                if same_dir_active:
                    m += 1
                    continue

            # 三道日內防雙巴熔斷檢核
            if c["use_circuit_breaker"]:
                if (real_sl_strikes >= int(c["max_real_sl_strikes"])) or (day_tot_ntd <= float(c["daily_loss_limit_ntd"])):
                    cb_saved_count += 1
                    break
                # 熔斷三：反手防鞭刑鎖 (剛被停損後若要反手，須破全日極值 +0.10*P5 且強廣度確認)
                if last_sl_dir == 1 and sig_dir == -1:
                    if not (float(cl_r[m]) < float(run_lo[m - 1]) - 0.10 * p5 and float(tbk_r[m]) >= 0.65):
                        cb_saved_count += 1
                        m += 1
                        continue
                elif last_sl_dir == -1 and sig_dir == 1:
                    if not (float(cl_r[m]) > float(run_hi[m - 1]) + 0.10 * p5 and float(tbk_r[m]) <= 0.20 and float(tret_r[m]) >= 0.35):
                        cb_saved_count += 1
                        m += 1
                        continue

            en_m = m + 1
            raw_p, ex_m, rsn = _run_1m_uncapped_exit(
                op_r, hi_r, lo_r, cl_r, en_m, sig_dir, init_sl,
                c["be_trig_r"], c["be_lock_pts"], c["tr_trig_r"], c["tr_back_r"], tp_r=None
            )
            net_pts = round(raw_p - cost_pts, 1)
            net_ntd = round(net_pts * TMF_POINT_VALUE * lots, 0)

            entries_today += 1
            i7_realized_ntd += net_ntd
            is_real_sl = (raw_p <= -0.35 * init_sl)
            if is_real_sl:
                real_sl_strikes += 1
                last_sl_dir = sig_dir

            trades.append({
                "strat_id": "I7",
                "date": ds,
                "day_idx": di,
                "entry_no_today": entries_today,
                "dir_sign": sig_dir,
                "direction": "做多" if sig_dir == 1 else "放空",
                "en_m": en_m,
                "ex_m": ex_m,
                "init_sl": init_sl,
                "lots": lots,
                "raw_pts": round(raw_p, 1),
                "net_pts": net_pts,
                "net_ntd": net_ntd,
                "is_real_sl": is_real_sl,
                "exit_reason": rsn,
            })

            next_scan_m = ex_m + int(c["cooldown_mins"])
            m = next_scan_m

    return trades, cb_saved_count


def summarize_trades(trades, n_days, day_offset=0):
    if not trades:
        return {
            "trades": 0, "ann_trades": 0.0, "win_rate": 0.0, "payoff": 0.0,
            "pf": 0.0, "sharpe": 0.0, "total_pts": 0.0, "avg_pts": 0.0,
            "max_win_pts": 0.0, "total_ntd": 0, "mdd_ntd": 0, "mdd_pct": 0.0,
            "reentry_trades": 0, "reentry_ntd": 0, "be_scratch_cnt": 0,
        }

    ntd_arr = np.array([t["net_ntd"] for t in trades], dtype=float)
    pts_arr = np.array([t["net_pts"] for t in trades], dtype=float)
    wins = ntd_arr[ntd_arr > 0]
    losses = ntd_arr[ntd_arr < 0]
    gw = float(np.sum(wins)) if len(wins) else 0.0
    gl = float(np.abs(np.sum(losses))) if len(losses) else 0.0
    pf = round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0)
    avg_w = float(np.mean(wins)) if len(wins) else 0.0
    avg_l = float(np.abs(np.mean(losses))) if len(losses) else 0.0
    payoff = round(avg_w / avg_l, 2) if avg_l > 0 else 0.0

    daily_ntd = np.zeros(max(1, n_days), dtype=float)
    for t in trades:
        rel_idx = int(t["day_idx"]) - int(day_offset)
        if 0 <= rel_idx < len(daily_ntd):
            daily_ntd[rel_idx] += float(t["net_ntd"])

    nav = ACCOUNT_EQUITY + np.cumsum(daily_ntd)
    peak = np.maximum.accumulate(np.maximum(nav, ACCOUNT_EQUITY))
    dd_ntd = nav - peak
    mdd_ntd = int(round(float(np.min(dd_ntd))))
    mdd_pct = round(float(np.min(dd_ntd / peak) * 100.0), 2)

    d_ret = daily_ntd / ACCOUNT_EQUITY
    d_std = float(np.std(d_ret, ddof=1)) if n_days > 2 else 0.0
    sharpe = round(float(np.mean(d_ret) / d_std * np.sqrt(252.0)), 2) if d_std > 1e-9 else 0.0

    re_trs = [t for t in trades if t.get("entry_no_today", 1) >= 2]
    be_cnt = sum(1 for t in trades if "保本" in str(t.get("exit_reason", "")))

    return {
        "trades": len(trades),
        "ann_trades": round(len(trades) / max(0.2, n_days / 252.0), 1),
        "win_rate": round(len(wins) / len(trades) * 100.0, 1),
        "payoff": payoff,
        "pf": pf,
        "sharpe": sharpe,
        "total_pts": round(float(np.sum(pts_arr)), 1),
        "avg_pts": round(float(np.mean(pts_arr)), 1),
        "max_win_pts": round(float(np.max(pts_arr)), 1),
        "total_ntd": int(round(float(np.sum(ntd_arr)))),
        "mdd_ntd": mdd_ntd,
        "mdd_pct": mdd_pct,
        "reentry_trades": len(re_trs),
        "reentry_ntd": int(round(sum(t["net_ntd"] for t in re_trs))),
        "be_scratch_cnt": be_cnt,
    }


def precompute_random_entry_pnl_table(eval_meta, op_mat, hi_mat, lo_mat, cl_mat, cfg):
    """
    向量化預計算所有 (N_days, 161個早盤進場分鐘 09:06..11:46) 在相同 0.40*P5 初損、1.15R 保本、2.0R 無上限吊燈下之淨損益 (NTD)，
    讓 G4 5,000 次蒙地卡羅隨機進場置換可在 0.3 秒內完成零近似精確檢定！
    """
    n_days = len(eval_meta)
    p5_arr = eval_meta["prev_p5"].to_numpy(float)
    init_sl = np.round(np.clip(p5_arr * cfg["sl_mult_p5"], 65.0, 600.0))
    lots = np.clip((ACCOUNT_EQUITY * cfg["risk_pct"]) // (init_sl * TMF_POINT_VALUE), 1, MAX_TMF_LOTS)

    en_minutes = np.arange(21, 182, dtype=int)  # 09:06 .. 11:46 (共 161 個可能進場點)
    n_m = len(en_minutes)
    out_long_ntd = np.zeros((n_days, n_m), dtype=np.float32)
    out_short_ntd = np.zeros((n_days, n_m), dtype=np.float32)

    be_trig = cfg["be_trig_r"] * init_sl
    tr_trig = cfg["tr_trig_r"] * init_sl
    tr_back = cfg["tr_back_r"] * init_sl
    be_lock = float(cfg["be_lock_pts"])

    for idx_m, en_m in enumerate(en_minutes):
        en_p = op_mat[:, en_m]
        for d_sign, target_mat in ((1, out_long_ntd), (-1, out_short_ntd)):
            cur_sl = init_sl.copy()
            best_pnl = np.zeros(n_days, dtype=np.float64)
            done = np.zeros(n_days, dtype=bool)
            raw_out = np.zeros(n_days, dtype=np.float64)

            for j in range(en_m, 286):
                active = ~done
                if not np.any(active):
                    break
                if j > en_m:
                    op_pnl = d_sign * (op_mat[:, j] - en_p)
                    gap_hit = active & (op_pnl <= -cur_sl)
                    if np.any(gap_hit):
                        raw_out[gap_hit] = op_pnl[gap_hit]
                        done[gap_hit] = True
                        active = ~done

                worst_p = (lo_mat[:, j] - en_p) if d_sign == 1 else (en_p - hi_mat[:, j])
                peak_p = (hi_mat[:, j] - en_p) if d_sign == 1 else (en_p - lo_mat[:, j])

                sl_hit = active & (worst_p <= -cur_sl)
                if np.any(sl_hit):
                    raw_out[sl_hit] = -cur_sl[sl_hit]
                    done[sl_hit] = True
                    active = ~done

                if np.any(active):
                    best_pnl = np.where(active & (peak_p > best_pnl), peak_p, best_pnl)
                    be_mask = active & (best_pnl >= be_trig)
                    if np.any(be_mask):
                        cur_sl = np.where(be_mask, np.minimum(cur_sl, -be_lock), cur_sl)
                    tr_mask = active & (best_pnl >= tr_trig)
                    if np.any(tr_mask):
                        cur_sl = np.where(tr_mask, np.minimum(cur_sl, -(best_pnl - tr_back)), cur_sl)

            still = ~done
            if np.any(still):
                raw_out[still] = d_sign * (cl_mat[still, 285] - en_p[still])

            net_ntd = (raw_out - COST_PTS) * TMF_POINT_VALUE * lots
            target_mat[:, idx_m] = net_ntd.astype(np.float32)

    return out_long_ntd, out_short_ntd


def run_5_gates_and_triple_mc(
    trades, eval_meta, op_mat, hi_mat, lo_mat, cl_mat,
    ready_mat, tsmc_ret_mat, tech_ret_mat, tech_bk_mat, cfg, n_mc=5000
):
    """自營商級『五關 ＋ 三重蒙地卡羅 (5,000次)』嚴格上線審計"""
    n_days = len(eval_meta)
    base_stat = summarize_trades(trades, n_days)
    if len(trades) < 15:
        return {"passed_gates": 0, "certified": False, "reason": f"總樣本數過少 ({len(trades)} 筆 < 15 筆)", "base": base_stat}

    # --- G1: 時序盲測 (前60% IS vs 後40% OOS) 與 前/中/後 3 等分存活 ---
    split_60 = int(n_days * 0.60)
    is_trs = [t for t in trades if t["day_idx"] < split_60]
    oos_trs = [t for t in trades if t["day_idx"] >= split_60]
    is_st = summarize_trades(is_trs, max(1, split_60))
    oos_st = summarize_trades(oos_trs, max(1, n_days - split_60), day_offset=split_60)

    t1, t2 = n_days // 3, (2 * n_days) // 3
    era_pnls = [
        sum(t["net_ntd"] for t in trades if t["day_idx"] < t1),
        sum(t["net_ntd"] for t in trades if t1 <= t["day_idx"] < t2),
        sum(t["net_ntd"] for t in trades if t["day_idx"] >= t2),
    ]
    eras_pos = sum(1 for x in era_pnls if x > 0)
    g1_pass = (is_st["total_ntd"] > 0) and (oos_st["total_ntd"] > 0) and (oos_st["pf"] >= 1.15) and (eras_pos >= 2)

    # --- G2: 去極端值 (剃除 Top 5% 大單 或 單年佔比 <= 65%) & 雙倍滑價 (12點) 壓測 ---
    ntds_sorted = sorted([t["net_ntd"] for t in trades])
    cut_top5 = max(1, int(len(ntds_sorted) * 0.95))
    sub_95 = ntds_sorted[:cut_top5]
    gw95 = sum(x for x in sub_95 if x > 0)
    gl95 = abs(sum(x for x in sub_95 if x < 0))
    ex_top5_pf = round(gw95 / gl95, 2) if gl95 > 0 else 99.0

    by_yr = {}
    for t in trades:
        yr = str(t["date"])[:4]
        by_yr[yr] = by_yr.get(yr, 0.0) + t["net_ntd"]
    tot_pos_ntd = max(1.0, float(base_stat["total_ntd"]))
    max_yr_share = round(max(by_yr.values()) / tot_pos_ntd * 100.0, 1) if (by_yr and base_stat["total_ntd"] > 0) else 100.0

    trs_2x, _ = simulate_i7_intraday_wave(
        eval_meta, op_mat, hi_mat, lo_mat, cl_mat,
        ready_mat, tsmc_ret_mat, tech_ret_mat, tech_bk_mat,
        cfg=cfg, cost_pts=STRESS_2X_COST_PTS
    )
    st_2x = summarize_trades(trs_2x, n_days)
    g2_pass = ((ex_top5_pf >= 1.05) or (max_yr_share <= 65.0)) and (st_2x["pf"] >= 1.10) and (st_2x["total_ntd"] > 0)

    # --- G3: 二維參數高原 (突破緩衝 ±15% × 停損倍數 ±15% 共 4 組鄰域) ---
    plateau_pfs, plateau_ntds = [], []
    for b_m in (0.85, 1.15):
        for s_m in (0.85, 1.15):
            nb_cfg = {
                **cfg,
                "brk_buf_p5": cfg["brk_buf_p5"] * b_m,
                "re_brk_buf_p5": cfg["re_brk_buf_p5"] * b_m,
                "sl_mult_p5": cfg["sl_mult_p5"] * s_m,
            }
            nb_trs, _ = simulate_i7_intraday_wave(
                eval_meta, op_mat, hi_mat, lo_mat, cl_mat,
                ready_mat, tsmc_ret_mat, tech_ret_mat, tech_bk_mat, cfg=nb_cfg
            )
            nb_st = summarize_trades(nb_trs, n_days)
            plateau_pfs.append(nb_st["pf"])
            plateau_ntds.append(nb_st["total_ntd"])
    med_plateau_pf = round(float(np.median(plateau_pfs)), 2)
    g3_pass = all(x > 0 for x in plateau_ntds) and (med_plateau_pf >= 1.15)

    # --- G4: 蒙地卡羅 I (5,000 次同風控隨機進場置換檢定 p <= 0.05 必要條件) ---
    rng = np.random.default_rng(20261227)
    long_tbl, short_tbl = precompute_random_entry_pnl_table(eval_meta, op_mat, hi_mat, lo_mat, cl_mat, cfg)
    n_long = sum(1 for t in trades if t["dir_sign"] == 1)
    n_short = sum(1 for t in trades if t["dir_sign"] == -1)
    wds = eval_meta["weekday"].to_numpy(int)
    non_wed_days = np.flatnonzero(wds != 2)
    if len(non_wed_days) == 0:
        non_wed_days = np.arange(n_days)

    n_m = long_tbl.shape[1]
    rand_totals = np.zeros(n_mc, dtype=np.float64)
    if n_long > 0:
        d_l = rng.integers(0, n_days, size=(n_mc, n_long))
        m_l = rng.integers(0, n_m, size=(n_mc, n_long))
        rand_totals += np.sum(long_tbl[d_l, m_l], axis=1)
    if n_short > 0:
        d_s = non_wed_days[rng.integers(0, len(non_wed_days), size=(n_mc, n_short))]
        m_s = rng.integers(0, n_m, size=(n_mc, n_short))
        rand_totals += np.sum(short_tbl[d_s, m_s], axis=1)

    actual_tot = float(base_stat["total_ntd"])
    p_val = round(float((np.sum(rand_totals >= actual_tot) + 1) / (n_mc + 1)), 4)
    g4_pass = (p_val <= 0.05)

    # --- G5: 蒙地卡羅 II & III (5,000 次環狀區塊重抽 MDD + 8% 報價微擾雜訊 P05-PF) ---
    daily_ntd = np.zeros(n_days, dtype=np.float64)
    for t in trades:
        daily_ntd[int(t["day_idx"])] += float(t["net_ntd"])

    block_len = 10
    n_blocks = int(np.ceil(n_days / block_len))
    starts = rng.integers(0, n_days, size=(n_mc, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx_grid = ((starts[:, :, None] + offsets) % n_days).reshape(n_mc, n_blocks * block_len)[:, :n_days]
    boot_paths = daily_ntd[idx_grid]
    cum_nav = ACCOUNT_EQUITY + np.cumsum(boot_paths, axis=1)
    peaks = np.maximum.accumulate(np.maximum(cum_nav, ACCOUNT_EQUITY), axis=1)
    dd_pcts = np.min((cum_nav - peaks) / peaks * 100.0, axis=1)  # negative values
    mc95_mdd = round(abs(float(np.percentile(dd_pcts, 5))), 2)
    mc99_mdd = round(abs(float(np.percentile(dd_pcts, 1))), 2)
    pos_path_pct = round(float(np.mean(cum_nav[:, -1] > ACCOUNT_EQUITY) * 100.0), 1)

    # MC III: 8% 報價微擾雜訊
    raw_arr = np.array([t["raw_pts"] for t in trades], dtype=np.float64)
    lots_arr = np.array([t["lots"] for t in trades], dtype=np.float64)
    sl_arr = np.array([t["init_sl"] for t in trades], dtype=np.float64)
    noise_sigma = np.maximum(np.abs(raw_arr), sl_arr) * 0.08
    noisy_raw = raw_arr[None, :] + rng.normal(0.0, 1.0, size=(n_mc, len(trades))) * noise_sigma[None, :]
    noisy_ntd = (noisy_raw - COST_PTS) * TMF_POINT_VALUE * lots_arr[None, :]
    gw_n = np.sum(np.where(noisy_ntd > 0, noisy_ntd, 0.0), axis=1)
    gl_n = np.abs(np.sum(np.where(noisy_ntd < 0, noisy_ntd, 0.0), axis=1))
    pfs_n = np.where(gl_n > 0, gw_n / gl_n, 99.0)
    p05_pf = round(float(np.percentile(pfs_n, 5)), 2)

    g5_pass = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_path_pct >= 90.0) and (p05_pf >= 1.05)

    gates_bool = [g1_pass, g2_pass, g3_pass, g4_pass, g5_pass]
    passed_cnt = sum(int(x) for x in gates_bool)
    certified = (passed_cnt >= 4) and g4_pass

    return {
        "passed_gates": passed_cnt,
        "certified": certified,
        "base": base_stat,
        "G1": {"pass": g1_pass, "is_pf": is_st["pf"], "is_ntd": is_st["total_ntd"], "oos_pf": oos_st["pf"], "oos_ntd": oos_st["total_ntd"], "eras_pos": f"{eras_pos}/3"},
        "G2": {"pass": g2_pass, "ex_top5_pf": ex_top5_pf, "max_yr_share_pct": max_yr_share, "cost_12pt_pf": st_2x["pf"], "cost_12pt_ntd": st_2x["total_ntd"]},
        "G3": {"pass": g3_pass, "neighbor_pfs": plateau_pfs, "median_pf": med_plateau_pf, "all_positive": all(x > 0 for x in plateau_ntds)},
        "G4": {"pass": g4_pass, "p_value": p_val, "rand_mean_ntd": int(round(float(np.mean(rand_totals)))), "rand_p95_ntd": int(round(float(np.percentile(rand_totals, 95))))},
        "G5": {"pass": g5_pass, "mc95_mdd_pct": mc95_mdd, "mc99_mdd_pct": mc99_mdd, "pos_path_pct": pos_path_pct, "noise_p05_pf": p05_pf},
    }


def build_window_staircase(trades_list, eval_meta, start_d, end_d):
    """計算指定視窗 (如 2026-06 ~ 2026-12 對標截圖『日內波(實)』) 之逐月階梯損益與區間最大回撤"""
    dates = eval_meta["date"].tolist()
    d2i = {d: idx for idx, d in enumerate(dates)}
    daily_ntd = np.zeros(len(dates), dtype=float)
    for t in trades_list:
        di = d2i.get(str(t["date"]))
        if di is not None:
            daily_ntd[di] += float(t["net_ntd"])

    df_w = pd.DataFrame({"date": dates, "ntd": daily_ntd})
    sub = df_w[(df_w["date"] >= start_d) & (df_w["date"] <= end_d)].copy()
    if sub.empty:
        return {"tot_ntd": 0, "mdd_ntd": 0, "sharpe": 0.0, "months": []}

    sub["cum"] = sub["ntd"].cumsum()
    mdd_ntd = int(round(float((sub["cum"] - sub["cum"].cummax().clip(lower=0.0)).min())))
    dr = sub["ntd"].to_numpy(float) / ACCOUNT_EQUITY
    sd = float(np.std(dr, ddof=1)) if len(dr) > 2 else 0.0
    sh = round(float(np.mean(dr) / sd * np.sqrt(252.0)), 2) if sd > 1e-9 else 0.0

    sub["ym"] = sub["date"].str.slice(0, 7)
    m_rows = []
    running = 0
    for ym, grp in sub.groupby("ym"):
        m_sum = int(round(float(grp["ntd"].sum())))
        running += m_sum
        m_rows.append({"ym": str(ym), "month_ntd": m_sum, "cum_ntd": running})

    return {
        "tot_ntd": int(round(float(sub["ntd"].sum()))),
        "mdd_ntd": mdd_ntd,
        "sharpe": sh,
        "months": m_rows,
    }


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")

    print(f"🚀 啟動【第二階段：I7 無停利上限日內波（多筆重進場＋三道熔斷）五關審計 ＆ 日內三劍客合體回測】...")
    ensure_intraday_caches()

    eval_meta, op_mat, hi_mat, lo_mat, cl_mat = build_tx_1m_day_matrices(start_5y)
    ready_mat, tsmc_mat, tret_mat, tbk_mat, cbk_mat, s15_cache, breadth_src = build_zero_lookahead_breadth_matrices(eval_meta)
    n_days = len(eval_meta)
    p_span = f"{eval_meta['date'].iloc[0]} ~ {eval_meta['date'].iloc[-1]}"

    # 1. I7 三種進場/熔斷架構 A/B 對照：單發版 vs. 多發無熔斷 vs. 多發＋三道熔斷主戰版
    trs_single, _ = simulate_i7_intraday_wave(
        eval_meta, op_mat, hi_mat, lo_mat, cl_mat, ready_mat, tsmc_mat, tret_mat, tbk_mat,
        cfg={**I7_DEFAULT_CFG, "max_daily_trades": 1, "use_circuit_breaker": False}
    )
    trs_nocb, _ = simulate_i7_intraday_wave(
        eval_meta, op_mat, hi_mat, lo_mat, cl_mat, ready_mat, tsmc_mat, tret_mat, tbk_mat,
        cfg={**I7_DEFAULT_CFG, "max_daily_trades": 3, "use_circuit_breaker": False}
    )
    trs_multi_cb, cb_saved = simulate_i7_intraday_wave(
        eval_meta, op_mat, hi_mat, lo_mat, cl_mat, ready_mat, tsmc_mat, tret_mat, tbk_mat,
        cfg=I7_DEFAULT_CFG
    )

    st_single = summarize_trades(trs_single, n_days)
    st_nocb = summarize_trades(trs_nocb, n_days)
    st_multi_cb = summarize_trades(trs_multi_cb, n_days)

    # 2. 對 I7-Multi 主戰版執行完整五關 ＋ 三重蒙地卡羅 (5,000次) 認證
    audit = run_5_gates_and_triple_mc(
        trs_multi_cb, eval_meta, op_mat, hi_mat, lo_mat, cl_mat,
        ready_mat, tsmc_mat, tret_mat, tbk_mat, I7_DEFAULT_CFG, n_mc=5000
    )

    # 3. 現役定時雙雄 (I2b v2.0 + I6) 原版 1.5R vs 改無上限吊燈 A/B 測試，以及「日內三劍客 (I2b + I6 + I7-Multi 不疊倉)」合體曲線
    duo_15r = simulate_existing_i2b_i6_1m(eval_meta, op_mat, hi_mat, lo_mat, cl_mat, s15_cache, uncapped_mode=False)
    duo_uncap = simulate_existing_i2b_i6_1m(eval_meta, op_mat, hi_mat, lo_mat, cl_mat, s15_cache, uncapped_mode=True)

    duo_by_day = {}
    for tr in duo_15r:
        duo_by_day.setdefault(tr["day_idx"], []).append(tr)

    trs_i7_synergy, cb_syn_saved = simulate_i7_intraday_wave(
        eval_meta, op_mat, hi_mat, lo_mat, cl_mat, ready_mat, tsmc_mat, tret_mat, tbk_mat,
        cfg=I7_DEFAULT_CFG, existing_intraday_by_day=duo_by_day
    )
    trio_intraday = duo_15r + trs_i7_synergy

    st_duo_15r = summarize_trades(duo_15r, n_days)
    st_duo_uncap = summarize_trades(duo_uncap, n_days)
    st_trio = summarize_trades(trio_intraday, n_days)

    # 對標截圖「日內波 (實)」2026-06 ~ 2026-12 與「2025-09 ~ 2026-12」雙視窗階梯統計
    win_2606_duo = build_window_staircase(duo_15r, eval_meta, "2026-06-01", "2026-12-31")
    win_2606_trio = build_window_staircase(trio_intraday, eval_meta, "2026-06-01", "2026-12-31")
    win_2509_trio = build_window_staircase(trio_intraday, eval_meta, "2025-09-01", "2026-12-31")

    os.makedirs("data", exist_ok=True)
    payload = {
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "period": p_span,
        "breadth_source": breadth_src,
        "i7_variants": {
            "single_1_per_day": st_single,
            "multi_3_no_circuit_breaker": st_nocb,
            "multi_3_with_circuit_breaker": {**st_multi_cb, "cb_blocked_signals": cb_saved},
        },
        "five_gate_audit": audit,
        "intraday_synergy": {
            "existing_duo_15r": st_duo_15r,
            "existing_duo_uncapped": st_duo_uncap,
            "trio_i2b_i6_i7_synergy": st_trio,
            "window_2026_06_to_12_duo": win_2606_duo,
            "window_2026_06_to_12_trio": win_2606_trio,
            "window_2025_09_to_2612_trio": win_2509_trio,
        },
    }
    with open(OUT_AUDIT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    verdict_badge = f"🏆 {audit['passed_gates']}/5 關通過（G4 p={audit['G4']['p_value']}）・達正式納編標準" if audit.get("certified") else f"🧪 {audit['passed_gates']}/5 關（G4 p={audit.get('G4',{}).get('p_value','-')}）・建議微調參數後再納編"
    g_mark = lambda ok: "✅" if ok else "❌"

    tg_lines = [
        "⚡ <b>【第二階段：I7 無上限日內波（多筆重進場＋三道熔斷）五關審計戰報】</b>",
        f"👉 <b>審計結論：{verdict_badge}</b>",
        f"👉 <b>日內三劍客合體（I2b+I6+I7不疊倉）：總淨利 {st_trio['total_ntd']:+,}元（較原雙雄 {st_duo_15r['total_ntd']:+,}元 提升 {st_trio['total_ntd']-st_duo_15r['total_ntd']:+,}元）｜夏普 {st_duo_15r['sharpe']} ➔ {st_trio['sharpe']}｜MDD {st_trio['mdd_pct']}%</b>",
        f"🗓️ 實測區間：<code>{p_span}</code>（{n_days} 交易日｜{breadth_src}）",
        "━━━━━━━━━━━━━━━━━━",
        "🔬 <b>【一、單發 vs. 多發無熔斷 vs. 多發＋三道熔斷 (I7-Multi)】</b>",
        f"• <b>單發版 (每日限1筆)</b>：{st_single['trades']}筆(年均{st_single['ann_trades']})｜勝率 {st_single['win_rate']}%｜賺賠比 {st_single['payoff']}:1｜PF <b>{st_single['pf']}</b>｜夏普 <b>{st_single['sharpe']}</b>｜淨利 <b>{st_single['total_ntd']:+,}元</b>｜MDD {st_single['mdd_pct']}%",
        f"• <b>多發無熔斷 (上限3筆)</b>：{st_nocb['trades']}筆｜PF <b>{st_nocb['pf']}</b>｜夏普 <b>{st_nocb['sharpe']}</b>｜淨利 <b>{st_nocb['total_ntd']:+,}元</b>｜MDD {st_nocb['mdd_pct']}%",
        f"• <b>★多發＋三道熔斷主戰版</b>：{st_multi_cb['trades']}筆(年均{st_multi_cb['ann_trades']}｜重進場貢獻 {st_multi_cb['reentry_ntd']:+,}元｜保本脫身 {st_multi_cb['be_scratch_cnt']}次｜熔斷攔截 {cb_saved}次雙巴)｜賺賠比 <b>{st_multi_cb['payoff']}:1</b>｜單筆最大 <b>+{st_multi_cb['max_win_pts']}點</b>｜PF <b>{st_multi_cb['pf']}</b>｜夏普 <b>{st_multi_cb['sharpe']}</b>｜淨利 <b>{st_multi_cb['total_ntd']:+,}元</b>｜MDD <b>{st_multi_cb['mdd_pct']}%</b>",
    ]

    if "G1" in audit:
        tg_lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            "🛡️ <b>【二、I7-Multi 自營商五關 ＋ 5,000次三重蒙地卡羅成績單】</b>",
            f"1. {g_mark(audit['G1']['pass'])} <b>G1 時序盲測</b>：IS PF {audit['G1']['is_pf']} ({audit['G1']['is_ntd']:+,}元) ➔ OOS PF <b>{audit['G1']['oos_pf']}</b> ({audit['G1']['oos_ntd']:+,}元)｜三段獲利 {audit['G1']['eras_pos']}",
            f"2. {g_mark(audit['G2']['pass'])} <b>G2 極端值&12點滑價</b>：去Top5% PF <b>{audit['G2']['ex_top5_pf']}</b> (單年最高佔 {audit['G2']['max_yr_share_pct']}%)｜12點雙倍滑價 PF <b>{audit['G2']['cost_12pt_pf']}</b>",
            f"3. {g_mark(audit['G3']['pass'])} <b>G3 二維參數高原(±15%)</b>：4鄰域中位數 PF <b>{audit['G3']['median_pf']}</b> ({audit['G3']['neighbor_pfs']})",
            f"4. {g_mark(audit['G4']['pass'])} <b>G4 隨機進場5,000次</b>：真實淨利超越隨機檢定 <b>p = {audit['G4']['p_value']}</b> (隨機均值 {audit['G4']['rand_mean_ntd']:+,}元)",
            f"5. {g_mark(audit['G5']['pass'])} <b>G5 區塊重抽&微擾雜訊</b>：MC95 MDD <b>-{audit['G5']['mc95_mdd_pct']}%</b> / MC99 <b>-{audit['G5']['mc99_mdd_pct']}%</b>｜正路徑 {audit['G5']['pos_path_pct']}%｜8%雜訊P05-PF <b>{audit['G5']['noise_p05_pf']}</b>",
        ])

    tg_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "📈 <b>【三、對標截圖『日內波(實)』2026/06~2026/12 階梯曲線 & I2b/I6 停利測試】</b>",
        f"• <b>現役 I2b+I6 維持 1.5R 停利 vs 改無上限吊燈</b>：1.5R 原版 {st_duo_15r['total_ntd']:+,}元 (PF {st_duo_15r['pf']} / 夏普 {st_duo_15r['sharpe']}) vs 改無上限 {st_duo_uncap['total_ntd']:+,}元 (PF {st_duo_uncap['pf']} / 夏普 {st_duo_uncap['sharpe']})",
        f"• <b><code>2026-06~2026-12</code> 日內三劍客合體</b>：淨利 <b>{win_2606_trio['tot_ntd']:+,}元</b>｜區間最大回撤僅 <b>{win_2606_trio['mdd_ntd']:+,}元</b>｜區間夏普 <b>{win_2606_trio['sharpe']}</b>",
    ])
    for mr in win_2606_trio["months"]:
        tg_lines.append(f"  └ <code>{mr['ym']}</code>：單月 <b>{mr['month_ntd']:+,}元</b> ➔ 累計 <b>{mr['cum_ntd']:+,}元</b>")

    msg_out = "\n".join(tg_lines)
    print(msg_out)
    send_tg(msg_out)

    # 寫入 GitHub Step Summary 完整 Markdown 報告
    md = [
        "# ⚡ 第二階段：`I7` 無停利上限日內波（多筆重進場＋三道熔斷）五關審計報告",
        f"- **審計結論**：**{verdict_badge}**（運算耗時 `{time.time()-t0:.1f}s`）",
        f"- **資料區間與廣度源**：`{p_span}`（`{n_days}` 交易日｜{breadth_src}）\n",
        "## 一、單發 vs. 多發重進場 vs. 三道防雙巴熔斷 A/B 實證",
        "| 架構版本 | 總筆數 (年均) | 勝率 | 賺賠比 | 單筆最大獲利 | PF | 年化夏普 | 累計淨損益 | MDD | 重進場貢獻 / 熔斷攔截 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        f"| 1. `I7-Single` (每日限1筆) | {st_single['trades']} ({st_single['ann_trades']}) | {st_single['win_rate']}% | {st_single['payoff']}:1 | +{st_single['max_win_pts']}點 | {st_single['pf']} | {st_single['sharpe']} | {st_single['total_ntd']:+,} | {st_single['mdd_pct']}% | 無重進場 |",
        f"| 2. `I7-NoCB` (上限3筆・無熔斷) | {st_nocb['trades']} ({st_nocb['ann_trades']}) | {st_nocb['win_rate']}% | {st_nocb['payoff']}:1 | +{st_nocb['max_win_pts']}點 | {st_nocb['pf']} | {st_nocb['sharpe']} | {st_nocb['total_ntd']:+,} | {st_nocb['mdd_pct']}% | 重進場 {st_nocb['reentry_ntd']:+,}元 |",
        f"| **3. `I7-Multi` (上限3筆＋三道熔斷)** | **{st_multi_cb['trades']} ({st_multi_cb['ann_trades']})** | **{st_multi_cb['win_rate']}%** | **{st_multi_cb['payoff']}:1** | **+{st_multi_cb['max_win_pts']}點** | **{st_multi_cb['pf']}** | **{st_multi_cb['sharpe']}** | **{st_multi_cb['total_ntd']:+,}** | **{st_multi_cb['mdd_pct']}%** | **重進場 {st_multi_cb['reentry_ntd']:+,}元 / 攔截 {cb_saved}次** |\n",
    ]
    if "G1" in audit:
        md.extend([
            "## 二、自營商級「五關 ＋ 三重蒙地卡羅 (5,000次)」審計明細",
            "| 關卡 | 判定 | 核心實測數據 | 門檻標準 |",
            "| :--- | :---: | :--- | :--- |",
            f"| **G1 時序盲測與分段存活** | {g_mark(audit['G1']['pass'])} | IS PF `{audit['G1']['is_pf']}` ({audit['G1']['is_ntd']:+,}) / OOS PF **`{audit['G1']['oos_pf']}`** ({audit['G1']['oos_ntd']:+,}) / 三段 `{audit['G1']['eras_pos']}` | IS&OOS>0, OOS PF≥1.15, 2/3段獲利 |",
            f"| **G2 去極端值 & 12點雙倍滑價** | {g_mark(audit['G2']['pass'])} | 去Top5% PF **`{audit['G2']['ex_top5_pf']}`** (單年佔 `{audit['G2']['max_yr_share_pct']}%`) / 12點滑價 PF **`{audit['G2']['cost_12pt_pf']}`** | 去Top5%≥1.05或單年≤65%, 12點PF≥1.10 |",
            f"| **G3 二維參數高原 (±15%)** | {g_mark(audit['G3']['pass'])} | 4組鄰域 PF `{audit['G3']['neighbor_pfs']}` (中位數 **`{audit['G3']['median_pf']}`**) | 4組全正報酬且中位數 PF≥1.15 |",
            f"| **G4 隨機進場置換 5,000次** | {g_mark(audit['G4']['pass'])} | **`p = {audit['G4']['p_value']}`** (隨機均值 `{audit['G4']['rand_mean_ntd']:+,}` / P95 `{audit['G4']['rand_p95_ntd']:+,}`) | 必要條件 `p ≤ 0.05` |",
            f"| **G5 區塊重抽 & 8%微擾雜訊** | {g_mark(audit['G5']['pass'])} | MC95 MDD **`-{audit['G5']['mc95_mdd_pct']}%`** / MC99 **`-{audit['G5']['mc99_mdd_pct']}%`** / 正路徑 `{audit['G5']['pos_path_pct']}%` / P05-PF **`{audit['G5']['noise_p05_pf']}`** | MC95≤8%, MC99≤12%, 正路徑≥90%, P05≥1.05 |\n",
        ])

    md.extend([
        "## 三、日內三劍客合體 (`I2b v2.0 + I6 + I7-Multi` 同向不疊倉) ＆ 對標 `2026-06 ~ 2026-12` 階梯曲線",
        f"- **原版定時雙雄 (`I2b+I6` 1.5R 停利)**：`{st_duo_15r['trades']}` 筆｜PF `{st_duo_15r['pf']}`｜夏普 **`{st_duo_15r['sharpe']}`**｜總淨利 **`{st_duo_15r['total_ntd']:+,}` 元**｜MDD `{st_duo_15r['mdd_pct']}%`",
        f"- **定時雙雄若改無上限吊燈**：`{st_duo_uncap['trades']}` 筆｜PF `{st_duo_uncap['pf']}`｜夏普 `{st_duo_uncap['sharpe']}`｜總淨利 `{st_duo_uncap['total_ntd']:+,}` 元｜MDD `{st_duo_uncap['mdd_pct']}%`",
        f"- **★ 日內三劍客合體 (`I2b+I6` 1.5R 狙擊 ＋ `I7-Multi` 無上限波段)**：`{st_trio['trades']}` 筆(年均 `{st_trio['ann_trades']}`)｜PF **`{st_trio['pf']}`**｜夏普 **`{st_trio['sharpe']}`**｜總淨利 **`{st_trio['total_ntd']:+,}` 元**｜MDD **`{st_trio['mdd_pct']}%`**｜`2025/09~2026/12` 淨利 **`{win_2509_trio['tot_ntd']:+,}` 元** (區間 MDD `{win_2509_trio['mdd_ntd']:+,}` 元)\n",
        "### 📈 `2026-06 ~ 2026-12` 逐月累積損益階梯對照（對標 IG 截圖「日內波(實)」區間）",
        "| 月份 | 原雙雄 (I2b+I6) 單月 | 日內三劍客 (+I7) 單月 | 日內三劍客區間累計淨利 |",
        "| :---: | :---: | :---: | :---: |",
    ])
    duo_m_map = {x["ym"]: x["month_ntd"] for x in win_2606_duo["months"]}
    for mr in win_2606_trio["months"]:
        d_m = duo_m_map.get(mr["ym"], 0)
        md.append(f"| `{mr['ym']}` | {d_m:+,} | **{mr['month_ntd']:+,}** | **{mr['cum_ntd']:+,}** |")

    write_step_summary("\n".join(md))


if __name__ == "__main__":
    main()
