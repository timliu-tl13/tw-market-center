import os
import re
import sys
import json
import time
import warnings
from glob import glob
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
REGIME_PATH = "public/market_regime_backtest.json"
TX_1M_PATH = getattr(dal, "TX_1M_CACHE_PATH", "data/tx_1m_5y.parquet")
BREADTH_DAILY_PATH = getattr(dal, "BREADTH_FEAT_CACHE", "data/weight_breadth_5y.parquet")
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
TXO_FEAT_PATH = "data/txo_features_5y.parquet"
STOCK_5Y_PATH = "data/stock_5y_cache.parquet"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
LEDGER_PATH = "data/live_strategies_ledger.json"
OUT_REPORT_JSON = "data/portfolio_ab_backtest_report.json"

FINMIND_URL = "https://api.finmindtrade.com/api/v4/data"
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "").strip()
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "").strip()

ACCOUNT_EQUITY = 1_000_000.0
TMF_POINT_VALUE = 10.0
BASE_MAX_LOTS = 15
HARD_MAX_LOTS = 35
COST_PTS = 6.0

CORE_TECH_CODES = ["2317", "2454", "2308", "2382", "3711", "2303"]
CORE_FIN_CODES = ["2881", "2882", "2891", "2886"]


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
                time.sleep(3 * (attempt + 1))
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
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY", "").strip()
    if summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as f:
                f.write(md_text + "\n")
        except Exception as e:
            print(f"⚠️ 寫入 GITHUB_STEP_SUMMARY 失敗: {e}")


def park5_arr_calc(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


def compute_rolling_park5(hi_s, lo_s, cl_s):
    hi_a = np.asarray(hi_s, dtype=float)
    lo_a = np.asarray(lo_s, dtype=float)
    cl_a = np.asarray(cl_s, dtype=float)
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


def ensure_repo_caches_if_missing():
    """若在 GitHub Actions 獨立 Workflow 中缺少本地快取，嘗試呼叫既有模組補建"""
    if not os.path.exists(TX_1M_PATH) and dal is not None:
        for fn_name in ("ensure_tx_1m_cache", "load_or_update_tx_1m", "sync_tx_1m_cache"):
            fn = getattr(dal, fn_name, None)
            if callable(fn):
                try:
                    print(f"🔄 呼叫 daily_alpha_lab.{fn_name}() 建立 1m 快取...")
                    fn()
                    if os.path.exists(TX_1M_PATH):
                        break
                except Exception as e:
                    print(f"⚠️ {fn_name} 略過: {e}")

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


def load_5y_daily_tx_and_regime(start_date, end_date):
    """載入 5 年完整台指期日夜盤、加權現貨、外資/三大法人、選擇權特徵與零偷看歷史大盤溫度計 (0~100)"""
    tx_raw = finmind_get("TaiwanFuturesDaily", data_id="TX", start_date=start_date, end_date=end_date)
    if tx_raw.empty and os.path.exists(TX_1M_PATH):
        m1 = pd.read_parquet(TX_1M_PATH)
        m1["date"] = m1["date"].astype(str).str.slice(0, 10)
        m1["t5"] = m1["time"].astype(str).str.slice(0, 5)
        for c in ("open", "max", "min", "close"):
            m1[c] = pd.to_numeric(m1[c], errors="coerce")
        m1 = m1[m1["close"] > 0]
        day_b = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")].groupby("date", as_index=False).agg(
            day_open=("open", "first"), day_max=("max", "max"), day_min=("min", "min"), close=("close", "last")
        )
        day_b["open"] = day_b["day_open"]
        day_b["max"] = day_b["day_max"]
        day_b["min"] = day_b["day_min"]
        day_b["night_open"] = day_b["day_open"]
        day_b["night_max"] = day_b["day_max"]
        day_b["night_min"] = day_b["day_min"]
        tx = day_b.sort_values("date").reset_index(drop=True)
    else:
        if tx_raw.empty:
            raise RuntimeError("無法取得 TaiwanFuturesDaily 且無 tx_1m_5y.parquet")
        if "contract_date" in tx_raw.columns:
            cs = tx_raw["contract_date"].astype(str).str.strip()
            tx_raw = tx_raw[~cs.str.contains("/") & (cs.str.len() <= 6)].copy()
        for col in ("open", "max", "min", "close", "volume"):
            if col in tx_raw.columns:
                tx_raw[col] = tx_raw[col].apply(sfloat)
        tx_raw = tx_raw[(tx_raw["close"] > 0) & (tx_raw["date"].astype(str) >= start_date)].copy()
        if "trading_session" in tx_raw.columns:
            day_df = tx_raw[tx_raw["trading_session"] == "position"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
            night_df = tx_raw[tx_raw["trading_session"] == "after_market"].sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
        else:
            day_df = tx_raw.sort_values(["date", "volume"], ascending=[True, False]).drop_duplicates("date")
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
    tr = pd.concat([tx["max"] - tx["min"], (tx["max"] - prev_c).abs(), (tx["min"] - prev_c).abs()], axis=1).max(axis=1)
    tx["atr_3"] = tr.rolling(3, min_periods=1).mean().fillna(250.0)
    tx["park5"] = compute_rolling_park5(tx["day_max"], tx["day_min"], tx["close"])
    tx["ma20"] = tx["close"].rolling(20, min_periods=10).mean().bfill()
    tx["ma60"] = tx["close"].rolling(60, min_periods=20).mean().bfill()
    tx["bias_ma20"] = ((tx["close"] - tx["ma20"]) / tx["ma20"].replace(0, np.nan) * 100.0).fillna(0.0)
    tx["bias_ma60"] = ((tx["close"] - tx["ma60"]) / tx["ma60"].replace(0, np.nan) * 100.0).fillna(0.0)

    taiex = finmind_get("TaiwanStockPrice", data_id="TAIEX", start_date=start_date, end_date=end_date)
    if not taiex.empty and "close" in taiex.columns:
        taiex["date"] = taiex["date"].astype(str).str.slice(0, 10)
        taiex["idx_c"] = taiex["close"].apply(sfloat)
        tx = tx.merge(taiex.sort_values("date").drop_duplicates("date")[["date", "idx_c"]], on="date", how="left")
        tx["idx_c"] = tx["idx_c"].ffill().fillna(tx["close"])
        tx["basis_pct"] = ((tx["close"] - tx["idx_c"]) / tx["idx_c"].replace(0, np.nan) * 100.0).fillna(0.0)
    else:
        tx["idx_c"] = tx["close"]
        tx["basis_pct"] = 0.0
    tx["spot_ret_pct"] = ((tx["idx_c"] - tx["idx_c"].shift(1)) / tx["idx_c"].shift(1).replace(0, np.nan) * 100.0).fillna(0.0)

    inst = finmind_get("TaiwanStockTotalInstitutionalInvestors", start_date=start_date, end_date=end_date)
    if not inst.empty and {"date", "buy", "sell", "name"}.issubset(set(inst.columns)):
        inst["date"] = inst["date"].astype(str).str.slice(0, 10)
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        tx = tx.merge(inst.groupby("date")["diff_yi"].sum().rename("inst_total_yi"), on="date", how="left")
        f_sub = inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])]
        tx = tx.merge(f_sub.groupby("date")["diff_yi"].sum().rename("foreign_yi"), on="date", how="left")
    else:
        tx["inst_total_yi"], tx["foreign_yi"] = 0.0, 0.0
    tx["inst_total_yi"] = tx["inst_total_yi"].fillna(0.0)
    tx["foreign_yi"] = tx["foreign_yi"].fillna(0.0)
    tx["foreign_5d_yi"] = tx["foreign_yi"].rolling(5, min_periods=1).sum()

    if os.path.exists(TXO_FEAT_PATH):
        try:
            txo = pd.read_parquet(TXO_FEAT_PATH)
            txo["date"] = txo["date"].astype(str).str.slice(0, 10)
            keep_c = [c for c in ("date", "txo_pc_bias20", "txo_vix_chg") if c in txo.columns]
            tx = tx.merge(txo[keep_c].drop_duplicates("date"), on="date", how="left")
        except Exception:
            pass
    if "txo_pc_bias20" not in tx.columns:
        tx["txo_pc_bias20"] = np.nan
    if "txo_vix_chg" not in tx.columns:
        tx["txo_vix_chg"] = np.nan

    if os.path.exists(BREADTH_DAILY_PATH):
        try:
            bdf = pd.read_parquet(BREADTH_DAILY_PATH)
            bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
            bdf["tech_drain_spread"] = pd.to_numeric(bdf.get("tech_bk_ratio", 0), errors="coerce") - pd.to_numeric(bdf.get("tech_up_ratio", 0), errors="coerce")
            bdf["elec_fin_foreign_yi"] = pd.to_numeric(bdf.get("elec_fin_foreign_yi", 0), errors="coerce")
            tx = tx.merge(bdf[["date", "tech_drain_spread", "elec_fin_foreign_yi"]].drop_duplicates("date"), on="date", how="left")
        except Exception:
            pass
    if "tech_drain_spread" not in tx.columns:
        tx["tech_drain_spread"] = 0.0
        tx["elec_fin_foreign_yi"] = 0.0

    # 合成與還原每日大盤溫度計 (0~100)：優先讀取 public/market_regime_backtest.json 歷史序列，缺漏區段以零偷看技術+外資籌碼代理校準
    regime_hist_map = {}
    if os.path.exists(REGIME_PATH):
        try:
            with open(REGIME_PATH, "r", encoding="utf-8") as f:
                rjs = json.load(f)
            for key in ("history", "daily", "records", "backtest", "series"):
                arr = rjs.get(key)
                if isinstance(arr, list):
                    for it in arr:
                        if isinstance(it, dict) and it.get("date") and it.get("temperature") is not None:
                            regime_hist_map[str(it["date"])[:10]] = float(it["temperature"])
            lat = rjs.get("latest")
            if isinstance(lat, dict) and lat.get("date") and lat.get("temperature") is not None:
                regime_hist_map[str(lat["date"])[:10]] = float(lat["temperature"])
        except Exception:
            pass

    # 代理溫度計 (0~100)：50 基準 + MA20乖離分(±18) + MA60趨勢分(±14) + 外資5日買賣分(±14) + 選擇權PC分(±4)
    proxy_temp = (
        50.0
        + np.clip(tx["bias_ma20"].to_numpy(float) * 4.2, -18.0, 18.0)
        + np.where(tx["close"] >= tx["ma60"], 8.0, -8.0)
        + np.where(tx["ma20"] >= tx["ma60"], 6.0, -6.0)
        + np.clip(tx["foreign_5d_yi"].to_numpy(float) / 35.0, -14.0, 14.0)
        + np.clip(tx["txo_pc_bias20"].fillna(0.0).to_numpy(float) * 0.4, -4.0, 4.0)
    )
    proxy_temp = np.clip(np.round(proxy_temp, 1), 5.0, 95.0)
    tx["temp_eod"] = [regime_hist_map.get(d, p) for d, p in zip(tx["date"], proxy_temp)]
    # 嚴格零偷看：第 T 日盤中與 08:45 進場僅能得知 T-1 收盤確立之溫度！
    tx["temp_known"] = tx["temp_eod"].shift(1).fillna(50.0)
    return tx


def simulate_daily_and_overnight_futures(tx, m1_df=None):
    """回測 S8, S7, H1, N1 四支日線/隔夜台指主力（嚴格對齊 run_live_strategies.py 零偷看進出場規則）"""
    trades = []
    n = len(tx)
    dates = tx["date"].tolist()

    m1_night_lookup = {}
    if m1_df is not None and not m1_df.empty:
        # 預先索引夜盤 1m 供 N1 精確停損檢核
        for d_val, grp in m1_df.groupby("date"):
            m1_night_lookup[str(d_val)] = grp

    h1_pos = None

    for i in range(60, n):
        cur = tx.iloc[i]
        prv = tx.iloc[i - 1]
        d_cur = str(cur["date"])
        d_prv = str(prv["date"])
        dt_cur = datetime.strptime(d_cur, "%Y-%m-%d")

        # --- 1. H1 空頭季線護盾狀態機管理（支援隔夜跳空、盤中Parkinson吊燈、收盤站回MA20隔早08:45平倉） ---
        if h1_pos is not None:
            h1_pos["days_held"] += 1
            en_p = h1_pos["entry_price"]
            cur_stop_p = h1_pos["cur_stop_price"]
            chand_w = h1_pos["chand_w"]
            exited, ex_p, reason = False, float(cur["close"]), ""

            if h1_pos["pending_ma20_exit"]:
                if float(cur["night_open"]) >= cur_stop_p:
                    exited, ex_p, reason = True, float(cur["night_open"]), "夜盤跳空觸吊燈"
                elif float(cur["night_max"]) >= cur_stop_p:
                    exited, ex_p, reason = True, cur_stop_p, "夜盤觸吊燈"
                else:
                    exited, ex_p, reason = True, float(cur["day_open"]), "站回MA20隔早08:45解除"
            else:
                segs = (
                    [("日盤", float(cur["day_open"]), float(cur["day_max"]), float(cur["day_min"]))]
                    if h1_pos["days_held"] == 1
                    else [
                        ("夜盤", float(cur["night_open"]), float(cur["night_max"]), float(cur["night_min"])),
                        ("日盤", float(cur["day_open"]), float(cur["day_max"]), float(cur["day_min"])),
                    ]
                )
                for s_idx, (sname, sop, shi, slo) in enumerate(segs):
                    first_seg = (h1_pos["days_held"] == 1 and s_idx == 0)
                    if (not first_seg) and sop >= cur_stop_p:
                        exited, ex_p, reason = True, sop, f"{sname}跳空觸吊燈"
                        break
                    if shi >= cur_stop_p:
                        exited, ex_p, reason = True, cur_stop_p, f"{sname}觸吊燈"
                        break
                    if slo < h1_pos["best_lo"]:
                        h1_pos["best_lo"] = slo
                        # 同步記錄是否曾達到 +1.2R 浮盈（供 C1 金字塔加碼模擬）
                        if (en_p - slo) >= 1.2 * h1_pos["init_sl"]:
                            h1_pos["reached_12r"] = True

                if (not exited) and h1_pos["days_held"] >= 25:
                    exited, ex_p, reason = True, float(cur["close"]), "抱滿25日平倉"

            if exited:
                raw_pts = en_p - ex_p
                net_pts = round(raw_pts - COST_PTS, 1)
                # 計算若啟用 C1 浮盈 +1.2R 免風險加碼 (+0.75x) 之加碼腿損益
                pyr_extra_pts = 0.0
                if h1_pos["reached_12r"]:
                    leg2_en = en_p - 1.2 * h1_pos["init_sl"]
                    # 若最終以高於保本保護線出場，加碼腿最差鎖在 -0.65R (與第1腿 +0.55R 互抵零額外風險)
                    leg2_raw = max(-0.65 * h1_pos["init_sl"], leg2_en - ex_p)
                    pyr_extra_pts = round(0.75 * (leg2_raw - COST_PTS), 1)

                trades.append({
                    "strat_id": "H1", "asset": "futures", "direction": "放空", "dir_sign": -1,
                    "entry_date": h1_pos["entry_date"], "exit_date": d_cur,
                    "entry_ts": int(np.datetime64(h1_pos["entry_date"], "D").astype(int)) * 1440 + 525,
                    "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 825,
                    "risk_pct": 0.0050, "stop_pts": h1_pos["init_sl"],
                    "base_lots": h1_pos["base_lots"], "net_pts": net_pts,
                    "pyramid_extra_pts": pyr_extra_pts, "uncapped_trend": True,
                    "temp_at_entry": h1_pos["temp_at_entry"], "exit_reason": reason,
                })
                h1_pos = None
            else:
                h1_pos["cur_stop_price"] = round(min(cur_stop_p, h1_pos["best_lo"] + chand_w), 1)
                if float(cur["close"]) > float(cur["ma20"]):
                    h1_pos["pending_ma20_exit"] = True

        # 若 H1 空手，檢查昨日 T-1 是否觸發 H1 空頭季線護盾，於今日 T 08:45 進場
        if h1_pos is None:
            if (float(prv["close"]) < float(prv["ma60"])) and (float(prv["ma20"]) < float(prv["ma60"])) and (float(prv["foreign_5d_yi"]) <= -150.0):
                p5_ref = float(prv["park5"])
                sl_h1 = round(float(np.clip(p5_ref * 1.30, 90.0, 900.0)), 0)
                chand_h1 = round(float(np.clip(p5_ref * 2.00, 120.0, 1200.0)), 0)
                lots_h1 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0050) // (sl_h1 * TMF_POINT_VALUE))))
                op_p = float(cur["day_open"])
                reached_d1 = (op_p - float(cur["day_min"])) >= 1.2 * sl_h1
                if float(cur["day_max"]) >= op_p + sl_h1:
                    # 首日盤中即觸初損
                    trades.append({
                        "strat_id": "H1", "asset": "futures", "direction": "放空", "dir_sign": -1,
                        "entry_date": d_cur, "exit_date": d_cur,
                        "entry_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 525,
                        "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 825,
                        "risk_pct": 0.0050, "stop_pts": sl_h1,
                        "base_lots": lots_h1, "net_pts": round(-sl_h1 - COST_PTS, 1),
                        "pyramid_extra_pts": 0.0, "uncapped_trend": True,
                        "temp_at_entry": float(prv["temp_eod"]), "exit_reason": "首日觸初損",
                    })
                else:
                    best_lo = min(op_p, float(cur["day_min"]))
                    h1_pos = {
                        "entry_date": d_cur, "entry_price": op_p, "init_sl": sl_h1,
                        "chand_w": chand_h1, "best_lo": best_lo,
                        "cur_stop_price": round(min(op_p + sl_h1, best_lo + chand_h1), 1),
                        "days_held": 1, "base_lots": lots_h1, "reached_12r": reached_d1,
                        "pending_ma20_exit": bool(float(cur["close"]) > float(cur["ma20"])),
                        "temp_at_entry": float(prv["temp_eod"]),
                    }

        # --- 2. S8 月結算日偏多順勢 (08:45 進 -> 13:45 平) ---
        if is_third_wednesday(dt_cur) and float(prv["bias_ma20"]) > 0.0 and float(prv["foreign_yi"]) > 0.0:
            atr3 = float(prv["atr_3"])
            sl_s8 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s8 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.010) // (sl_s8 * TMF_POINT_VALUE))))
            op_p, hi_p, lo_p, cl_p = float(cur["day_open"]), float(cur["day_max"]), float(cur["day_min"]), float(cur["close"])
            if (op_p - lo_p) >= sl_s8:
                raw_pts, rsn = -sl_s8, "日盤觸停損"
            else:
                raw_pts, rsn = cl_p - op_p, "結算尾盤平倉"
            trades.append({
                "strat_id": "S8", "asset": "futures", "direction": "做多", "dir_sign": 1,
                "entry_date": d_cur, "exit_date": d_cur,
                "entry_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 525,
                "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 825,
                "risk_pct": 0.010, "stop_pts": sl_s8, "base_lots": lots_s8,
                "net_pts": round(raw_pts - COST_PTS, 1), "pyramid_extra_pts": 0.0,
                "uncapped_trend": False, "temp_at_entry": float(prv["temp_eod"]), "exit_reason": rsn,
            })

        # --- 3. S7 法人賣超正價差空 (TXO濾網, 08:45 進 -> 13:45 平) ---
        pc_b = prv.get("txo_pc_bias20")
        vix_c = prv.get("txo_vix_chg")
        if (float(prv["inst_total_yi"]) < -100.0) and (float(prv["basis_pct"]) > 0.25) and pd.notna(pc_b) and (float(pc_b) < 0.0):
            high_conv = pd.notna(vix_c) and (float(vix_c) > 0.0)
            r_pct = 0.010 if high_conv else 0.005
            atr3 = float(prv["atr_3"])
            sl_s7 = round(float(np.clip(min(atr3 * 0.6, 500.0), 80.0, 500.0)), 0)
            lots_s7 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_s7 * TMF_POINT_VALUE))))
            op_p, hi_p, cl_p = float(cur["day_open"]), float(cur["day_max"]), float(cur["close"])
            if (hi_p - op_p) >= sl_s7:
                raw_pts, rsn = -sl_s7, "日盤觸停損"
            else:
                raw_pts, rsn = op_p - cl_p, "抱滿1日平倉"
            trades.append({
                "strat_id": "S7", "asset": "futures", "direction": "放空", "dir_sign": -1,
                "entry_date": d_cur, "exit_date": d_cur,
                "entry_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 525,
                "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 825,
                "risk_pct": r_pct, "stop_pts": sl_s7, "base_lots": lots_s7,
                "net_pts": round(raw_pts - COST_PTS, 1), "pyramid_extra_pts": 0.0,
                "uncapped_trend": False, "temp_at_entry": float(prv["temp_eod"]), "exit_reason": rsn,
            })

        # --- 4. N1 15:15 外資大買夜盤順勢多 (d_prv 15:15 進 -> d_cur 08:45 平) ---
        if (float(prv["foreign_yi"]) >= 150.0) and (float(prv["bias_ma20"]) > 0.0) and (float(prv["day_ret_1d"]) > 0.0):
            p5_ref = float(prv["park5"])
            sl_n1 = round(float(np.clip(p5_ref * 0.60, 90.0, 500.0)), 0)
            lots_n1 = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0075) // (sl_n1 * TMF_POINT_VALUE))))
            ex_0845 = float(cur["day_open"])
            raw_pnl, rsn = None, "08:45開盤平倉"

            if m1_night_lookup:
                g_aft = m1_night_lookup.get(d_prv)
                aft = g_aft[g_aft["t5"] >= "15:15"] if g_aft is not None else pd.DataFrame()
                # 收集跨午夜至 d_cur 05:00 之所有夜盤 1m
                morn_frames = []
                dt_iter = datetime.strptime(d_prv, "%Y-%m-%d") + timedelta(days=1)
                while dt_iter <= dt_cur:
                    ds_it = dt_iter.strftime("%Y-%m-%d")
                    g_m = m1_night_lookup.get(ds_it)
                    if g_m is not None:
                        morn_frames.append(g_m[g_m["t5"] <= "05:00"])
                    dt_iter += timedelta(days=1)
                path = pd.concat([aft] + morn_frames, ignore_index=True) if (not aft.empty or morn_frames) else pd.DataFrame()
                if len(path) >= 15:
                    ops = path["open"].to_numpy(float)
                    los = path["min"].to_numpy(float)
                    en_p = float(ops[0])
                    for k in range(len(ops)):
                        if k > 0 and (ops[k] - en_p) <= -sl_n1:
                            raw_pnl, rsn = float(ops[k] - en_p), "夜盤跳空觸損"
                            break
                        if (los[k] - en_p) <= -sl_n1:
                            raw_pnl, rsn = -sl_n1, "夜盤觸損"
                            break
                    if raw_pnl is None:
                        raw_pnl = ex_0845 - en_p

            if raw_pnl is None:
                en_p = float(cur["night_open"])
                if (en_p - float(cur["night_min"])) >= sl_n1:
                    raw_pnl, rsn = -sl_n1, "夜盤觸損"
                else:
                    raw_pnl = ex_0845 - en_p

            trades.append({
                "strat_id": "N1", "asset": "futures", "direction": "做多", "dir_sign": 1,
                "entry_date": d_prv, "exit_date": d_cur,
                "entry_ts": int(np.datetime64(d_prv, "D").astype(int)) * 1440 + 915,
                "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 525,
                "risk_pct": 0.0075, "stop_pts": sl_n1, "base_lots": lots_n1,
                "net_pts": round(float(raw_pnl) - COST_PTS, 1), "pyramid_extra_pts": 0.0,
                "uncapped_trend": False, "temp_at_entry": float(prv["temp_eod"]), "exit_reason": rsn,
            })

    return trades


def simulate_intraday_i2b_i6(tx, m1_df):
    """回測 09:15 I2b v2.0 雙軌聯防空 與 09:30 I6 電子擴散多（1m 逐棒精確模擬）"""
    if m1_df is None or m1_df.empty or not os.path.exists(INTRADAY_FEAT_PATH):
        print("⚠️ 缺少 tx_1m_5y 或 intraday_breadth_features，略過 I2b / I6 逐棒回測。")
        return []

    fdf = pd.read_parquet(INTRADAY_FEAT_PATH)
    fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
    f_map = fdf.drop_duplicates("date").set_index("date").to_dict("index")

    day_m = m1_df[(m1_df["t5"] >= "08:45") & (m1_df["t5"] <= "13:45")].sort_values(["date", "t5"])
    by_day = {d: grp for d, grp in day_m.groupby("date")}

    tx_idx = tx.set_index("date")
    tx_dates = tx["date"].tolist()
    trades = []

    for i in range(5, len(tx_dates)):
        d_cur = tx_dates[i]
        d_prv = tx_dates[i - 1]
        if d_cur not in f_map or d_cur not in by_day:
            continue
        r = f_map[d_cur]
        g1m = by_day[d_cur]
        if len(g1m) < 40:
            continue

        prv_row = tx_idx.loc[d_prv]
        p5_ref = float(prv_row["park5"])
        temp_kn = float(prv_row["temp_eod"])
        wd = datetime.strptime(d_cur, "%Y-%m-%d").weekday()

        # 軌二跨日電子失血乾柴 (嚴格取自 d_prv)
        drain = float(prv_row.get("tech_drain_spread", 0.0) or 0.0)
        ef_yi = float(prv_row.get("elec_fin_foreign_yi", 0.0) or 0.0)
        prv_b20 = float(prv_row.get("bias_ma20", 0.0) or 0.0)
        t2_armed = (drain >= 0.25) and (ef_yi <= -15.0) and (prv_b20 < 2.5)

        gap_v = float(r.get("tx_gap_pct", 0.0) or 0.0)
        tsmc15 = float(r.get("s15_tsmc_ret", 0.0) or 0.0)
        tbk15 = float(r.get("s15_tech_bk", 0.0) or 0.0)

        hit_t1 = (gap_v >= 0.15) and (tsmc15 <= 0.0) and (tbk15 >= 0.65)
        hit_t2 = t2_armed and (gap_v > -0.35) and (tbk15 >= 0.50)

        if wd != 2 and (hit_t1 or hit_t2):
            r_pct = 0.0100 if hit_t1 else 0.0075
            sl_pts = round(float(np.clip(p5_ref * 0.55, 70.0, 900.0)), 0)
            tp_pts = round(sl_pts * 1.5, 0)
            lots = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (sl_pts * TMF_POINT_VALUE))))
            sub = g1m[(g1m["t5"] >= "09:16") & (g1m["t5"] <= "13:30")]
            if len(sub) >= 15:
                ops, his, los, cls = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)
                en_p = float(ops[0])
                raw_p, rsn = None, "13:30收盤平倉"
                for k in range(len(ops)):
                    if k > 0 and (en_p - ops[k]) <= -sl_pts:
                        raw_p, rsn = en_p - ops[k], "跳空觸損"
                        break
                    if (en_p - his[k]) <= -sl_pts:
                        raw_p, rsn = -sl_pts, "盤中觸損"
                        break
                    if (en_p - los[k]) >= tp_pts:
                        raw_p, rsn = tp_pts, "達1.5R停利"
                        break
                if raw_p is None:
                    raw_p = en_p - float(cls[-1])
                trades.append({
                    "strat_id": "I2b", "asset": "futures", "direction": "放空", "dir_sign": -1,
                    "entry_date": d_cur, "exit_date": d_cur,
                    "entry_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 556,
                    "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 810,
                    "risk_pct": r_pct, "stop_pts": sl_pts, "base_lots": lots,
                    "net_pts": round(float(raw_p) - COST_PTS, 1), "pyramid_extra_pts": 0.0,
                    "uncapped_trend": False, "temp_at_entry": temp_kn, "exit_reason": rsn,
                })

        # I6: 09:30 平開強電子擴散多
        g30 = g1m[g1m["t5"] <= "09:30"]
        if not g30.empty:
            hi30, lo30, cl30 = float(g30["max"].max()), float(g30["min"].min()), float(g30.iloc[-1]["close"])
            pos30 = (cl30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        else:
            pos30 = 0.5
        tech30 = float(r.get("s30_tech_ret", 0.0) or 0.0)
        cbk30 = float(r.get("s30_core_bk", 1.0) if r.get("s30_core_bk") is not None else 1.0)

        if (-0.25 < gap_v <= 0.80) and (pos30 >= 0.65) and (tech30 >= 0.35) and (cbk30 <= 0.25):
            sl_pts = round(float(np.clip(p5_ref * 0.55, 70.0, 900.0)), 0)
            tp_pts = round(sl_pts * 1.5, 0)
            lots = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * 0.0075) // (sl_pts * TMF_POINT_VALUE))))
            sub = g1m[(g1m["t5"] >= "09:31") & (g1m["t5"] <= "13:30")]
            if len(sub) >= 15:
                ops, his, los, cls = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)
                en_p = float(ops[0])
                raw_p, rsn = None, "13:30收盤平倉"
                for k in range(len(ops)):
                    if k > 0 and (ops[k] - en_p) <= -sl_pts:
                        raw_p, rsn = ops[k] - en_p, "跳空觸損"
                        break
                    if (los[k] - en_p) <= -sl_pts:
                        raw_p, rsn = -sl_pts, "盤中觸損"
                        break
                    if (his[k] - en_p) >= tp_pts:
                        raw_p, rsn = tp_pts, "達1.5R停利"
                        break
                if raw_p is None:
                    raw_p = float(cls[-1]) - en_p
                trades.append({
                    "strat_id": "I6", "asset": "futures", "direction": "做多", "dir_sign": 1,
                    "entry_date": d_cur, "exit_date": d_cur,
                    "entry_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 571,
                    "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 810,
                    "risk_pct": 0.0075, "stop_pts": sl_pts, "base_lots": lots,
                    "net_pts": round(float(raw_p) - COST_PTS, 1), "pyramid_extra_pts": 0.0,
                    "uncapped_trend": False, "temp_at_entry": temp_kn, "exit_reason": rsn,
                })

    return trades


def simulate_convex_trio_5y(tx, m1_df):
    """回測 A2 (30m), A1 (15m), A3L (15m) 全天候不對稱三核 + 同向雙槽鎖 + C1 浮盈免風險金字塔加碼模擬"""
    if m1_df is None or m1_df.empty:
        return []
    import run_live_strategies as rls
    tfs = rls._resample_recent_15_30_from_1m(m1_df)
    if not tfs:
        return []
    df15, df30 = tfs[15], tfs[30]
    sig_a2, sig_a1, sig_a3l = rls._gen_live_convex_signals(df15, df30)

    L_WIDE_15M  = {"sl_m": 0.50, "be_r": 1.6, "tr_trig_r": 2.2, "tr_back_r": 1.25, "tp_r": None, "hold_bars": 64}
    S_FAST_15M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.80, "tp_r": 3.5,  "hold_bars": 18}
    L_SWING_30M = {"sl_m": 0.55, "be_r": 1.8, "tr_trig_r": 2.3, "tr_back_r": 1.30, "tp_r": None, "hold_bars": 72}
    S_FAST_30M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.85, "tp_r": 3.2,  "hold_bars": 16}

    temp_map = tx.set_index("date")["temp_known"].to_dict()

    def _trace_with_pyramid(df_tf, sig_dir, l_cfg, s_cfg, sid, r_pct, b_mins):
        n = len(df_tf)
        ops, his, los, cls = df_tf["open"].to_numpy(float), df_tf["high"].to_numpy(float), df_tf["low"].to_numpy(float), df_tf["close"].to_numpy(float)
        p5s = df_tf["park5"].to_numpy(float)
        dates, end_dates = df_tf["date"].to_numpy(str), df_tf["end_date"].to_numpy(str)
        ts_s, ts_e = df_tf["ts_min"].to_numpy(np.int64), df_tf["end_ts_min"].to_numpy(np.int64)

        out, next_free = [], 40
        for i in range(40, n - 1):
            if i < next_free or sig_dir[i] == 0:
                continue
            en_i = i + 1
            d_sign = int(sig_dir[i])
            en_p = float(ops[en_i])
            if en_p <= 0:
                continue
            ec = l_cfg if d_sign == 1 else s_cfg
            init_sl = round(float(np.clip(float(p5s[i]) * ec["sl_m"], 70.0, 900.0)), 0)
            cur_sl = init_sl
            best_pnl = 0.0
            tp_r = ec.get("tp_r")
            tp_pts = (init_sl * tp_r) if tp_r is not None else 1e9
            hold_bars = int(ec["hold_bars"])
            target_end_i = en_i + hold_bars - 1
            if target_end_i > n - 1:
                break

            # C1 金字塔狀態：僅無停利上限之多方順勢單 (tp_r is None) 達 +1.2R 時加碼 +0.75x 並移至 +0.55R 零風險共損點
            uncapped = (tp_r is None)
            pyr_active = False
            pyr_sl_from_en = 0.55 * init_sl  # 相對於第1筆進場價鎖住 +0.55R
            pyr_done, pyr_raw_pnl = False, 0.0

            raw_pnl, ex_i, rsn = None, target_end_i, "到期平倉"
            for j in range(en_i, target_end_i + 1):
                if j > en_i:
                    op_pnl = d_sign * (float(ops[j]) - en_p)
                    if pyr_active and (not pyr_done) and op_pnl <= pyr_sl_from_en:
                        pyr_done, pyr_raw_pnl = True, (op_pnl - 1.2 * init_sl)
                    if op_pnl <= -cur_sl:
                        raw_pnl, ex_i, rsn = op_pnl, j, "跳空出場"
                        break
                    if op_pnl >= tp_pts:
                        raw_pnl, ex_i, rsn = op_pnl, j, "跳空停利"
                        break

                worst_pnl = d_sign * ((float(los[j]) - en_p) if d_sign == 1 else (float(his[j]) - en_p))
                peak_bar = d_sign * ((float(his[j]) - en_p) if d_sign == 1 else (float(los[j]) - en_p))

                if pyr_active and (not pyr_done) and worst_pnl <= pyr_sl_from_en:
                    pyr_done, pyr_raw_pnl = True, -0.65 * init_sl

                if worst_pnl <= -cur_sl:
                    raw_pnl, ex_i, rsn = -cur_sl, j, ("吊燈鎖利" if cur_sl <= 0 else "觸損")
                    break
                if peak_bar >= tp_pts:
                    raw_pnl, ex_i, rsn = tp_pts, j, "目標停利"
                    break

                if peak_bar > best_pnl:
                    best_pnl = peak_bar
                if uncapped and (not pyr_active) and best_pnl >= 1.2 * init_sl:
                    pyr_active = True
                if ec.get("be_r") is not None and best_pnl >= ec["be_r"] * init_sl:
                    cur_sl = min(cur_sl, -round(0.08 * init_sl, 1))
                if ec.get("tr_trig_r") is not None and best_pnl >= ec["tr_trig_r"] * init_sl:
                    cur_sl = min(cur_sl, -round(best_pnl - ec["tr_back_r"] * init_sl, 1))

            if raw_pnl is None:
                raw_pnl = d_sign * (float(cls[target_end_i]) - en_p)
                ex_i = target_end_i

            if pyr_active and (not pyr_done):
                pyr_raw_pnl = raw_pnl - 1.2 * init_sl

            next_free = ex_i
            lots = max(1, min(BASE_MAX_LOTS, int((ACCOUNT_EQUITY * r_pct) // (init_sl * TMF_POINT_VALUE))))
            pyr_extra = round(0.75 * (pyr_raw_pnl - COST_PTS), 1) if pyr_active else 0.0

            out.append({
                "strat_id": sid, "asset": "futures",
                "direction": "做多" if d_sign == 1 else "放空", "dir_sign": d_sign,
                "entry_date": str(dates[en_i]), "exit_date": str(end_dates[ex_i]),
                "entry_ts": int(ts_s[en_i]), "exit_ts": int(ts_e[ex_i]),
                "risk_pct": r_pct, "stop_pts": init_sl, "base_lots": lots,
                "net_pts": round(float(raw_pnl) - COST_PTS, 1),
                "pyramid_extra_pts": pyr_extra, "uncapped_trend": uncapped,
                "temp_at_entry": float(temp_map.get(str(dates[en_i]), 50.0)),
                "exit_reason": rsn,
            })
        return out

    cands = []
    cands.extend(_trace_with_pyramid(df30, sig_a2, L_SWING_30M, S_FAST_30M, "A2", 0.0030, 30))
    cands.extend(_trace_with_pyramid(df15, sig_a1, L_WIDE_15M, S_FAST_15M, "A1", 0.0035, 15))
    cands.extend(_trace_with_pyramid(df15, sig_a3l, L_WIDE_15M, S_FAST_15M, "A3L", 0.0030, 15))

    prio = {"A2": 0, "A1": 1, "A3L": 2}
    cands.sort(key=lambda x: (x["entry_ts"], prio.get(x["strat_id"], 9)))
    accepted, active_slots = [], []
    for tr in cands:
        active_slots = [(ext, d) for (ext, d) in active_slots if ext > tr["entry_ts"]]
        if sum(1 for (_, d) in active_slots if d == tr["dir_sign"]) >= 2:
            continue
        accepted.append(tr)
        active_slots.append((tr["exit_ts"], tr["dir_sign"]))
    return accepted


def simulate_stock_3_strategies(tx):
    """回測個股 3 支主力 (M1 v2.0 3年逐季Walk-Forward盲測 + S2 現有5m快取實測 + S1 樣本外帳本實測)"""
    stock_trades = []
    temp_map = tx.set_index("date")["temp_eod"].to_dict()

    # 1. M1 v2.0 (3年逐季 Walk-Forward 隔離帶盲測，5槽×10萬，首日起 -1.8×ATR10 吊燈 + 冷卻3日+收紅防呆 + 溫度<45護盾)
    if os.path.exists(STOCK_5Y_PATH):
        try:
            import run_t20_forward_lgb as m1_mod
            import lightgbm as lgb
            sdf = pd.read_parquet(STOCK_5Y_PATH)
            ic = "code" if "code" in sdf.columns else "stock_id"
            sdf["code"] = sdf[ic].astype(str).str.strip()
            sdf["date"] = sdf["date"].astype(str).str.slice(0, 10)
            for col in ("open", "max", "min", "close"):
                if col in sdf.columns:
                    sdf[col] = pd.to_numeric(sdf[col], errors="coerce")
            sdf = sdf[sdf["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"]).reset_index(drop=True)
            sdf["vol_lots"] = pd.to_numeric(sdf["vol_lots"], errors="coerce").fillna(0.0) if "vol_lots" in sdf.columns else (pd.to_numeric(sdf.get("Trading_Volume", 0), errors="coerce").fillna(0.0) / 1000.0)

            feat_df, all_factors = m1_mod.build_candidate_factors(sdf)
            for f in all_factors:
                feat_df[f] = feat_df[f].replace([np.inf, -np.inf], np.nan)

            all_d = sorted(feat_df["date"].unique().tolist())
            if len(all_d) >= 320:
                wf_start_idx = max(260, len(all_d) - 750)  # 近 ~3 年 OOS 盲測
                oos_dates = all_d[wf_start_idx:]
                # 逐季重訓一次 (20交易日 Purge Embargo 嚴防 T+20 標籤偷看)
                quarters = sorted({d[:7] for d in oos_dates})[::3]
                q_models = {}
                for q_ym in quarters:
                    q_first_d = next(d for d in oos_dates if d >= q_ym)
                    q_pos = all_d.index(q_first_d)
                    purge_end_d = all_d[max(0, q_pos - 22)]
                    tr_sub = feat_df[(feat_df["date"] <= purge_end_d) & feat_df["fwd_ret_20d"].notna()]
                    if len(tr_sub) < 3000:
                        continue
                    picked = m1_mod.select_top_factors(tr_sub, all_factors)
                    act_f = picked["factor"].tolist() if not picked.empty else all_factors[:9]
                    tr_clean = tr_sub.dropna(subset=act_f + ["target_win_20d", "fwd_ret_20d"])
                    if len(tr_clean) < 2000:
                        continue
                    cls_m = lgb.LGBMClassifier(**m1_mod.LGB_CLS_PARAMS)
                    cls_m.fit(tr_clean[act_f], tr_clean["target_win_20d"].astype(int))
                    reg_m = lgb.LGBMRegressor(**m1_mod.LGB_REG_PARAMS)
                    reg_m.fit(tr_clean[act_f], np.clip(tr_clean["fwd_ret_20d"].to_numpy(float), -15.0, 25.0))
                    q_models[q_ym] = (act_f, cls_m, reg_m)

                if q_models:
                    q_keys = sorted(q_models.keys())
                    oos_sub = feat_df[feat_df["date"].isin(set(oos_dates))].copy()
                    daily_top5 = {}
                    for q_i, q_k in enumerate(q_keys):
                        nxt_q = q_keys[q_i + 1] if (q_i + 1 < len(q_keys)) else "9999-99"
                        act_f, cm, rm = q_models[q_k]
                        seg = oos_sub[(oos_sub["date"].str.slice(0, 7) >= q_k) & (oos_sub["date"].str.slice(0, 7) < nxt_q)].dropna(subset=act_f).copy()
                        if seg.empty:
                            continue
                        seg["prob"] = cm.predict_proba(seg[act_f])[:, 1]
                        seg["exp_r"] = rm.predict(seg[act_f])
                        for d_v, grp in seg.groupby("date"):
                            daily_top5[str(d_v)] = grp.sort_values(["prob", "exp_r"], ascending=[False, False]).head(5)["code"].tolist()

                    # 5槽×10萬 逐日組合模擬
                    by_date_px = {
                        str(d_v): grp.set_index("code")[["open", "max", "min", "close", "ret_1d", "atr10_pct"]].to_dict("index")
                        for d_v, grp in oos_sub.groupby("date")
                    }
                    open_slots = []
                    stop_cd_map = {}  # code -> last_stop_idx
                    pending_buys = []

                    for d_idx, d_cur in enumerate(oos_dates):
                        px_today = by_date_px.get(d_cur, {})
                        # 09:00 執行前晚排隊新單
                        for pb in pending_buys:
                            if len(open_slots) >= 5 or any(s["code"] == pb["code"] for s in open_slots):
                                continue
                            q = px_today.get(pb["code"])
                            if not q or not (q["open"] > 0):
                                continue
                            atr_v = float(q.get("atr10_pct") or 5.0)
                            sl_w = float(np.clip(1.8 * atr_v, 8.0, 14.0)) / 100.0
                            open_slots.append({
                                "code": pb["code"], "entry_date": d_cur, "entry_p": float(q["open"]),
                                "peak_p": float(q["open"]), "sl_w": sl_w,
                                "stop_p": float(q["open"]) * (1.0 - sl_w), "days": 0,
                                "temp_at_entry": pb["temp"],
                            })
                        pending_buys = []

                        # 盤中/收盤檢核吊燈與 20 日到期
                        still = []
                        for pos in open_slots:
                            q = px_today.get(pos["code"])
                            if not q:
                                still.append(pos)
                                continue
                            pos["days"] += 1
                            hit_sl = float(q["min"]) <= pos["stop_p"]
                            hit_t = pos["days"] >= 20
                            if hit_sl or hit_t:
                                ex_p = pos["stop_p"] if hit_sl else float(q["close"])
                                net_pct = (ex_p - pos["entry_p"]) / pos["entry_p"] * 100.0 - 0.25
                                net_ntd = round(100_000.0 * (net_pct / 100.0), 0)
                                if hit_sl:
                                    stop_cd_map[pos["code"]] = d_idx
                                stock_trades.append({
                                    "strat_id": "M1", "asset": "stock", "direction": "做多", "dir_sign": 1,
                                    "entry_date": pos["entry_date"], "exit_date": d_cur,
                                    "entry_ts": int(np.datetime64(pos["entry_date"], "D").astype(int)) * 1440 + 540,
                                    "exit_ts": int(np.datetime64(d_cur, "D").astype(int)) * 1440 + 810,
                                    "alloc_ntd": 100_000.0, "net_pct": round(net_pct, 2), "base_ntd": net_ntd,
                                    "temp_at_entry": pos["temp_at_entry"],
                                    "exit_reason": "吊燈停損" if hit_sl else "T+20到期",
                                })
                            else:
                                pos["peak_p"] = max(pos["peak_p"], float(q["max"]))
                                pos["stop_p"] = max(pos["stop_p"], pos["peak_p"] * (1.0 - pos["sl_w"]))
                                still.append(pos)
                        open_slots = still

                        # 盤後選股排隊 (溫度 >= 45 才開新倉，每日最多補 2 槽)
                        t_now = float(temp_map.get(d_cur, 50.0))
                        if t_now >= 45.0 and len(open_slots) < 5:
                            occ = {s["code"] for s in open_slots}
                            added = 0
                            for cand_c in daily_top5.get(d_cur, []):
                                if cand_c in occ or (len(open_slots) + added) >= 5 or added >= 2:
                                    continue
                                last_st = stop_cd_map.get(cand_c)
                                if last_st is not None:
                                    if (d_idx - last_st) < 3:
                                        continue
                                    q_c = px_today.get(cand_c, {})
                                    if float(q_c.get("ret_1d", 0.0) or 0.0) <= 0.0:
                                        continue
                                pending_buys.append({"code": cand_c, "temp": t_now})
                                occ.add(cand_c)
                                added += 1
        except Exception as e:
            print(f"⚠️ M1 Walk-Forward 回測略過: {e}")

    # 2. S2 隔日沖爆量破VWAP空 (掃描所有本地 stock_5m 月檔與日檔)
    m_files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet")))
    d_files = sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    all_5m_files = m_files + d_files[-15:]
    if all_5m_files:
        try:
            frames = [pd.read_parquet(fp, columns=["code", "date", "time", "open", "high", "low", "close", "volume"]) for fp in all_5m_files]
            df5 = pd.concat(frames, ignore_index=True)
            df5["code"] = df5["code"].astype(str).str.strip()
            df5["date"] = df5["date"].astype(str).str.slice(0, 10)
            df5["time"] = df5["time"].astype(str).str.slice(0, 5)
            df5 = df5[(df5["code"].str.len() == 4) & df5["code"].str.isdigit() & (~df5["code"].str.startswith(("00", "28", "58", "60")))].drop_duplicates(["code", "date", "time"])
            daily5 = df5.groupby(["code", "date"], as_index=False).agg(d_close=("close", "last"), d_vol=("volume", "sum")).sort_values(["code", "date"])
            daily5["prev_c"] = daily5.groupby("code")["d_close"].shift(1)
            daily5["prev2_c"] = daily5.groupby("code")["d_close"].shift(2)
            daily5["prev_vol"] = daily5.groupby("code")["d_vol"].shift(1)
            daily5["prev_ret"] = (daily5["prev_c"] - daily5["prev2_c"]) / daily5["prev2_c"] * 100.0
            daily5["prev_amt"] = daily5["prev_c"] * daily5["prev_vol"]
            base_cands = daily5[(daily5["prev_c"] >= 15.0) & (daily5["prev_amt"] >= 8e7) & (daily5["prev_vol"] > 0) & (daily5["prev_ret"] >= 5.5)].copy()
            if not base_cands.empty:
                sub5 = df5.merge(base_cands[["code", "date", "prev_c", "prev_vol"]], on=["code", "date"], how="inner")
                sub5["tp_v"] = ((sub5["high"].astype(float) + sub5["low"].astype(float) + sub5["close"].astype(float)) / 3.0) * sub5["volume"].astype(float)
                s15 = sub5[sub5["time"] <= "09:10"].groupby(["code", "date", "prev_c", "prev_vol"], as_index=False).agg(
                    op0900=("open", "first"), hi_s=("high", "max"), cl_s=("close", "last"), vol_s=("volume", "sum"), pv_s=("tp_v", "sum")
                )
                s15["vwap_s"] = s15["pv_s"] / s15["vol_s"].replace(0, np.nan)
                s15["gap_pct"] = (s15["op0900"] - s15["prev_c"]) / s15["prev_c"] * 100.0
                s15["vol_share"] = s15["vol_s"] / s15["prev_vol"]
                hits = s15[(s15["gap_pct"] >= 1.0) & (s15["gap_pct"] <= 6.5) & (s15["vol_share"] >= 0.20) & (s15["cl_s"] < s15["vwap_s"]) & (s15["cl_s"] < s15["op0900"])]
                top3_by_d = hits.sort_values(["date", "vol_share"], ascending=[True, False]).groupby("date").head(3)
                after_bars = sub5[(sub5["time"] >= "09:15") & (sub5["time"] <= "13:20")].sort_values(["code", "date", "time"])
                ab_map = {(c, d): grp for (c, d), grp in after_bars.groupby(["code", "date"])}
                for _, r in top3_by_d.iterrows():
                    key = (str(r["code"]), str(r["date"]))
                    bars = ab_map.get(key)
                    if bars is None or len(bars) < 3 or str(bars.iloc[0]["time"]) != "09:15":
                        continue
                    en_p, prv_c = float(bars.iloc[0]["open"]), float(r["prev_c"])
                    if en_p <= prv_c * 0.985 or en_p >= prv_c * 1.090:
                        continue
                    sl_p, lu_p = min(en_p * 1.045, max(float(r["hi_s"]) * 1.008, en_p * 1.015)), prv_c * 1.098
                    raw_ret = None
                    for hb in bars["high"].to_numpy(float):
                        if hb >= lu_p:
                            raw_ret = -((lu_p - en_p) / en_p * 100.0 + 0.50)
                            break
                        if hb >= sl_p:
                            raw_ret = -((sl_p - en_p) / en_p * 100.0)
                            break
                    if raw_ret is None:
                        raw_ret = (en_p - float(bars["close"].iloc[-1])) / en_p * 100.0
                    net_pct = round(float(raw_ret - 0.30), 2)
                    stock_trades.append({
                        "strat_id": "S2", "asset": "stock", "direction": "放空", "dir_sign": -1,
                        "entry_date": key[1], "exit_date": key[1],
                        "entry_ts": int(np.datetime64(key[1], "D").astype(int)) * 1440 + 555,
                        "exit_ts": int(np.datetime64(key[1], "D").astype(int)) * 1440 + 800,
                        "alloc_ntd": 100_000.0, "net_pct": net_pct,
                        "base_ntd": round(100_000.0 * (net_pct / 100.0), 0),
                        "temp_at_entry": float(temp_map.get(key[1], 50.0)), "exit_reason": "S2當沖",
                    })
        except Exception as e:
            print(f"⚠️ S2 5m 回測略過: {e}")

    # 3. S1 樣本外實盤帳本紀錄 (不捏造無5年分點之假歷史)
    if os.path.exists(LEDGER_PATH):
        try:
            with open(LEDGER_PATH, "r", encoding="utf-8") as f:
                ldg = json.load(f)
            for t in ldg.get("closed_trades", []):
                if t.get("strat_id") == "S1":
                    ed = str(t.get("exit_date") or t.get("entry_date"))[:10]
                    alloc = float(t.get("alloc_ntd", 100_000))
                    npct = float(t.get("net_pnl", 0.0))
                    stock_trades.append({
                        "strat_id": "S1", "asset": "stock", "direction": "放空", "dir_sign": -1,
                        "entry_date": str(t.get("entry_date", ed))[:10], "exit_date": ed,
                        "entry_ts": int(np.datetime64(ed, "D").astype(int)) * 1440 + 555,
                        "exit_ts": int(np.datetime64(ed, "D").astype(int)) * 1440 + 805,
                        "alloc_ntd": alloc, "net_pct": npct,
                        "base_ntd": round(alloc * (npct / 100.0), 0),
                        "temp_at_entry": float(temp_map.get(ed, 50.0)), "exit_reason": "S1樣本外",
                    })
        except Exception:
            pass

    return stock_trades


def evaluate_portfolio_scheme(trades_list, cal_df, scheme_code):
    """
    對統一交易清單套用指定倉位加減碼方案，回傳完整績效指標、逐月損益序列與「疊加100萬現貨底倉」總資產表現。
    scheme_code:
      - 'BASE_1X'          : 標準 1.0x 風險預算
      - 'A1_ALL_SHORT_2X'  : 所有期貨空單口數 2.0x
      - 'A2_CORE_SHORT_2X' : 高勝率/崩盤防禦空單 (I2b, H1, A2空, A1空) 2.0x，S7 維持 1.0x
      - 'B1_TEMP_BELL'     : 溫度計非線性鐘型 (55~78 多單2x；22~45 空單2x；極端 >78 或 <22 退回 1x)
      - 'B2_TEMP_DERISK'   : 溫度計順風 2x + 逆風縮半 0.5x (極端 >78 或 <22 退回 1x)
      - 'C1_PYRAMID_FREE'  : 無上限趨勢單浮盈達 +1.2R 啟動免額外風險金字塔加碼 (+0.75x)
      - 'C2_HOTHAND_EQ'    : 單一策略近5筆順風創高 1.5x / 策略回撤達黃牌區縮半 0.5x
      - 'COMBO_OPTIMAL'    : 精準防禦空單對沖 + 溫度計鐘型 + 浮盈免風險金字塔 (單筆上限 2.5x)
    """
    sorted_tr = sorted(trades_list, key=lambda x: (x["entry_ts"], x["exit_ts"]))

    # 供 C2 計算各策略「進場當下已知（嚴格 exit_ts < current entry_ts）」之已實現歷史曲線
    closed_by_strat = {}

    pnl_by_exit_date = {}
    trade_records_out = []

    for tr in sorted_tr:
        sid = tr["strat_id"]
        is_fut = (tr["asset"] == "futures")
        d_sign = int(tr["dir_sign"])
        temp_v = float(tr.get("temp_at_entry", 50.0))
        mult = 1.0
        use_pyramid = False

        if is_fut:
            if scheme_code == "A1_ALL_SHORT_2X":
                if d_sign == -1:
                    mult = 2.0
            elif scheme_code == "A2_CORE_SHORT_2X":
                if d_sign == -1 and sid in ("I2b", "H1", "A2", "A1"):
                    mult = 2.0
            elif scheme_code == "B1_TEMP_BELL":
                if 55.0 <= temp_v <= 78.0 and d_sign == 1:
                    mult = 2.0
                elif 22.0 <= temp_v <= 45.0 and d_sign == -1:
                    mult = 2.0
            elif scheme_code == "B2_TEMP_DERISK":
                if 55.0 <= temp_v <= 78.0:
                    mult = 2.0 if d_sign == 1 else 0.5
                elif 22.0 <= temp_v <= 45.0:
                    mult = 2.0 if d_sign == -1 else 0.5
            elif scheme_code == "C1_PYRAMID_FREE":
                use_pyramid = True
            elif scheme_code == "C2_HOTHAND_EQ":
                past_list = [p for p in closed_by_strat.get(sid, []) if p[0] < tr["entry_ts"]]
                if len(past_list) >= 5:
                    cum_arr = np.cumsum([p[1] for p in past_list])
                    peak_cum = float(np.max(np.r_[0.0, cum_arr[:-1]]))
                    cur_cum = float(cum_arr[-1])
                    dd_ntd = peak_cum - cur_cum
                    recent5_ntd = sum(p[1] for p in past_list[-5:])
                    if dd_ntd >= 35_000.0:
                        mult = 0.5
                    elif cur_cum >= peak_cum and recent5_ntd >= 12_000.0:
                        mult = 1.5
            elif scheme_code == "COMBO_OPTIMAL":
                use_pyramid = True
                if 55.0 <= temp_v <= 78.0 and d_sign == 1:
                    mult = 1.75
                elif 22.0 <= temp_v <= 45.0 and d_sign == -1:
                    mult = 2.0 if sid in ("I2b", "H1", "A2", "A1") else 1.5
                elif d_sign == -1 and sid in ("I2b", "H1"):
                    mult = 1.5

            lots = max(1, min(HARD_MAX_LOTS, int(round(tr["base_lots"] * mult))))
            ntd_pnl = lots * tr["net_pts"] * TMF_POINT_VALUE
            if use_pyramid and tr.get("uncapped_trend") and tr.get("pyramid_extra_pts", 0.0) != 0.0:
                ntd_pnl += lots * tr["pyramid_extra_pts"] * TMF_POINT_VALUE
            ntd_pnl = round(float(ntd_pnl), 0)

            # C2 永遠記錄 1x 原始表現以免自我放大反饋失真
            base_1x_ntd = round(float(tr["base_lots"] * tr["net_pts"] * TMF_POINT_VALUE), 0)
            closed_by_strat.setdefault(sid, []).append((tr["exit_ts"], base_1x_ntd))
        else:
            ntd_pnl = float(tr["base_ntd"])

        ex_d = tr["exit_date"]
        pnl_by_exit_date[ex_d] = pnl_by_exit_date.get(ex_d, 0.0) + ntd_pnl
        trade_records_out.append({**tr, "sim_ntd": ntd_pnl})

    daily = cal_df[["date", "close", "spot_ret_pct", "temp_eod"]].copy()
    daily["strat_ntd"] = [pnl_by_exit_date.get(d, 0.0) for d in daily["date"]]
    daily["cum_ntd"] = daily["strat_ntd"].cumsum()
    daily["nav"] = ACCOUNT_EQUITY + daily["cum_ntd"]
    daily["peak_nav"] = daily["nav"].cummax().clip(lower=ACCOUNT_EQUITY)
    daily["dd_ntd"] = daily["nav"] - daily["peak_nav"]
    daily["dd_pct"] = daily["dd_ntd"] / daily["peak_nav"] * 100.0

    # 模擬「手握 100 萬個股/大盤現貨多單底倉 ＋ 本期貨策略組合」之總資產曲線 (基準總資產 200 萬：100萬現貨 + 100萬期貨保證金)
    daily["spot_ntd"] = 1_000_000.0 * (daily["spot_ret_pct"] / 100.0)
    daily["combo_spot_ntd"] = daily["spot_ntd"] + daily["strat_ntd"]
    daily["combo_nav"] = 2_000_000.0 + daily["combo_spot_ntd"].cumsum()
    daily["combo_peak"] = daily["combo_nav"].cummax().clip(lower=2_000_000.0)
    daily["combo_dd_ntd"] = daily["combo_nav"] - daily["combo_peak"]
    daily["combo_dd_pct"] = daily["combo_dd_ntd"] / daily["combo_peak"] * 100.0

    # 純現貨對照基準 (200萬中 100萬現貨 + 100萬現金，或 100萬純現貨回撤金額)
    spot_only_nav = 2_000_000.0 + daily["spot_ntd"].cumsum()
    spot_only_dd_ntd = float((spot_only_nav - spot_only_nav.cummax()).min())

    n_days = max(1, len(daily))
    yrs = n_days / 252.0
    tot_ntd = float(daily["cum_ntd"].iloc[-1]) if not daily.empty else 0.0
    tot_ret_pct = tot_ntd / ACCOUNT_EQUITY * 100.0
    ann_ret_pct = tot_ret_pct / yrs
    mdd_ntd = float(daily["dd_ntd"].min()) if not daily.empty else 0.0
    mdd_pct = float(daily["dd_pct"].min()) if not daily.empty else 0.0
    calmar = round(ann_ret_pct / abs(mdd_pct), 2) if mdd_pct < -0.01 else 99.0

    d_ret = daily["strat_ntd"].to_numpy(float) / ACCOUNT_EQUITY
    d_std = float(np.std(d_ret, ddof=1)) if len(d_ret) > 2 else 0.0
    sharpe = round(float(np.mean(d_ret) / d_std * np.sqrt(252.0)), 2) if d_std > 1e-9 else 0.0

    wins = sum(1 for t in trade_records_out if t["sim_ntd"] > 0)
    g_win = sum(t["sim_ntd"] for t in trade_records_out if t["sim_ntd"] > 0)
    g_loss = abs(sum(t["sim_ntd"] for t in trade_records_out if t["sim_ntd"] < 0))
    pf = round(g_win / g_loss, 2) if g_loss > 0 else 99.0

    # 2025-09 ~ 2026-12 對標截圖視窗專項統計
    sub_win = daily[(daily["date"] >= "2025-09-01") & (daily["date"] <= "2026-12-31")].copy()
    if not sub_win.empty:
        w_ntd = float(sub_win["strat_ntd"].sum())
        w_cum = sub_win["strat_ntd"].cumsum()
        w_mdd_ntd = float((w_cum - w_cum.cummax().clip(lower=0.0)).min())
    else:
        w_ntd, w_mdd_ntd = 0.0, 0.0

    metrics = {
        "scheme": scheme_code,
        "trades": len(trade_records_out),
        "win_rate": round(wins / max(1, len(trade_records_out)) * 100.0, 1),
        "pf": pf,
        "sharpe": sharpe,
        "total_ntd": int(round(tot_ntd)),
        "total_ret_pct": round(tot_ret_pct, 1),
        "ann_ret_pct": round(ann_ret_pct, 1),
        "mdd_ntd": int(round(mdd_ntd)),
        "mdd_pct": round(mdd_pct, 2),
        "calmar": calmar,
        "win_2509_2612_ntd": int(round(w_ntd)),
        "win_2509_2612_mdd_ntd": int(round(w_mdd_ntd)),
        "spot_overlay_total_ntd": int(round(float(daily["combo_spot_ntd"].sum()))),
        "spot_overlay_mdd_ntd": int(round(float(daily["combo_dd_ntd"].min()))),
        "spot_only_mdd_ntd": int(round(spot_only_dd_ntd)),
    }
    return metrics, daily, trade_records_out


def analyze_worst_losing_months(daily_df, trade_records, tx_df, top_k=5):
    """抓出單月虧損最慘之前 5 個月份，拆解兇手策略與當時大盤結構原因"""
    d = daily_df.copy()
    d["ym"] = d["date"].str.slice(0, 7)
    m_agg = d.groupby("ym", as_index=False).agg(
        month_ntd=("strat_ntd", "sum"),
        idx_start=("close", "first"),
        idx_end=("close", "last"),
        avg_temp=("temp_eod", "mean"),
    )
    m_agg["mkt_ret_pct"] = ((m_agg["idx_end"] - m_agg["idx_start"]) / m_agg["idx_start"].replace(0, np.nan) * 100.0).fillna(0.0)

    tx_m = tx_df.copy()
    tx_m["ym"] = tx_m["date"].str.slice(0, 7)
    tx_vol = tx_m.groupby("ym", as_index=False).agg(
        m_hi=("day_max", "max"), m_lo=("day_min", "min"), avg_p5=("park5", "mean"), f_sum_yi=("foreign_yi", "sum")
    )
    m_agg = m_agg.merge(tx_vol, on="ym", how="left")
    losing_m = m_agg[m_agg["month_ntd"] < 0].sort_values("month_ntd", ascending=True).head(top_k)

    tr_df = pd.DataFrame(trade_records)
    if not tr_df.empty:
        tr_df["ym"] = tr_df["exit_date"].astype(str).str.slice(0, 7)

    diagnostics = []
    for _, row in losing_m.iterrows():
        ym = str(row["ym"])
        m_ntd = int(round(float(row["month_ntd"])))
        mkt_r = round(float(row["mkt_ret_pct"]), 1)
        m_amp_pct = round((float(row["m_hi"]) - float(row["m_lo"])) / max(1.0, float(row["idx_start"])) * 100.0, 1)
        avg_p5 = int(round(float(row.get("avg_p5", 250.0))))

        culprits_str = "無單一集中虧損"
        long_loss, short_loss, stop_cnt, tot_cnt = 0.0, 0.0, 0, 0
        if not tr_df.empty:
            sub_t = tr_df[tr_df["ym"] == ym]
            tot_cnt = len(sub_t)
            stop_cnt = int(sub_t["exit_reason"].astype(str).str.contains("損|吊燈").sum())
            long_loss = float(sub_t[sub_t["dir_sign"] == 1]["sim_ntd"].sum())
            short_loss = float(sub_t[sub_t["dir_sign"] == -1]["sim_ntd"].sum())
            by_s = sub_t.groupby("strat_id")["sim_ntd"].agg(["count", "sum"]).sort_values("sum")
            bad_s = by_s[by_s["sum"] < 0].head(3)
            if not bad_s.empty:
                culprits_str = "、".join([f"{sid}({int(round(r['sum']/1000))}k/{int(r['count'])}筆)" for sid, r in bad_s.iterrows()])

        # 自動判定造成當月虧損之微結構根因
        if abs(mkt_r) <= 2.2 and m_amp_pct <= 5.5:
            cause = f"極度窄幅死魚盤整(月漲跌{mkt_r:+.1f}%/月振幅僅{m_amp_pct}%)：順勢突破單(A1/A2)假突破雙巴掃損"
        elif mkt_r >= 3.5 and short_loss < long_loss:
            cause = f"強勢慢牛/軋空推進(月漲{mkt_r:+.1f}%)：空方策略逆勢挨打，多方尚未拉開足夠肥尾覆蓋"
        elif abs(mkt_r) <= 2.5 and m_amp_pct >= 7.0:
            cause = f"巨幅V轉洗盤月(月收{mkt_r:+.1f}%但上下刷洗振幅達{m_amp_pct}%/均P5={avg_p5}點)：多空雙向急拉急殺連環掃損"
        elif mkt_r <= -3.5 and long_loss < short_loss:
            cause = f"高檔急轉直下修正(月跌{mkt_r:+.1f}%)：多單(N1/波段多)隔夜跳空停損，而空頭護盾H1尚未跌破季線啟動"
        else:
            cause = f"多空轉換震盪過渡期(月漲跌{mkt_r:+.1f}%/停損率{stop_cnt}/{tot_cnt}筆)：趨勢延續度不足致停損吃掉浮盈"

        diagnostics.append({
            "ym": ym,
            "month_ntd": m_ntd,
            "month_ret_pct": round(m_ntd / ACCOUNT_EQUITY * 100.0, 2),
            "mkt_ret_pct": mkt_r,
            "avg_temp": round(float(row["avg_temp"]), 0),
            "culprits": culprits_str,
            "root_cause": cause,
        })
    return diagnostics


def main():
    t0 = time.time()
    now_tw = datetime.utcnow() + timedelta(hours=8)
    end_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1850)).strftime("%Y-%m-%d")

    print(f"🚀 啟動【第一階段：9大期貨 vs 12大全策略合體淨值 ＋ 最慘月份歸因 ＋ 三大加減碼 A/B 回測】({start_5y} ~ {end_str})")
    ensure_repo_caches_if_missing()

    tx = load_5y_daily_tx_and_regime(start_5y, end_str)
    m1_df = None
    if os.path.exists(TX_1M_PATH):
        raw_1m = pd.read_parquet(TX_1M_PATH)
        clean_fn = getattr(bbib, "_clean_tx_1m_frame", None)
        m1_df = clean_fn(raw_1m) if callable(clean_fn) else raw_1m
        m1_df["date"] = m1_df["date"].astype(str).str.slice(0, 10)
        m1_df["t5"] = m1_df["time"].astype(str).str.slice(0, 5)
        for c in ("open", "max", "min", "close"):
            m1_df[c] = pd.to_numeric(m1_df[c], errors="coerce")
        m1_df = m1_df[(m1_df["close"] > 0) & (m1_df["date"] >= start_5y)].sort_values(["date", "t5"]).reset_index(drop=True)

    fut_trades = []
    fut_trades.extend(simulate_daily_and_overnight_futures(tx, m1_df))
    fut_trades.extend(simulate_intraday_i2b_i6(tx, m1_df))
    fut_trades.extend(simulate_convex_trio_5y(tx, m1_df))

    stk_trades = simulate_stock_3_strategies(tx)
    all_12_trades = fut_trades + stk_trades

    cal_df = tx[tx["date"] >= tx["date"].iloc[min(60, len(tx) - 1)]].reset_index(drop=True)

    fut_base_m, fut_base_daily, fut_base_recs = evaluate_portfolio_scheme(fut_trades, cal_df, "BASE_1X")
    all_base_m, all_base_daily, all_base_recs = evaluate_portfolio_scheme(all_12_trades, cal_df, "BASE_1X")

    worst_fut_months = analyze_worst_losing_months(fut_base_daily, fut_base_recs, tx, top_k=5)
    worst_all_months = analyze_worst_losing_months(all_base_daily, all_base_recs, tx, top_k=5)

    # 三大加減碼構想共 8 組方案同場 A/B 對決 (以 9 大期貨主力為核心測試標的，並同步檢驗 100 萬現貨底倉減震效果)
    scheme_labels = [
        ("BASE_1X",         "0. 基準原版 (1.0x 標準風險預算)"),
        ("A1_ALL_SHORT_2X", "1A. 全期貨空單 2.0x (無差別放大)"),
        ("A2_CORE_SHORT_2X","1B. 精準防禦空單 2.0x (I2b/H1/A1A2空 2x)"),
        ("B1_TEMP_BELL",    "2A. 溫度計鐘型 (55~78多2x / 22~45空2x / 極端1x)"),
        ("B2_TEMP_DERISK",  "2B. 溫度計鐘型＋逆風縮半 (順2x / 逆0.5x / 極端1x)"),
        ("C1_PYRAMID_FREE", "3A. 單筆浮盈 +1.2R 免額外風險金字塔 (+0.75x)"),
        ("C2_HOTHAND_EQ",   "3B. 策略順風創高 1.5x ＋ 回撤黃牌縮半 0.5x"),
        ("COMBO_OPTIMAL",   "★ 綜合實戰版 (精準空對沖＋溫度鐘型＋免風險金字塔)"),
    ]
    ab_results = []
    for sc_code, sc_name in scheme_labels:
        m_res, _, _ = evaluate_portfolio_scheme(fut_trades, cal_df, sc_code)
        m_res["label"] = sc_name
        ab_results.append(m_res)

    # 各單一策略貢獻拆解
    strat_breakdown = []
    for sid in ["I2b", "I6", "N1", "S8", "A2", "H1", "A1", "A3L", "S7", "M1", "S2", "S1"]:
        s_trs = [t for t in all_base_recs if t["strat_id"] == sid]
        s_ntd = int(round(sum(t["sim_ntd"] for t in s_trs)))
        s_w = sum(1 for t in s_trs if t["sim_ntd"] > 0)
        gw = sum(t["sim_ntd"] for t in s_trs if t["sim_ntd"] > 0)
        gl = abs(sum(t["sim_ntd"] for t in s_trs if t["sim_ntd"] < 0))
        strat_breakdown.append({
            "id": sid, "trades": len(s_trs),
            "win_rate": round(s_w / max(1, len(s_trs)) * 100.0, 1) if s_trs else 0.0,
            "pf": round(gw / gl, 2) if gl > 0 else (99.0 if gw > 0 else 0.0),
            "net_ntd": s_ntd,
        })

    # 儲存 JSON 報告
    os.makedirs("data", exist_ok=True)
    report_payload = {
        "generated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "period": f"{cal_df['date'].iloc[0]} ~ {cal_df['date'].iloc[-1]}",
        "futures_9_baseline": fut_base_m,
        "full_12_baseline": all_base_m,
        "strategy_breakdown": strat_breakdown,
        "worst_5_months_futures": worst_fut_months,
        "worst_5_months_full12": worst_all_months,
        "ab_sizing_experiments": ab_results,
    }
    with open(OUT_REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    # 選出綜合 Calmar 與現貨保護最佳方案
    best_ab = max(ab_results[1:], key=lambda x: (x["calmar"], x["sharpe"]))

    # 組裝 Telegram 精華戰報
    tg_lines = [
        f"📊 <b>【合體淨值回測 ＆ 最慘月份歸因 ＆ 三大加減碼 A/B 實證】</b>",
        f"👉 <b>核心結論：9大期貨合體累積 {fut_base_m['total_ntd']:+,}元（夏普 {fut_base_m['sharpe']} / MDD {fut_base_m['mdd_pct']}%）；12大全策略合體 {all_base_m['total_ntd']:+,}元（夏普 {all_base_m['sharpe']} / MDD {all_base_m['mdd_pct']}%）</b>",
        f"👉 <b>加減碼最佳勝出：{best_ab['label']}</b> ➔ 淨利 <b>{best_ab['total_ntd']:+,}元</b>｜夏普 <b>{best_ab['sharpe']}</b>｜MDD <b>{best_ab['mdd_pct']}%</b>｜報風比 Calmar <b>{best_ab['calmar']}</b>",
        f"🗓️ 回測區間：<code>{cal_df['date'].iloc[0]} ~ {cal_df['date'].iloc[-1]}</code>（基準本金 100 萬｜單趟滑價成本 6 點 / 個股 0.25~0.30%）",
        "━━━━━━━━━━━━━━━━━━",
        "🏆 <b>【一、9大純期貨 vs. 12大全策略合體（含 2025/09~2026/12 對標視窗）】</b>",
        f"• <b>9大純期貨主力</b>：{fut_base_m['trades']}筆｜勝率 {fut_base_m['win_rate']}%｜PF <b>{fut_base_m['pf']}</b>｜夏普 <b>{fut_base_m['sharpe']}</b>｜總淨利 <b>{fut_base_m['total_ntd']:+,}元 ({fut_base_m['total_ret_pct']:+.1f}%)</b>｜MDD <b>{fut_base_m['mdd_ntd']:+,}元 ({fut_base_m['mdd_pct']}%)</b>",
        f"  └ 📌 <code>2025-09~2026-12</code> 震盪期表現：淨利 <b>{fut_base_m['win_2509_2612_ntd']:+,}元</b>｜區間最大回撤僅 <b>{fut_base_m['win_2509_2612_mdd_ntd']:+,}元</b>",
        f"• <b>12大全策略合體</b>：{all_base_m['trades']}筆｜勝率 {all_base_m['win_rate']}%｜PF <b>{all_base_m['pf']}</b>｜夏普 <b>{all_base_m['sharpe']}</b>｜總淨利 <b>{all_base_m['total_ntd']:+,}元 ({all_base_m['total_ret_pct']:+.1f}%)</b>｜MDD <b>{all_base_m['mdd_ntd']:+,}元 ({all_base_m['mdd_pct']}%)</b>",
        f"  └ 📌 <code>2025-09~2026-12</code> 震盪期表現：淨利 <b>{all_base_m['win_2509_2612_ntd']:+,}元</b>｜區間最大回撤 <b>{all_base_m['win_2509_2612_mdd_ntd']:+,}元</b>",
        "━━━━━━━━━━━━━━━━━━",
        "🩸 <b>【二、9大期貨歷史賠最慘 Top 5 月份與微結構兇手歸因】</b>",
    ]
    if not worst_fut_months:
        tg_lines.append("• 無顯著單月虧損月份")
    else:
        for idx, wm in enumerate(worst_fut_months, 1):
            tg_lines.append(
                f"{idx}. <code>{wm['ym']}</code>：<b>{wm['month_ntd']:+,}元 ({wm['month_ret_pct']:+.2f}%)</b>｜當月大盤 {wm['mkt_ret_pct']:+.1f}% (均溫{wm['avg_temp']:.0f})\n"
                f"   ├ 主要拖累：{wm['culprits']}\n"
                f"   └ 根因診斷：{wm['root_cause']}"
            )

    tg_lines.extend([
        "━━━━━━━━━━━━━━━━━━",
        "⚖️ <b>【三、三大加減碼構想 A/B 實證對決（含手握100萬現貨底倉總回撤）】</b>",
        f"<i>註：純抱 100 萬現貨底倉無對沖之歷史最大回撤為 {fut_base_m['spot_only_mdd_ntd']:+,}元</i>",
    ])
    for r in ab_results:
        tg_lines.append(
            f"• <b>{r['label']}</b>\n"
            f"  └ 期貨淨利 <b>{r['total_ntd']:+,}元</b>｜夏普 <b>{r['sharpe']}</b>｜期貨MDD <b>{r['mdd_pct']}%</b>｜Calmar <b>{r['calmar']}</b>｜🛡️配100萬現貨總MDD <b>{r['spot_overlay_mdd_ntd']:+,}元</b>"
        )

    full_tg_msg = "\n".join(tg_lines)
    print(full_tg_msg)
    send_tg(full_tg_msg)

    # 同步輸出完整 Markdown 大表至 GitHub Actions Job Summary 頁面方便網頁直接檢視
    md_lines = [
        f"# 📊 合體淨值回測、最慘月份歸因 ＆ 三大加減碼 A/B 實證報告",
        f"- **回測區間**：`{cal_df['date'].iloc[0]} ~ {cal_df['date'].iloc[-1]}`（耗時 `{time.time()-t0:.1f}s`）",
        f"- **9大純期貨基準**：`{fut_base_m['trades']}` 筆｜總淨利 **`{fut_base_m['total_ntd']:+,}` 元 (`{fut_base_m['total_ret_pct']:+.1f}%`)**｜夏普 **`{fut_base_m['sharpe']}`**｜MDD **`{fut_base_m['mdd_pct']}%`**｜`2025/09~2026/12` 淨利 **`{fut_base_m['win_2509_2612_ntd']:+,}` 元**",
        f"- **12大全策略基準**：`{all_base_m['trades']}` 筆｜總淨利 **`{all_base_m['total_ntd']:+,}` 元 (`{all_base_m['total_ret_pct']:+.1f}%`)**｜夏普 **`{all_base_m['sharpe']}`**｜MDD **`{all_base_m['mdd_pct']}%`**｜`2025/09~2026/12` 淨利 **`{all_base_m['win_2509_2612_ntd']:+,}` 元**\n",
        "## 一、各單一策略獨立貢獻拆解（1x 基準）",
        "| 策略 ID | 筆數 | 勝率 | 獲利因子 PF | 累計淨損益 (NTD) |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ]
    for sb in strat_breakdown:
        md_lines.append(f"| **{sb['id']}** | {sb['trades']} | {sb['win_rate']}% | {sb['pf']} | **{sb['net_ntd']:+,}** |")

    md_lines.extend([
        "\n## 二、歷史虧損最慘 Top 5 月份與根因歸因（9大期貨合體）",
        "| 月份 | 當月損益 (NTD) | 大盤漲跌 | 平均溫度 | 主要虧損策略 | 結構性根因診斷 |",
        "| :---: | :---: | :---: | :---: | :--- | :--- |",
    ])
    for wm in worst_fut_months:
        md_lines.append(f"| `{wm['ym']}` | **{wm['month_ntd']:+,}** ({wm['month_ret_pct']:+.2f}%) | {wm['mkt_ret_pct']:+.1f}% | {wm['avg_temp']:.0f} | {wm['culprits']} | {wm['root_cause']} |")

    md_lines.extend([
        "\n## 三、三大加減碼構想 A/B 實證排行榜",
        f"> 對照基準：單純持有 100 萬現貨多單底倉（無期貨對沖）之最大回撤金額為 **`{fut_base_m['spot_only_mdd_ntd']:+,}` 元**",
        "| 方案名稱 | 期貨總淨利 | 年化報酬 | 期貨 MDD | 夏普 | Calmar | 25/09~26/12 淨利 | 配100萬現貨總MDD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in ab_results:
        md_lines.append(
            f"| **{r['label']}** | **{r['total_ntd']:+,}** | {r['ann_ret_pct']:+.1f}% | {r['mdd_pct']}% ({r['mdd_ntd']:+,}) | **{r['sharpe']}** | **{r['calmar']}** | {r['win_2509_2612_ntd']:+,} | **{r['spot_overlay_mdd_ntd']:+,}** |"
        )

    write_step_summary("\n".join(md_lines))


if __name__ == "__main__":
    main()
