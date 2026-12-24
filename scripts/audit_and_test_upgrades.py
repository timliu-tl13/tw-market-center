import os
import sys
import json
import time
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    fetch_finmind,
    send_telegram_text,
    TX_1M_CACHE_PATH,
    BREADTH_FEAT_CACHE,
)
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

TXO_CACHE_PATH = "data/txo_features_5y.parquet"
REGIME_PATH = "public/market_regime_backtest.json"
MC_PERMS = 5000
NY_TZ = ZoneInfo("America/New_York")
TW_TZ = ZoneInfo("Asia/Taipei")


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    return round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)


def _calc_payoff(arr):
    a = np.asarray(arr, dtype=float)
    w, l = a[a > 0], np.abs(a[a < 0])
    return round(float(w.mean() / l.mean()), 2) if (len(w) > 0 and len(l) > 0) else 0.0


def _calc_mdd_additive(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return 0.0
    a = np.where(np.isfinite(a), a, 0.0)
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _calc_compound_nav_stats(daily_pct_arr):
    """以複利淨值曲線計算現貨與對沖後組合之真實百分比 MDD、累計報酬、年化夏普與 Calmar 報風比"""
    a = np.asarray(daily_pct_arr, dtype=float)
    a = np.where(np.isfinite(a), a, 0.0)
    if len(a) < 30:
        return {"tot_pct": 0.0, "cagr_pct": 0.0, "mdd_pct": 0.0, "sharpe": 0.0, "calmar": 0.0}
    nav = np.insert(np.cumprod(1.0 + np.clip(a / 100.0, -0.90, None)), 0, 1.0)
    peaks = np.maximum.accumulate(nav)
    dd_pct = float(np.max((peaks - nav) / np.maximum(peaks, 1e-9)) * 100.0)
    tot_pct = float((nav[-1] - 1.0) * 100.0)
    yrs = max(len(a) / 245.0, 0.5)
    cagr_pct = float((max(nav[-1], 1e-6) ** (1.0 / yrs) - 1.0) * 100.0)
    sd = float(np.std(a, ddof=1))
    sharpe = float(np.mean(a) / sd * np.sqrt(245)) if sd > 1e-9 else 0.0
    calmar = cagr_pct / max(dd_pct, 1.0)
    return {
        "tot_pct": round(tot_pct, 1),
        "cagr_pct": round(cagr_pct, 1),
        "mdd_pct": round(dd_pct, 1),
        "sharpe": round(sharpe, 2),
        "calmar": round(calmar, 2),
    }


def _park5_fallback(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


def get_us_open_nmin(date_str):
    dt_d = datetime.strptime(date_str, "%Y-%m-%d")
    ny_open = datetime(dt_d.year, dt_d.month, dt_d.day, 9, 30, tzinfo=NY_TZ)
    tw_open = ny_open.astimezone(TW_TZ)
    return (tw_open.hour - 15) * 60 + tw_open.minute


def _hm_to_night_min(t5_str):
    hh = int(t5_str[:2])
    mm = int(t5_str[3:5])
    return (hh - 15) * 60 + mm if hh >= 15 else (hh + 9) * 60 + mm


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3500 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"夜盤避險空與空頭Beta護盾審計({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"夜盤避險空與空頭Beta護盾審計({part})")


def build_shield_master_panel(start_5y, today_str):
    """整合 5 年台指日夜 1m、三大法人、17大電金廣度、TXO 恐慌指標、真實溫度計與加權現貨基準（零偷看）"""
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_CACHE_PATH}")

    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[(m1["close"] > 0) & (m1["date"] >= start_5y)].sort_values(["date", "t5"]).reset_index(drop=True)

    day_bars = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")].copy()
    if "contract_date" in day_bars.columns:
        day_bars["c_str"] = day_bars["contract_date"].astype(str).str.strip()
        day_bars = day_bars[~day_bars["c_str"].str.contains("/") & (day_bars["c_str"].str.len() <= 6)].copy()
        if not day_bars.empty and "volume" in day_bars.columns:
            day_bars["vol_n"] = pd.to_numeric(day_bars["volume"], errors="coerce").fillna(0.0)
            dom_c = (
                day_bars.groupby(["date", "c_str"])["vol_n"].sum().reset_index()
                .sort_values(["date", "vol_n", "c_str"], ascending=[True, False, True])
                .drop_duplicates("date", keep="first").set_index("date")["c_str"]
            )
            day_bars = day_bars[day_bars["c_str"] == day_bars["date"].map(dom_c)].copy()

    panel = day_bars.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    panel = panel[panel["cnt"] >= 60].sort_values("date").reset_index(drop=True)

    op1500 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = panel[["date", "d_cl"]].merge(op1500, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = True
    if len(chk) >= 10:
        is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    aft_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:00"].groupby("date", sort=False)}
    morn_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] <= "05:00"].groupby("date", sort=False)}
    all_1m_dates = sorted(m1["date"].unique().tolist())
    td_list = panel["date"].tolist()

    night_sessions = {}
    overnight_before = {}
    for i in range(len(td_list) - 1):
        d_cur, d_nxt = td_list[i], td_list[i + 1]
        segs = []
        if is_cal_ts:
            if d_cur in aft_by_d:
                segs.append(aft_by_d[d_cur])
            for dm in all_1m_dates:
                if d_cur < dm <= d_nxt and dm in morn_by_d:
                    segs.append(morn_by_d[dm])
        else:
            if d_nxt in aft_by_d:
                segs.append(aft_by_d[d_nxt])
            if d_nxt in morn_by_d:
                segs.append(morn_by_d[d_nxt])
        if segs:
            ndf = pd.concat(segs, ignore_index=True)
            if len(ndf) >= 60:
                ndf["nmin"] = [_hm_to_night_min(t) for t in ndf["t5"].to_numpy(str)]
                ndf = ndf.sort_values("nmin").drop_duplicates("nmin", keep="last").reset_index(drop=True)
                night_sessions[d_cur] = ndf
                overnight_before[d_nxt] = (
                    float(ndf["open"].iloc[0]),
                    float(ndf["max"].max()),
                    float(ndf["min"].min()),
                    float(ndf["close"].iloc[-1]),
                )

    hi_a, lo_a, cl_a = panel["d_hi"].to_numpy(float), panel["d_lo"].to_numpy(float), panel["d_cl"].to_numpy(float)
    p5_list = []
    for i in range(len(panel)):
        if i < 4:
            p5_list.append(250.0)
        elif calc_parkinson_range_pts is not None:
            v = calc_parkinson_range_pts(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1], cl_a[i - 4:i + 1], window=5)
            p5_list.append(float(v) if (v and v > 0) else _park5_fallback(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1]))
        else:
            p5_list.append(_park5_fallback(hi_a[i - 4:i + 1], lo_a[i - 4:i + 1]))
    panel["park5"] = p5_list

    panel["d_rng"] = (panel["d_hi"] - panel["d_lo"]).replace(0, np.nan)
    panel["day_pos"] = ((panel["d_cl"] - panel["d_lo"]) / panel["d_rng"]).fillna(0.5)
    panel["ret_2d_pct"] = ((panel["d_cl"] - panel["d_cl"].shift(2)) / panel["d_cl"].shift(2) * 100.0).fillna(0.0)

    panel["ma5"] = panel["d_cl"].rolling(5).mean()
    panel["ma20"] = panel["d_cl"].rolling(20).mean()
    panel["ma60"] = panel["d_cl"].rolling(60).mean()
    panel["ma60_slope5"] = panel["ma60"] - panel["ma60"].shift(5)
    panel["prev_5d_lo"] = panel["d_lo"].shift(1).rolling(5).min()
    panel["prev_20d_lo"] = panel["d_lo"].shift(1).rolling(20).min()

    inst = fetch_finmind("TaiwanStockTotalInstitutionalInvestors", start_date=start_5y, end_date=today_str)
    if not inst.empty:
        inst["diff_yi"] = (inst["buy"].apply(sfloat) - inst["sell"].apply(sfloat)) / 1e8
        panel = panel.merge(inst.groupby("date")["diff_yi"].sum().rename("inst_yi"), on="date", how="left")
        panel = panel.merge(
            inst[inst["name"].isin(["Foreign_Investor", "Foreign_Dealer_Self"])].groupby("date")["diff_yi"].sum().rename("f_yi"),
            on="date", how="left",
        )
    else:
        panel["inst_yi"], panel["f_yi"] = 0.0, 0.0
    panel["inst_yi"] = panel["inst_yi"].fillna(0.0)
    panel["f_yi"] = panel["f_yi"].fillna(0.0)
    panel["f_3d_yi"] = panel["f_yi"].rolling(3).sum().fillna(0.0)
    panel["f_5d_yi"] = panel["f_yi"].rolling(5).sum().fillna(0.0)

    taiex = fetch_finmind("TaiwanStockPrice", data_id="TAIEX", start_date=start_5y, end_date=today_str)
    if not taiex.empty:
        taiex["taiex_cl"] = taiex["close"].apply(sfloat)
        taiex = taiex[taiex["taiex_cl"] > 0].sort_values("date").drop_duplicates("date")
        panel = panel.merge(taiex[["date", "taiex_cl"]], on="date", how="left")
    panel["taiex_cl"] = panel["taiex_cl"].ffill().fillna(panel["d_cl"]) if "taiex_cl" in panel.columns else panel["d_cl"]
    panel["spot_ret_pct"] = ((panel["taiex_cl"] - panel["taiex_cl"].shift(1)) / panel["taiex_cl"].shift(1) * 100.0).fillna(0.0)

    if os.path.exists(BREADTH_FEAT_CACHE):
        bdf = pd.read_parquet(BREADTH_FEAT_CACHE)
        bdf["date"] = bdf["date"].astype(str).str.slice(0, 10)
        b_cols = [c for c in ("date", "tech_up_ratio", "tech_bk_ratio", "core_bk_ratio", "elec_fin_foreign_yi") if c in bdf.columns]
        panel = panel.merge(bdf[b_cols].drop_duplicates("date"), on="date", how="left")
    for col, dv in [("tech_up_ratio", 0.5), ("tech_bk_ratio", 0.5), ("core_bk_ratio", 0.5), ("elec_fin_foreign_yi", 0.0)]:
        panel[col] = pd.to_numeric(panel.get(col, dv), errors="coerce").fillna(dv)

    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)
        txo["date"] = txo["date"].astype(str).str.slice(0, 10)
        t_cols = [c for c in ("date", "txo_pc_bias20", "txo_vix_chg") if c in txo.columns]
        panel = panel.merge(txo[t_cols].drop_duplicates("date"), on="date", how="left")
    panel["txo_pc_bias20"] = pd.to_numeric(panel.get("txo_pc_bias20", 0.0), errors="coerce").fillna(0.0)
    panel["txo_vix_chg"] = pd.to_numeric(panel.get("txo_vix_chg", 0.0), errors="coerce").fillna(0.0)
    pc_sd60 = panel["txo_pc_bias20"].rolling(60, min_periods=20).std().replace(0, np.nan).bfill().fillna(1.0)
    panel["txo_pc_z"] = (panel["txo_pc_bias20"] / pc_sd60).fillna(0.0)

    # 優先讀取市場溫度計歷史回測序列，缺漏處以無偷看 5 因子溫度代理補齊
    proxy_temp = (
        (panel["d_cl"] > panel["ma20"]).astype(float) * 25.0
        + (panel["d_cl"] > panel["ma60"]).astype(float) * 25.0
        + (panel["ma20"] > panel["ma60"]).astype(float) * 20.0
        + (panel["tech_up_ratio"].rolling(5).mean().fillna(0.5) >= 0.45).astype(float) * 15.0
        + (panel["f_5d_yi"] > 0.0).astype(float) * 15.0
    )
    panel["regime_temp"] = proxy_temp
    if os.path.exists(REGIME_PATH):
        try:
            with open(REGIME_PATH, "r", encoding="utf-8") as f:
                rj = json.load(f)
            for k_cand in ("history", "daily", "series", "records", "timeline"):
                arr_r = rj.get(k_cand)
                if isinstance(arr_r, list) and len(arr_r) >= 200 and isinstance(arr_r[0], dict) and "temperature" in arr_r[0]:
                    t_map = {str(x.get("date", ""))[:10]: float(x["temperature"]) for x in arr_r if x.get("date") and x.get("temperature") is not None}
                    mapped = panel["date"].map(t_map)
                    if mapped.notna().mean() >= 0.50:
                        panel["regime_temp"] = mapped.fillna(proxy_temp)
                    break
        except Exception:
            pass

    return panel, night_sessions, overnight_before


# ==============================================================================
# 極速預計算夜盤路徑池：每個 sl_mult 僅掃描 1m 一次，後續 50 組微擾直接 O(N) 查表
# ==============================================================================
def precompute_night_short_pool(panel, night_sessions, entry_kind, sl_mult=0.55, us_buf=0.05):
    """entry_kind: '1515' | '1630' | 'US_BRK'"""
    n = len(panel)
    pool = [None] * n
    for i in range(60, n - 1):
        row = panel.iloc[i]
        nxt = panel.iloc[i + 1]
        d_cur = str(row["date"])
        ndf = night_sessions.get(d_cur)
        if ndf is None:
            continue
        p5 = float(row["park5"])
        sl_pts = float(np.clip(p5 * sl_mult, 80.0, 600.0))
        ex_0845 = float(nxt["d_op"])
        mins = ndf["nmin"].to_numpy(int)
        ops = ndf["open"].to_numpy(float)
        his = ndf["max"].to_numpy(float)
        los = ndf["min"].to_numpy(float)

        en_p, start_k = None, None
        if entry_kind == "1515":
            idxs = np.flatnonzero(mins >= 15)
            if len(idxs) > 0:
                start_k = int(idxs[0])
                en_p = float(ops[start_k])
        elif entry_kind == "1630":
            idxs = np.flatnonzero(mins >= 90)
            if len(idxs) > 0:
                start_k = int(idxs[0])
                en_p = float(ops[start_k])
        else:  # US_BRK
            us_m = get_us_open_nmin(d_cur)
            pre_m = (mins >= 0) & (mins < us_m + 15)
            if pre_m.sum() >= 20:
                trig_p = float(los[pre_m].min()) - us_buf * p5
                for k in range(len(mins)):
                    if mins[k] < us_m + 15:
                        continue
                    if mins[k] > us_m + 135:
                        break
                    if los[k] <= trig_p:
                        start_k = k
                        en_p = min(float(ops[k]), trig_p)
                        break

        if en_p is None or en_p <= 0:
            continue

        cur_sl = sl_pts
        best_pnl = 0.0
        raw_pnl = None
        for k in range(start_k, len(ops)):
            if k > start_k and (en_p - ops[k]) <= -cur_sl:
                raw_pnl = float(en_p - ops[k])
                break
            worst_bar = en_p - his[k]
            peak_bar = en_p - los[k]
            if worst_bar <= -cur_sl:
                raw_pnl = -cur_sl
                break
            if peak_bar > best_pnl:
                best_pnl = peak_bar
            if best_pnl >= 1.2 * sl_pts:
                cur_sl = min(cur_sl, -0.08 * sl_pts)

        if raw_pnl is None:
            raw_pnl = en_p - ex_0845

        pool[i] = {
            "date": d_cur,
            "en_p": en_p,
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }
    return pool


def filter_night_trades_from_pool(panel, pool, mode, param_a=None, noise_arr=None):
    trades = []
    for i in range(60, len(panel) - 1):
        tr = pool[i]
        if tr is None:
            continue
        row = panel.iloc[i]
        nv = float(noise_arr[i]) if noise_arr is not None else 0.0
        f_yi = float(row["f_yi"])
        d_cl = float(row["d_cl"])
        d_op = float(row["d_op"])
        ma20 = float(row["ma20"])

        if mode == "NS1":
            f_thr = float(param_a) if param_a is not None else -150.0
            hit = (f_yi + nv <= f_thr) and (float(row["day_pos"]) <= 0.25) and (d_cl < d_op) and (d_cl < ma20)
        elif mode == "NS2":
            tbk_thr = float(param_a) if param_a is not None else 0.65
            fear_ok = (float(row["txo_vix_chg"]) > 0.0) or (float(row["txo_pc_z"]) < -0.5)
            not_sq = tr["en_p"] <= (d_cl + 0.20 * float(row["park5"]))
            hit = (float(row["tech_bk_ratio"]) + nv * 0.002 >= tbk_thr) and (float(row["elec_fin_foreign_yi"]) <= -20.0) and fear_ok and not_sq
        elif mode == "NS3":
            f_thr = float(param_a) if param_a is not None else -80.0
            p5_lo = float(row["prev_5d_lo"]) if pd.notna(row["prev_5d_lo"]) else 0.0
            hit = (d_cl < p5_lo) and (float(row["core_bk_ratio"]) >= 0.65) and (f_yi + nv <= f_thr)
        else:  # NS4
            hit = ((f_yi + nv <= -50.0) and (d_cl < ma20)) or (float(row["tech_bk_ratio"]) >= 0.60 and d_cl < d_op)

        if hit:
            trades.append(tr)
    valid_pool = [x for x in pool[60:len(panel) - 1] if x is not None]
    return trades, valid_pool


# ==============================================================================
# 極速預計算多日空頭對沖池 ＋ 100%現貨庫存複利減震模擬
# ==============================================================================
def precompute_hedge_pool(panel, overnight_before, mode, sl_mult=1.0):
    n = len(panel)
    dates = panel["date"].astype(str).to_numpy()
    d_ops = panel["d_op"].to_numpy(float)
    d_his = panel["d_hi"].to_numpy(float)
    d_los = panel["d_lo"].to_numpy(float)
    d_cls = panel["d_cl"].to_numpy(float)
    ma20s = panel["ma20"].to_numpy(float)
    p5s = panel["park5"].to_numpy(float)

    cfg_map = {
        "H1": {"max_h": 25, "init_m": 1.30 * sl_mult, "chand_m": 2.00 * sl_mult, "be_r": None, "exit_ma20": True},
        "H2": {"max_h": 10, "init_m": 1.05 * sl_mult, "chand_m": 1.55 * sl_mult, "be_r": 1.0,  "exit_ma20": False},
        "H3": {"max_h": 12, "init_m": 1.00 * sl_mult, "chand_m": 1.50 * sl_mult, "be_r": 1.0,  "exit_ma20": False},
        "H4": {"max_h": 6,  "init_m": 0.90 * sl_mult, "chand_m": 1.35 * sl_mult, "be_r": 1.0,  "exit_ma20": False},
    }
    cfg = cfg_map[mode]
    pool = [None] * n

    for sig_i in range(65, n - 1):
        en_i = sig_i + 1
        en_p = float(d_ops[en_i])
        if en_p <= 0:
            continue
        p5 = float(p5s[sig_i])
        init_sl = float(np.clip(p5 * cfg["init_m"], 90.0, 900.0))
        chand_w = float(np.clip(p5 * cfg["chand_m"], 120.0, 1200.0))

        cur_stop_p = en_p + init_sl
        best_lo = en_p
        last_j = min(en_i + cfg["max_h"] - 1, n - 1)
        raw_pnl, exit_j = None, last_j
        daily_pts_contrib = {}
        prev_mark_p = en_p

        for j in range(en_i, last_j + 1):
            segs = []
            if j > en_i and dates[j] in overnight_before:
                no, nh, nl, _ = overnight_before[dates[j]]
                segs.append((no, nh, nl))
            segs.append((float(d_ops[j]), float(d_his[j]), float(d_los[j])))

            stopped, ex_p_today = False, float(d_cls[j])
            for s_idx, (s_op, s_hi, s_lo) in enumerate(segs):
                is_first = (j == en_i and s_idx == 0)
                if (not is_first) and s_op >= cur_stop_p:
                    ex_p_today = s_op
                    raw_pnl, exit_j, stopped = en_p - ex_p_today, j, True
                    break
                if s_hi >= cur_stop_p:
                    ex_p_today = cur_stop_p
                    raw_pnl, exit_j, stopped = en_p - ex_p_today, j, True
                    break
                if s_lo < best_lo:
                    best_lo = s_lo

            if stopped:
                daily_pts_contrib[j] = (prev_mark_p - ex_p_today) - (6.0 if j == en_i else 0.0)
                break

            if cfg["exit_ma20"] and pd.notna(ma20s[j]) and d_cls[j] > ma20s[j] and (j + 1 < n):
                daily_pts_contrib[j] = (prev_mark_p - float(d_cls[j])) - (6.0 if j == en_i else 0.0)
                ex_open_nxt = float(d_ops[j + 1])
                daily_pts_contrib[j + 1] = float(d_cls[j]) - ex_open_nxt
                raw_pnl, exit_j = en_p - ex_open_nxt, j + 1
                break

            daily_pts_contrib[j] = (prev_mark_p - float(d_cls[j])) - (6.0 if j == en_i else 0.0)
            prev_mark_p = float(d_cls[j])

            if j == last_j:
                raw_pnl, exit_j = en_p - float(d_cls[j]), j
                break

            if cfg["be_r"] is not None and (en_p - best_lo) >= cfg["be_r"] * init_sl:
                cur_stop_p = min(cur_stop_p, en_p - 0.05 * init_sl)
            cur_stop_p = min(cur_stop_p, best_lo + chand_w)

        net6 = raw_pnl - 6.0
        net12 = raw_pnl - 12.0
        pool[sig_i] = {
            "date": dates[sig_i],
            "en_i": en_i,
            "exit_idx": exit_j,
            "en_p": en_p,
            "sl_pts": init_sl,
            "net6": net6,
            "net12": net12,
            "r6": net6 / init_sl,
            "r12": net12 / init_sl,
            "daily_pts": daily_pts_contrib,
        }
    return pool


def filter_hedge_trades_from_pool(panel, pool, mode, param_a=None, hedge_ratio=0.50, noise_arr=None, calc_overlay=False):
    n = len(panel)
    trades = []
    hedge_daily_ret_pct = np.zeros(n, dtype=float) if calc_overlay else None
    hedge_active_days = np.zeros(n, dtype=bool) if calc_overlay else None
    next_free = 65

    d_cls = panel["d_cl"].to_numpy(float)
    d_ops = panel["d_op"].to_numpy(float)
    d_his = panel["d_hi"].to_numpy(float)
    ma5s = panel["ma5"].to_numpy(float)
    ma20s = panel["ma20"].to_numpy(float)
    ma60s = panel["ma60"].to_numpy(float)
    ma60_slp = panel["ma60_slope5"].to_numpy(float)
    f3s = panel["f_3d_yi"].to_numpy(float)
    f5s = panel["f_5d_yi"].to_numpy(float)
    insts = panel["inst_yi"].to_numpy(float)
    temps = panel["regime_temp"].to_numpy(float)
    ret2s = panel["ret_2d_pct"].to_numpy(float)
    tbks = panel["tech_bk_ratio"].to_numpy(float)
    p20_los = panel["prev_20d_lo"].to_numpy(float)
    dpos = panel["day_pos"].to_numpy(float)
    pcs = panel["txo_pc_z"].to_numpy(float)
    vixs = panel["txo_vix_chg"].to_numpy(float)

    for i in range(65, n - 1):
        if i < next_free:
            continue
        nv = float(noise_arr[i]) if noise_arr is not None else 0.0

        if mode == "H1":
            f5_thr = float(param_a) if param_a is not None else -150.0
            hit = (d_cls[i] < ma60s[i]) and (ma20s[i] < ma60s[i]) and (f5s[i] + nv <= f5_thr)
        elif mode == "H2":
            t_thr = float(param_a) if param_a is not None else 35.0
            bounced = (d_his[i] >= ma5s[i]) or (ret2s[i] > -0.2)
            hit = (temps[i] <= t_thr) and (d_cls[i] < ma60s[i]) and (ma60_slp[i] < 0) and bounced and (d_cls[i] < d_ops[i]) and (tbks[i] + nv * 0.002 >= 0.50)
        elif mode == "H3":
            f3_thr = float(param_a) if param_a is not None else -150.0
            hit = np.isfinite(p20_los[i]) and (d_cls[i] < p20_los[i]) and (d_cls[i] < ma20s[i]) and (f3s[i] + nv <= f3_thr) and (dpos[i] <= 0.35)
        else:  # H4
            pc_thr = float(param_a) if param_a is not None else -0.50
            hit = (d_cls[i] < ma20s[i]) and (pcs[i] + nv * 0.01 <= pc_thr) and (vixs[i] > 0.0) and (insts[i] <= -100.0)

        if not hit:
            continue
        tr = pool[i]
        if tr is None:
            continue
        trades.append(tr)
        if calc_overlay:
            for day_j, pts_j in tr["daily_pts"].items():
                hedge_active_days[day_j] = True
                hedge_daily_ret_pct[day_j] += (pts_j / tr["en_p"] * 100.0) * hedge_ratio
        next_free = int(tr["exit_idx"])

    valid_pool = [x for x in pool[65:n - 1] if x is not None]
    overlay_stats = None
    if calc_overlay:
        spot_r = panel["spot_ret_pct"].to_numpy(float)[65:]
        hedged_r = spot_r + hedge_daily_ret_pct[65:]
        sp_nav = _calc_compound_nav_stats(spot_r)
        hd_nav = _calc_compound_nav_stats(hedged_r)
        overlay_stats = {
            "active_pct": round(float(hedge_active_days[65:].mean() * 100.0), 1),
            "spot": sp_nav,
            "hedged": hd_nav,
        }
    return trades, valid_pool, overlay_stats


def format_shield_row(name, trades, overlay_stats=None):
    if len(trades) < 8:
        return f"• {name}：樣本偏少 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 5 else _calc_pf(r6[int(len(r6) * 0.6):])
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))
    mdd_p = int(round(_calc_mdd_additive(p6), 0))

    tag = "🏆送審五關" if (pf6 >= 1.25 and pf12 >= 1.10 and len(trades) >= 15) else ("🛡️有效護盾" if pf6 >= 1.08 else "❌負期望值")
    txt = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆｜勝率 <b>{wr}%</b>｜賺賠比 <b>{_calc_payoff(p6)}:1</b>｜均 <b>{avg_p:+.1f}點</b>｜"
        f"總 <b>{tot_p:+,}點</b> (MDD -{mdd_p}點)｜R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點PF <b>{pf12}</b>)"
    )
    if overlay_stats is not None:
        sp, hd = overlay_stats["spot"], overlay_stats["hedged"]
        mdd_cut = round(sp["mdd_pct"] - hd["mdd_pct"], 1)
        txt += (
            f"\n  └ 🛡️ <b>100%現貨+50%微台對沖複利實測</b>（僅覆蓋 {overlay_stats['active_pct']}% 交易日）："
            f"組合MDD <b>-{sp['mdd_pct']:.1f}% ➔ -{hd['mdd_pct']:.1f}%</b> (減震 <b>{mdd_cut:+.1f}%</b>)｜"
            f"夏普 <b>{sp['sharpe']} ➔ {hd['sharpe']}</b>｜Calmar <b>{sp['calmar']}x ➔ {hd['calmar']}x</b>｜"
            f"5年複利 {sp['tot_pct']:+.1f}% ➔ {hd['tot_pct']:+.1f}%"
        )
    return txt, {"name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf}


def run_5gates_short_audit(name, trades, valid_pool, nb_fn, noise_fn, rng, risk_pct=0.50):
    n_tr = len(trades)
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    dates_tr = [t["date"] for t in trades]

    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top]) if n_tr > k_top else 0.0
    pf_2x = _calc_pf(r12)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    nb_pfs = nb_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    valid_all_r = np.array([x["r6"] for x in valid_pool], float)
    sample_sz = min(n_tr, len(valid_all_r))
    rand_sums = np.array([float(rng.choice(valid_all_r, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    mc_mdds, mc_pos = [], 0
    for _ in range(MC_PERMS):
        starts = rng.integers(0, n_tr, size=int(np.ceil(n_tr / 3)))
        idx_b = np.concatenate([(s + np.arange(3)) % n_tr for s in starts])[:n_tr]
        path_eq = r6[idx_b] * risk_pct
        if path_eq.sum() > 0:
            mc_pos += 1
        mc_mdds.append(_calc_mdd_additive(path_eq))
    mc95_mdd = round(float(np.percentile(mc_mdds, 95)), 2)
    mc99_mdd = round(float(np.percentile(mc_mdds, 99)), 2)
    pos_rate = round(mc_pos / MC_PERMS * 100.0, 1)

    noise_pfs = noise_fn()
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2) if noise_pfs else _calc_pf(r6)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    is_cert = (passed_cnt >= 4) and g4_ok
    verdict = "🏆 通過五關認證（可納編正式空方護盾主力！）" if is_cert else "🛡️ 未滿五關（視減震效益決定是否當保險開關）"

    return [
        f"⚖️ <b>【{name.split('｜')[0]}】五關審計：{passed_cnt}/5 關｜{verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機放空MC：{'✅' if g4_ok else '❌'} (5,000次同風控隨機放空 <b>p={p_val:.4f}</b>｜隨機放空基準均 {valid_all_r.mean():+.2f}R)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} ({risk_pct:.2f}%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ]


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261224)

    panel, night_sessions, overnight_before = build_shield_master_panel(start_5y, today_str)
    f_sd = float(max(12.0, panel["f_yi"].std() * 0.08))

    # 1. 預計算夜盤 3 種進場時點池（基準 0.55 與鄰域 0.47 / 0.63）
    np_1515 = {sm: precompute_night_short_pool(panel, night_sessions, "1515", sm) for sm in (0.47, 0.55, 0.63)}
    np_1630 = {sm: precompute_night_short_pool(panel, night_sessions, "1630", sm) for sm in (0.47, 0.55, 0.63)}
    np_us_base = precompute_night_short_pool(panel, night_sessions, "US_BRK", 0.55, 0.05)

    sec_ns = [
        f"🌙 <b>【第一項：夜盤跨夜空方護盾（防美股/費半隔夜跳空殺現貨）5年1m實測】</b>（{today_str}）",
        f"📦 樣本：日盤 <b>{len(panel)}</b> 日｜夜盤 <b>{len(night_sessions)}</b> 晚（統一隔早 08:45 開盤回補・盤中跌+1.2R推保本防深V）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    ns_specs = [
        ("NS1｜15:15外資大提款(≤-150億)＋收最低前25%破月線跨夜空", "NS1", np_1515, -150.0, (-128.0, -172.0)),
        ("NS2｜16:30電子全面收黑(≥65%)＋外資賣電＋TXO恐慌升溫跨夜空", "NS2", np_1630, 0.65, (0.58, 0.72)),
        ("NS3｜15:15收破5日箱底＋電金收黑≥65%＋外資賣超(≤-80億)跨夜空", "NS3", np_1515, -80.0, (-68.0, -92.0)),
        ("NS4｜日間偏空上膛＋美股開盤首2h跌破歐盤低點確認追空(免逆勢挨嘎)", "NS4", None, 0.05, (0.04, 0.06)),
    ]

    audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【自營商五關 ＋ 5,000次同風控隨機放空蒙地卡羅審計】</b>"]
    audit_cnt = 0

    for title, mc, p_dict, pa, (pa_lo, pa_hi) in ns_specs:
        base_pool = np_us_base if mc == "NS4" else p_dict[0.55]
        trs, v_pool = filter_night_trades_from_pool(panel, base_pool, mc, pa)
        txt, info = format_shield_row(title, trs)
        sec_ns.append(txt)
        if info and info["pf6"] >= 1.18 and info["n"] >= 15:
            audit_cnt += 1
            if mc == "NS4":
                nb_fn = (lambda plo=pa_lo, phi=pa_hi: [
                    _calc_pf([t["r6"] for t in filter_night_trades_from_pool(panel, precompute_night_short_pool(panel, night_sessions, "US_BRK", sm, bv), "NS4", bv)[0]])
                    for bv in (plo, phi) for sm in (0.47, 0.63)
                ])
            else:
                nb_fn = (lambda m=mc, pd_m=p_dict, plo=pa_lo, phi=pa_hi: [
                    _calc_pf([t["r6"] for t in filter_night_trades_from_pool(panel, pd_m[sm], m, pv)[0]])
                    for pv in (plo, phi) for sm in (0.47, 0.63)
                ])
            ns_fn = (lambda m=mc, bp=base_pool, pv=pa: [
                _calc_pf([t["r6"] for t in filter_night_trades_from_pool(panel, bp, m, pv, rng.normal(0, f_sd, len(panel)))[0]])
                for _ in range(50)
            ])
            audits.extend(run_5gates_short_audit(title, trs, v_pool, nb_fn, ns_fn, rng, risk_pct=0.50))

    # 2. 第二項：空頭環境動態 Beta 對沖底倉 (H1~H4)
    sec_h = [
        "━━━━━━━━━━━━━━━━━━",
        "🛡️ <b>【第二項：空頭環境動態 Beta 對沖底倉（獨立損益 ＆ 100%現貨庫存+50%微台對沖複利減震）】</b>",
        "💡 嚴格 T日收盤確認 ➔ T+1 08:45進場（不限期現正逆價差，解決逆價差熊市 S7 不觸發之缺口）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    h_specs = [
        ("H1｜季線雙均空頭底倉(收<MA60 & MA20<MA60 & 外資5日賣≤-150億・站回月線解)", "H1", -150.0, (-128.0, -172.0)),
        ("H2｜低溫空頭反彈力竭空(溫度≤35 & 季線下彎＋反彈收黑K & 電子黑K≥50%)", "H2", 35.0, (30.0, 40.0)),
        ("H3｜跌破20日箱底系統性破位護盾(破月低 & 外資3日賣≤-150億・12日吊燈)", "H3", -150.0, (-128.0, -172.0)),
        ("H4｜TXO選擇權恐慌螺旋護盾(收<MA20 & PC偏空≤-0.5σ & VIX升 & 法人賣百億・6日)", "H4", -0.50, (-0.42, -0.58)),
    ]

    for title, mc, pa, (pa_lo, pa_hi) in h_specs:
        hp_base = precompute_hedge_pool(panel, overnight_before, mc, 1.0)
        trs, v_pool, ov_st = filter_hedge_trades_from_pool(panel, hp_base, mc, pa, hedge_ratio=0.50, calc_overlay=True)
        txt, info = format_shield_row(title, trs, overlay_stats=ov_st)
        sec_h.append(txt)
        if info and info["pf6"] >= 1.18 and info["n"] >= 12:
            audit_cnt += 1
            hp_nb = {sm: precompute_hedge_pool(panel, overnight_before, mc, sm) for sm in (0.85, 1.15)}
            nb_fn = (lambda m=mc, hpd=hp_nb, plo=pa_lo, phi=pa_hi: [
                _calc_pf([t["r6"] for t in filter_hedge_trades_from_pool(panel, hpd[sm], m, pv)[0]])
                for pv in (plo, phi) for sm in (0.85, 1.15)
            ])
            ns_fn = (lambda m=mc, bp=hp_base, pv=pa: [
                _calc_pf([t["r6"] for t in filter_hedge_trades_from_pool(panel, bp, m, pv, 0.50, rng.normal(0, f_sd, len(panel)))[0]])
                for _ in range(50)
            ])
            audits.extend(run_5gates_short_audit(title, trs, v_pool, nb_fn, ns_fn, rng, risk_pct=0.50))

    if audit_cnt == 0:
        audits.append("ℹ️ 本批無策略達 R-PF ≥ 1.18 獨立五關門檻（請檢視上方現貨對沖減震幅度評估是否作為純保險開關）。")

    send_chunked_telegram([sec_ns, sec_h, audits])


if __name__ == "__main__":
    main()
