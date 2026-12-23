import os
import sys
import time
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    send_telegram_text,
    TX_1M_CACHE_PATH,
)
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

MC_PERMS = 5000


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    return round(gw / gl, 2) if gl > 1e-9 else (9.99 if gw > 0 else 0.0)


def _calc_mdd(arr):
    a = np.asarray(arr, dtype=float)
    if len(a) == 0:
        return 0.0
    a = np.where(np.isfinite(a), a, 0.0)
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _park5_fallback(hi_arr, lo_arr):
    hl = np.log(np.maximum(hi_arr, 1.0) / np.maximum(lo_arr, 1.0))
    sigma = np.sqrt(np.mean(hl ** 2) / (4.0 * np.log(2.0)))
    return float(sigma * hi_arr[-1] * 1.6)


def send_chunked_telegram(sections):
    buf, cur_len, part = [], 0, 1
    for sec in sections:
        if not sec:
            continue
        txt_sec = "\n".join(sec)
        if cur_len + len(txt_sec) > 3500 and buf:
            out = "\n".join(buf)
            print(out)
            send_telegram_text(out, label=f"永豐API全天候順勢終極定案審計({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"永豐API全天候順勢終極定案審計({part})")


# ==============================================================================
# 純 NumPy datetime64[D] 重取樣引擎（15m / 30m 雙主軸 ＋ 嚴格無偷看日線結構對齊）
# ==============================================================================
def load_and_resample_tx_15_30(start_5y):
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_CACHE_PATH}")

    t0 = time.time()
    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.strip().str.replace("/", "-", regex=False).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.strip().str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[
        (m1["close"] > 0)
        & (m1["date"] >= start_5y)
        & m1["date"].str.match(r"^\d{4}-\d{2}-\d{2}$", na=False)
        & m1["t5"].str.match(r"^\d{2}:\d{2}$", na=False)
    ].reset_index(drop=True)

    day_mask = (m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")
    day_ohlc = m1[day_mask].groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    day_ohlc = day_ohlc[day_ohlc["cnt"] >= 60].sort_values("date").reset_index(drop=True)

    hi_d, lo_d, cl_d = day_ohlc["d_hi"].to_numpy(float), day_ohlc["d_lo"].to_numpy(float), day_ohlc["d_cl"].to_numpy(float)
    p5_vals = []
    for i in range(len(day_ohlc)):
        if i < 4:
            p5_vals.append(250.0)
        elif calc_parkinson_range_pts is not None:
            v = calc_parkinson_range_pts(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1], cl_d[i - 4:i + 1], window=5)
            p5_vals.append(float(v) if (v and v > 0) else _park5_fallback(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
        else:
            p5_vals.append(_park5_fallback(hi_d[i - 4:i + 1], lo_d[i - 4:i + 1]))
    p5_vals_arr = np.asarray(p5_vals, dtype=float)

    ma20_arr = day_ohlc["d_cl"].rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    lo2d_arr = day_ohlc["d_lo"].rolling(2, min_periods=1).min().to_numpy(float)
    hi3d_arr = day_ohlc["d_hi"].rolling(3, min_periods=1).max().to_numpy(float)
    lo3d_arr = day_ohlc["d_lo"].rolling(3, min_periods=1).min().to_numpy(float)

    op15 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    d_arr = m1["date"].to_numpy(dtype="U10")
    uniq_d, inv_d = np.unique(d_arr, return_inverse=True)
    uniq_day_min = uniq_d.astype("datetime64[D]").astype(np.int64) * 1440

    hh = m1["t5"].str.slice(0, 2).to_numpy(dtype=np.int64)
    mm = m1["t5"].str.slice(3, 5).to_numpy(dtype=np.int64)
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
    op_a = m1["open"].to_numpy(float)[order]
    hi_a = m1["max"].to_numpy(float)[order]
    lo_a = m1["min"].to_numpy(float)[order]
    cl_a = m1["close"].to_numpy(float)[order]
    hh_a = hh[order]
    mm_a = mm[order]

    dedup_mask = np.r_[True, ts_min[1:] != ts_min[:-1]]
    if not dedup_mask.all():
        ts_min = ts_min[dedup_mask]
        op_a = op_a[dedup_mask]
        hi_a = hi_a[dedup_mask]
        lo_a = lo_a[dedup_mask]
        cl_a = cl_a[dedup_mask]
        hh_a = hh_a[dedup_mask]
        mm_a = mm_a[dedup_mask]

    uniq_epoch_days, inv_ed = np.unique(ts_min // 1440, return_inverse=True)
    uniq_date_strs = uniq_epoch_days.astype("datetime64[D]").astype("U10")
    cal_dates_sorted = uniq_date_strs[inv_ed]

    td_close_ts = td_dates_arr.astype("datetime64[D]").astype(np.int64) * 1440 + (13 * 60 + 45)
    known_idx = np.clip(np.searchsorted(td_close_ts, ts_min, side="right") - 1, 0, len(td_close_ts) - 1)

    p5_1m = p5_vals_arr[known_idx]
    ma20_1m = ma20_arr[known_idx]
    hi3d_1m = hi3d_arr[known_idx]
    lo2d_1m = lo2d_arr[known_idx]
    lo3d_1m = lo3d_arr[known_idx]

    time_gap = np.r_[9999, ts_min[1:] - ts_min[:-1]]
    sess_id_1m = np.cumsum(time_gap >= 60).astype(np.int64)

    def _fast_agg(freq):
        b = (ts_min - 45) // freq if freq == 15 else (ts_min // freq)
        starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (sess_id_1m[1:] != sess_id_1m[:-1])])
        ends = np.r_[starts[1:] - 1, len(b) - 1]
        df_tf = pd.DataFrame({
            "date": cal_dates_sorted[starts],
            "hh": hh_a[starts],
            "mm": mm_a[starts],
            "ts_min": ts_min[starts],
            "end_ts_min": ts_min[ends],
            "sess_id": sess_id_1m[starts],
            "open": op_a[starts],
            "high": np.maximum.reduceat(hi_a, starts),
            "low": np.minimum.reduceat(lo_a, starts),
            "close": cl_a[ends],
            "park5": p5_1m[ends],
            "d_ma20": ma20_1m[ends],
            "d_hi3": hi3d_1m[ends],
            "d_lo2": lo2d_1m[ends],
            "d_lo3": lo3d_1m[ends],
        })
        s_starts = np.flatnonzero(np.r_[True, df_tf["sess_id"].to_numpy()[1:] != df_tf["sess_id"].to_numpy()[:-1]])
        s_inv = np.repeat(np.arange(len(s_starts)), np.diff(np.r_[s_starts, len(df_tf)]))
        df_tf["sess_open"] = df_tf["open"].to_numpy()[s_starts[s_inv]]
        df_tf["sess_bar_no"] = np.arange(len(df_tf)) - s_starts[s_inv]

        df_tf["sess_cum_hi"] = df_tf.groupby("sess_id")["high"].cummax()
        df_tf["sess_cum_lo"] = df_tf.groupby("sess_id")["low"].cummin()
        df_tf["sess_prev_hi"] = df_tf.groupby("sess_id")["sess_cum_hi"].shift(1).fillna(df_tf["sess_open"])
        df_tf["sess_prev_lo"] = df_tf.groupby("sess_id")["sess_cum_lo"].shift(1).fillna(df_tf["sess_open"])
        return df_tf

    tfs = {15: _fast_agg(15), 30: _fast_agg(30)}
    print(f"⚡ 重取樣完成 ({len(ts_min):,} 根1m ➔ 15m:{len(tfs[15]):,} / 30m:{len(tfs[30]):,})：{time.time() - t0:.2f}s")
    return tfs, len(day_ohlc)


# ==============================================================================
# 不對稱模擬核心（同時記錄進出場時間戳、6點基準 / 12點雙倍 / 18點極端3倍滑價壓測）
# ==============================================================================
def simulate_asymmetric_trades(df_tf, sig_dir, long_exit_cfg, short_exit_cfg, strat_id="", risk_pct=0.30):
    n = len(df_tf)
    ops = df_tf["open"].to_numpy(float)
    his = df_tf["high"].to_numpy(float)
    los = df_tf["low"].to_numpy(float)
    cls = df_tf["close"].to_numpy(float)
    p5s = df_tf["park5"].to_numpy(float)
    dates = df_tf["date"].to_numpy(str)
    hhs = df_tf["hh"].to_numpy(int)
    ts_s = df_tf["ts_min"].to_numpy(np.int64)
    ts_e = df_tf["end_ts_min"].to_numpy(np.int64)
    sig = np.asarray(sig_dir, dtype=int)

    def _eval_one(en_i, d_sign):
        en_p = ops[en_i]
        if en_p <= 0:
            return None
        ec = long_exit_cfg if d_sign == 1 else short_exit_cfg
        sl_pts = float(np.clip(p5s[en_i - 1] * ec["sl_m"], 70.0, 900.0))
        cur_sl = sl_pts
        best_pnl = 0.0
        be_r = ec.get("be_r")
        tr_trig_r = ec.get("tr_trig_r")
        tr_back_r = ec.get("tr_back_r", 1.1)
        tp_pts = (sl_pts * ec["tp_r"]) if (ec.get("tp_r") is not None) else 1e9
        end_i = min(en_i + int(ec["hold_bars"]) - 1, n - 1)
        raw_pnl, ex_i = None, end_i

        for j in range(en_i, end_i + 1):
            if j > en_i:
                op_pnl = d_sign * (ops[j] - en_p)
                if op_pnl <= -cur_sl:
                    raw_pnl, ex_i = op_pnl, j
                    break
                if op_pnl >= tp_pts:
                    raw_pnl, ex_i = op_pnl, j
                    break

            worst_pnl = d_sign * ((los[j] - en_p) if d_sign == 1 else (his[j] - en_p))
            peak_bar = d_sign * ((his[j] - en_p) if d_sign == 1 else (los[j] - en_p))

            if worst_pnl <= -cur_sl:
                raw_pnl, ex_i = -cur_sl, j
                break
            if peak_bar >= tp_pts:
                raw_pnl, ex_i = tp_pts, j
                break

            if peak_bar > best_pnl:
                best_pnl = peak_bar
            if be_r is not None and best_pnl >= be_r * sl_pts:
                cur_sl = min(cur_sl, -0.08 * sl_pts)
            if tr_trig_r is not None and best_pnl >= tr_trig_r * sl_pts:
                cur_sl = min(cur_sl, -(best_pnl - tr_back_r * sl_pts))

        if raw_pnl is None:
            raw_pnl = d_sign * (cls[end_i] - en_p)
            ex_i = end_i

        net6 = raw_pnl - 6.0
        net12 = raw_pnl - 12.0
        net18 = raw_pnl - 18.0  # API 市價/IOC 於黑天鵝瞬間之 3 倍極端滑價壓測
        return {
            "strat_id": strat_id,
            "risk_pct": risk_pct,
            "date": dates[en_i],
            "entry_hh": int(hhs[en_i]),
            "entry_ts": int(ts_s[en_i]),
            "exit_ts": int(ts_e[ex_i]),
            "dir": d_sign,
            "exit_i": ex_i,
            "sl_pts": sl_pts,
            "net6": net6,
            "net12": net12,
            "net18": net18,
            "r6": net6 / sl_pts,
            "r12": net12 / sl_pts,
            "r18": net18 / sl_pts,
            "eq_pct6": (net6 / sl_pts) * risk_pct,
        }

    trades = []
    next_free = 80
    for i in range(80, n - 1):
        if i < next_free or sig[i] == 0:
            continue
        tr = _eval_one(i + 1, int(sig[i]))
        if tr is not None:
            trades.append(tr)
            next_free = int(tr["exit_i"])

    return trades, _eval_one


def build_random_pool(df_tf, eval_fn, long_ratio, rng, pool_size=4000):
    n = len(df_tf)
    cand_indices = rng.integers(81, n - 2, size=pool_size)
    cand_dirs = np.where(rng.random(size=pool_size) < long_ratio, 1, -1)
    pool_r6 = []
    for en_i, d_s in zip(cand_indices, cand_dirs):
        tr = eval_fn(int(en_i), int(d_s))
        if tr is not None:
            pool_r6.append(tr["r6"])
    return np.array(pool_r6, dtype=float)


# ==============================================================================
# 三大優勝順勢引擎訊號生成器：A2 (30m壓縮甦醒) / A1 (15m衝擊波肯特納) / A3L (15m純多深V軋空)
# ==============================================================================
def gen_a2_30m_squeeze(df30, l_comp=0.78, s_comp=0.72, noise_arr=None):
    cl = df30["close"].to_numpy(float)
    op = df30["open"].to_numpy(float)
    hi = df30["high"].to_numpy(float)
    lo = df30["low"].to_numpy(float)
    p5 = df30["park5"].to_numpy(float)
    ma20 = df30["d_ma20"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    box_hi = pd.Series(hi).shift(1).rolling(20).max().to_numpy(float)
    box_lo = pd.Series(lo).shift(1).rolling(20).min().to_numpy(float)
    box_rng = box_hi - box_lo

    long_hit = (box_rng > 25.0) & (box_rng <= l_comp * p5) & (cl > ma20) & (cl > box_hi + 0.12 * p5) & ((cl - op) >= 0.14 * p5)
    short_hit = (box_rng > 25.0) & (box_rng <= s_comp * p5) & (cl < ma20) & (cl < box_lo - 0.22 * p5) & ((op - cl) >= 0.22 * p5)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_a1_15m_keltner(df15, l_k=2.6, s_k=3.6, noise_arr=None):
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    p5 = df15["park5"].to_numpy(float)
    ma20 = df15["d_ma20"].to_numpy(float)
    hi3 = df15["d_hi3"].to_numpy(float)
    lo3 = df15["d_lo3"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_cl = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr20 = pd.Series(tr).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    ema20 = pd.Series(cl).ewm(span=20, adjust=False).mean().shift(1).bfill().to_numpy(float)
    prev_atr = np.r_[atr20[0], atr20[:-1]]
    body = cl - op

    long_hit = (cl > ma20) & (cl > hi3) & (cl > ema20 + l_k * prev_atr) & (body >= 1.6 * prev_atr) & ((cl - prev_cl) >= 0.26 * p5)
    short_hit = (cl < lo3) & (cl < ema20 - s_k * prev_atr) & (-body >= 2.2 * prev_atr) & ((prev_cl - cl) >= 0.40 * p5)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_a3L_15m_deep_v_long_only(df15, l_dip=0.45, rev_p5=0.22, noise_arr=None):
    """A3L｜砍除拖累之空方腿，專留『急跌 >= 0.45*P5 後暴力深V翻紅站上開盤 +0.22*P5』純多軋空引擎"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    s_id = df15["sess_id"].to_numpy(int)
    s_op = df15["sess_open"].to_numpy(float)
    s_plo = df15["sess_prev_lo"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    p5 = df15["park5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    raw_long = (b_no >= 2) & ((s_op - s_plo) >= l_dip * p5) & (cl >= s_op + rev_p5 * p5) & ((cl - op) >= 0.15 * p5)

    out = np.zeros(len(cl), dtype=int)
    last_l_sid = -1
    for idx in np.flatnonzero(raw_long):
        sid = s_id[idx]
        if sid != last_l_sid:
            out[idx] = 1
            last_l_sid = sid
    return out


# ==============================================================================
# 終極五關審計（按實際校準風險預算 risk_pct 檢核 G5 MDD，並加測 18點 3倍極端滑價）
# ==============================================================================
def run_final_5gates_audit(name, trades, risk_pct, rand_pool_r6, neighbor_fn, noise_fn, rng):
    n_tr = len(trades)
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    r18 = np.array([t["r18"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates_tr = [t["date"] for t in trades]
    hhs = np.array([t["entry_hh"] for t in trades], int)

    overnight_mask = (hhs >= 1) & (hhs < 6)
    ov_cnt = int(overnight_mask.sum())
    ov_pts = int(round(float(p6[overnight_mask].sum()), 0)) if ov_cnt > 0 else 0

    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top]) if n_tr > k_top else 0.0
    pf_2x = _calc_pf(r12)
    pf_3x = _calc_pf(r18)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    nb_pfs = neighbor_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    sample_sz = min(n_tr, len(rand_pool_r6))
    rand_sums = np.array([float(rng.choice(rand_pool_r6, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    mc_mdds, mc_pos = [], 0
    for _ in range(MC_PERMS):
        starts = rng.integers(0, n_tr, size=int(np.ceil(n_tr / 3)))
        idx_b = np.concatenate([(s + np.arange(3)) % n_tr for s in starts])[:n_tr]
        path_eq = r6[idx_b] * risk_pct
        if path_eq.sum() > 0:
            mc_pos += 1
        mc_mdds.append(_calc_mdd(path_eq))
    mc95_mdd = round(float(np.percentile(mc_mdds, 95)), 2)
    mc99_mdd = round(float(np.percentile(mc_mdds, 99)), 2)
    pos_rate = round(mc_pos / MC_PERMS * 100.0, 1)

    noise_pfs = noise_fn()
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2) if noise_pfs else _calc_pf(r6)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    is_full = (passed_cnt == 5)
    is_cert = (passed_cnt >= 4) and g4_ok
    badge = "🏆 5/5 滿貫認證" if is_full else ("✅ 4/5 認證通過" if is_cert else "❌ 未過關")

    tot_pts = int(round(float(p6.sum()), 0))
    tot_eq_pct = round(float(r6.sum() * risk_pct), 1)
    real_mdd_pct = _calc_mdd(r6 * risk_pct)
    top3_str = "/".join(f"{x:+.0f}" for x in sorted(p6, reverse=True)[:3])

    lines = [
        f"⚖️ <b>【{name}】</b>（單筆風險 <b>{risk_pct:.2f}%</b>）➔ <b>{passed_cnt}/5 關｜{badge}</b>",
        f"  ├ 5年戰績：{n_tr}筆｜勝率 <b>{(p6>0).mean()*100:.1f}%</b>｜均 <b>{p6.mean():+.1f}點</b>｜總 <b>{tot_pts:+,}點</b>｜最大3筆(<b>{top3_str}</b>)",
        f"  ├ 淨值貢獻：累計 <b>{tot_eq_pct:+.1f}%</b> (實盤MDD <b>-{real_mdd_pct:.2f}%</b>｜報風比 <b>{tot_eq_pct/max(0.5, real_mdd_pct):.2f}x</b>)｜深夜01-05時貢獻 {ov_cnt}筆({ov_pts:+,}點)",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點PF <b>{pf_2x}</b> / 18點極端滑價PF <b>{pf_3x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機進場MC：{'✅' if g4_ok else '❌'} (5,000次同風控隨機進場 <b>p={p_val:.4f}</b>)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} ({risk_pct:.2f}%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / MC99 -{mc99_mdd}% / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ]
    return lines, passed_cnt, is_cert


# ==============================================================================
# 永豐 Shioaji API 組合去重與『同向互斥倉位鎖』合體引擎模擬
# ==============================================================================
def audit_shioaji_combined_portfolio(trades_dict):
    lines = [
        "━━━━━━━━━━━━━━━━━━",
        "🤖 <b>【永豐 Shioaji API 全自動合體引擎：共線性去重 ＆ 逐年淨值審計】</b>",
    ]

    combos = [
        ("雙核主力【A2壓縮甦醒 + A1衝擊波】(同向互斥最多1槽・避免疊加槓桿)", ["A2", "A1"], 1),
        ("雙核主力【A2壓縮甦醒 + A1衝擊波】(允許共振最多2槽・上限0.65%風險)", ["A2", "A1"], 2),
        ("三核全開【A2 + A1 + A3L純多深V】(同向最多2槽・上限0.65%風險)", ["A2", "A1", "A3L"], 2),
    ]

    for title, keys, max_same_dir in combos:
        all_trs = []
        for k in keys:
            all_trs.extend(trades_dict.get(k, []))
        prio = {"A2": 0, "A1": 1, "A3L": 2}
        all_trs.sort(key=lambda x: (x["entry_ts"], prio.get(x["strat_id"], 9)))

        accepted = []
        active_pos = []
        skipped_overlap = 0

        for tr in all_trs:
            en_t = tr["entry_ts"]
            active_pos = [(ext, d) for (ext, d) in active_pos if ext > en_t]
            same_dir_cnt = sum(1 for (_, d) in active_pos if d == tr["dir"])
            if same_dir_cnt >= max_same_dir:
                skipped_overlap += 1
                continue
            accepted.append(tr)
            active_pos.append((tr["exit_ts"], tr["dir"]))

        if not accepted:
            continue

        p6 = np.array([t["net6"] for t in accepted], float)
        eq6 = np.array([t["eq_pct6"] for t in accepted], float)
        eq12 = np.array([t["r12"] * t["risk_pct"] for t in accepted], float)
        eq18 = np.array([t["r18"] * t["risk_pct"] for t in accepted], float)
        yrs = np.array([t["date"][:4] for t in accepted], str)

        tot_pts = int(round(float(p6.sum()), 0))
        tot_eq = round(float(eq6.sum()), 1)
        mdd_eq = _calc_mdd(eq6)
        calmar_like = round(tot_eq / max(0.5, mdd_eq), 2)
        pf6 = _calc_pf(eq6)
        pf12 = _calc_pf(eq12)
        pf18 = _calc_pf(eq18)

        yr_parts = []
        for y in sorted(set(yrs)):
            y_sum = float(eq6[yrs == y].sum())
            yr_parts.append(f"{y}:{y_sum:+.1f}%")
        yr_txt = " / ".join(yr_parts)

        lines.append(
            f"• <b>{title}</b>\n"
            f"  ├ 實戰執行：<b>{len(accepted)}筆</b> (自動攔截重疊訊號 {skipped_overlap}筆)｜總點數 <b>{tot_pts:+,}點</b>\n"
            f"  ├ 組合淨值：5年 <b>{tot_eq:+.1f}%</b>｜組合實盤MDD <b>-{mdd_eq:.2f}%</b>｜報風比 <b>{calmar_like}x</b>\n"
            f"  ├ 摩擦壓測：6點PF <b>{pf6}</b> ｜ 12點雙倍滑價PF <b>{pf12}</b> ｜ 18點極端3倍滑價PF <b>{pf18}</b>\n"
            f"  └ 逐年表現：{yr_txt}"
        )

    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261224)

    tfs, n_days = load_and_resample_tx_15_30(start_5y)
    df15, df30 = tfs[15], tfs[30]
    scale15 = np.maximum((df15["high"] - df15["low"]).to_numpy(float) * 0.08, 1.0)
    scale30 = np.maximum((df30["high"] - df30["low"]).to_numpy(float) * 0.08, 1.0)

    L_WIDE_15M  = {"sl_m": 0.50, "be_r": 1.6, "tr_trig_r": 2.2, "tr_back_r": 1.25, "tp_r": None, "hold_bars": 64}
    S_FAST_15M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.80, "tp_r": 3.5,  "hold_bars": 18}
    L_SWING_30M = {"sl_m": 0.55, "be_r": 1.8, "tr_trig_r": 2.3, "tr_back_r": 1.30, "tp_r": None, "hold_bars": 72}
    S_FAST_30M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.85, "tp_r": 3.2,  "hold_bars": 16}

    def _sc(cfg, m):
        c = dict(cfg)
        c["sl_m"] = round(cfg["sl_m"] * m, 4)
        return c

    candidates = [
        {
            "id": "A2",
            "name": "A2｜30分K不對稱『10h壓縮甦醒突破』(多抱36h無上限 / 空月線下快打8h)",
            "risk_pct": 0.30,
            "df": df30, "l_cfg": L_SWING_30M, "s_cfg": S_FAST_30M,
            "sig": lambda: gen_a2_30m_squeeze(df30, 0.78, 0.72),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df30, gen_a2_30m_squeeze(df30, lc, sc), _sc(L_SWING_30M, sm), _sc(S_FAST_30M, sm))[0]])
                for lc, sc in [(0.68, 0.62), (0.88, 0.82)] for sm in (0.85, 1.15)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df30, gen_a2_30m_squeeze(df30, 0.78, 0.72, rng.normal(0, 1, len(df30)) * scale30), L_SWING_30M, S_FAST_30M)[0]])
                for _ in range(50)
            ],
        },
        {
            "id": "A1",
            "name": "A1｜15分K不對稱『衝擊波肯特納突破』(多2.6σ抱16h / 空3.6σ破3日底高溫閃崩快打)",
            "risk_pct": 0.35,
            "df": df15, "l_cfg": L_WIDE_15M, "s_cfg": S_FAST_15M,
            "sig": lambda: gen_a1_15m_keltner(df15, 2.6, 3.6),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df15, gen_a1_15m_keltner(df15, lk, sk), _sc(L_WIDE_15M, sm), _sc(S_FAST_15M, sm))[0]])
                for lk, sk in [(2.25, 3.15), (2.95, 4.05)] for sm in (0.85, 1.15)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df15, gen_a1_15m_keltner(df15, 2.6, 3.6, rng.normal(0, 1, len(df15)) * scale15), L_WIDE_15M, S_FAST_15M)[0]])
                for _ in range(50)
            ],
        },
        {
            "id": "A3L",
            "name": "A3L｜15分K純多『急跌深V絕地大軋空』(砍除空方拖累腿・先跌≥0.45P5後暴力翻紅抱16h)",
            "risk_pct": 0.30,
            "df": df15, "l_cfg": L_WIDE_15M, "s_cfg": S_FAST_15M,
            "sig": lambda: gen_a3L_15m_deep_v_long_only(df15, 0.45, 0.22),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df15, gen_a3L_15m_deep_v_long_only(df15, ld, rv), _sc(L_WIDE_15M, sm), S_FAST_15M)[0]])
                for ld, rv in [(0.38, 0.19), (0.52, 0.25)] for sm in (0.85, 1.15)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_asymmetric_trades(df15, gen_a3L_15m_deep_v_long_only(df15, 0.45, 0.22, rng.normal(0, 1, len(df15)) * scale15), L_WIDE_15M, S_FAST_15M)[0]])
                for _ in range(50)
            ],
        },
    ]

    sec_head = [
        f"🏆 <b>【永豐 Shioaji API 全天候順勢突破主力・終極定案五關審計】</b>（{today_str}）",
        f"📦 樣本：{n_days} 交易日夜全盤（含單趟6點 / 12點雙倍 / 18點極端3倍滑價壓測 ＋ 組合共線性互斥鎖審計）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    trades_dict = {}
    audit_blocks = []

    for c in candidates:
        sig_arr = c["sig"]()
        trs, eval_fn = simulate_asymmetric_trades(c["df"], sig_arr, c["l_cfg"], c["s_cfg"], strat_id=c["id"], risk_pct=c["risk_pct"])
        trades_dict[c["id"]] = trs
        if len(trs) < 15:
            audit_blocks.append([f"• {c['name']}：樣本不足 ({len(trs)}筆)"])
            continue
        long_ratio = sum(1 for t in trs if t["dir"] == 1) / len(trs)
        rand_pool = build_random_pool(c["df"], eval_fn, long_ratio, rng, pool_size=4000)
        blk_lines, _, _ = run_final_5gates_audit(c["name"], trs, c["risk_pct"], rand_pool, c["nb"], c["noise"], rng)
        audit_blocks.append(blk_lines)

    combo_lines = audit_shioaji_combined_portfolio(trades_dict)

    send_chunked_telegram([sec_head, *audit_blocks, combo_lines])


if __name__ == "__main__":
    main()
