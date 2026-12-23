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
            send_telegram_text(out, label=f"台指不對稱多空順勢實測({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"台指不對稱多空順勢實測({part})")


# ==============================================================================
# 極速純 NumPy datetime64[D] 重取樣引擎 ＋ 嚴格無偷看日線結構對齊 (MA20 / N日高低箱型)
# ==============================================================================
def load_and_resample_tx_multi_tf(start_5y):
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

    # 1. 計算每日日盤 (08:45~13:45) 無偷看 Parkinson5、MA20 與過去 N 日高低點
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

    # 在交易日 k 13:45 收盤後才確立之日線結構（嚴格向後對齊至之後的分K，零偷看）
    ma20_arr = day_ohlc["d_cl"].rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    lo2d_arr = day_ohlc["d_lo"].rolling(2, min_periods=1).min().to_numpy(float)
    hi3d_arr = day_ohlc["d_hi"].rolling(3, min_periods=1).max().to_numpy(float)
    lo3d_arr = day_ohlc["d_lo"].rolling(3, min_periods=1).min().to_numpy(float)
    hi5d_arr = day_ohlc["d_hi"].rolling(5, min_periods=2).max().to_numpy(float)
    lo5d_arr = day_ohlc["d_lo"].rolling(5, min_periods=2).min().to_numpy(float)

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
    prev_d1345_1m = cl_d[known_idx]
    ma20_1m = ma20_arr[known_idx]
    hi3d_1m = hi3d_arr[known_idx]
    lo2d_1m = lo2d_arr[known_idx]
    lo3d_1m = lo3d_arr[known_idx]
    hi5d_1m = hi5d_arr[known_idx]
    lo5d_1m = lo5d_arr[known_idx]

    time_gap = np.r_[9999, ts_min[1:] - ts_min[:-1]]
    sess_id_1m = np.cumsum(time_gap >= 60).astype(np.int64)

    def _fast_agg(freq):
        b = (ts_min - 45) // freq if freq in (5, 15) else (ts_min // freq)
        starts = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (sess_id_1m[1:] != sess_id_1m[:-1])])
        ends = np.r_[starts[1:] - 1, len(b) - 1]
        df_tf = pd.DataFrame({
            "date": cal_dates_sorted[starts],
            "hh": hh_a[starts],
            "mm": mm_a[starts],
            "ts_min": ts_min[starts],
            "sess_id": sess_id_1m[starts],
            "open": op_a[starts],
            "high": np.maximum.reduceat(hi_a, starts),
            "low": np.minimum.reduceat(lo_a, starts),
            "close": cl_a[ends],
            "park5": p5_1m[ends],
            "prev_d1345_cl": prev_d1345_1m[starts],
            "d_ma20": ma20_1m[ends],
            "d_hi3": hi3d_1m[ends],
            "d_lo2": lo2d_1m[ends],
            "d_lo3": lo3d_1m[ends],
            "d_hi5": hi5d_1m[ends],
            "d_lo5": lo5d_1m[ends],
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

    tfs = {f: _fast_agg(f) for f in (5, 10, 15, 30)}
    print(
        f"⚡ 極速重取樣完成 ({len(ts_min):,} 根1m ➔ "
        f"5m:{len(tfs[5]):,} / 10m:{len(tfs[10]):,} / 15m:{len(tfs[15]):,} / 30m:{len(tfs[30]):,})："
        f"耗時 {time.time() - t0:.2f} 秒"
    )
    return tfs, len(day_ohlc)


# ==============================================================================
# 不對稱多空凸性模擬核心：多單與空單擁有各自獨立的停損、保本、吊燈、停利與持倉時間
# ==============================================================================
def simulate_asymmetric_convex_trades(df_tf, sig_dir, long_exit_cfg, short_exit_cfg):
    n = len(df_tf)
    ops = df_tf["open"].to_numpy(float)
    his = df_tf["high"].to_numpy(float)
    los = df_tf["low"].to_numpy(float)
    cls = df_tf["close"].to_numpy(float)
    p5s = df_tf["park5"].to_numpy(float)
    dates = df_tf["date"].to_numpy(str)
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
        return {
            "date": dates[en_i],
            "dir": d_sign,
            "exit_i": ex_i,
            "sl_pts": sl_pts,
            "net6": net6,
            "net12": net12,
            "r6": net6 / sl_pts,
            "r12": net12 / sl_pts,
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


def build_asymmetric_random_pool(df_tf, eval_fn, long_ratio, rng, pool_size=4000):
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
# 7 大『多空不對稱標準』全天候順勢突破 & 黑/白天鵝訊號生成器
# ==============================================================================
def gen_a1_15m_asymmetric_keltner(df15, l_k=2.6, s_k=3.6, noise_arr=None):
    """A1｜15分K 不對稱『衝擊波肯特納突破』(多順月線破3日高長抱 / 空3.6σ破3日底閃崩快打)"""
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


def gen_a2_30m_asymmetric_squeeze(df30, l_comp=0.78, s_comp=0.72, noise_arr=None):
    """A2｜30分K 不對稱『10h 橫盤壓縮甦醒突破』(多站月線抱36h / 空月線下重挫破箱底快打8h)"""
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


def gen_a3_15m_asymmetric_deep_v(df15, l_dip=0.45, s_pump=0.35, noise_arr=None):
    """A3｜15分K 不對稱『深V絕地軋空 vs 高檔倒V閃崩』"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    s_id = df15["sess_id"].to_numpy(int)
    s_op = df15["sess_open"].to_numpy(float)
    s_plo = df15["sess_prev_lo"].to_numpy(float)
    s_phi = df15["sess_prev_hi"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    p5 = df15["park5"].to_numpy(float)
    lo2 = df15["d_lo2"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    raw_long = (b_no >= 2) & ((s_op - s_plo) >= l_dip * p5) & (cl >= s_op + 0.22 * p5) & ((cl - op) >= 0.15 * p5)
    raw_short = (b_no >= 2) & ((s_phi - s_op) >= s_pump * p5) & (cl <= s_op - 0.38 * p5) & (cl < lo2) & ((op - cl) >= 0.20 * p5)

    out = np.zeros(len(cl), dtype=int)
    last_l_sid, last_s_sid = -1, -1
    for idx in np.flatnonzero(raw_long | raw_short):
        sid = s_id[idx]
        if raw_long[idx] and sid != last_l_sid:
            out[idx] = 1
            last_l_sid = sid
        elif raw_short[idx] and sid != last_s_sid:
            out[idx] = -1
            last_s_sid = sid
    return out


def gen_a4_5m_true_black_swan_short(df5, crash_p5=0.52, noise_arr=None):
    """A4｜5分K 純空『真・黑天鵝瀑布閃崩空 2.0』(15分暴殺 >= 0.52*P5 破 2 日底)"""
    cl = df5["close"].to_numpy(float)
    op = df5["open"].to_numpy(float)
    p5 = df5["park5"].to_numpy(float)
    lo2 = df5["d_lo2"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    cl_lag3 = pd.Series(cl).shift(3).bfill().to_numpy(float)
    ema60 = pd.Series(cl).ewm(span=60, adjust=False).mean().shift(3).bfill().to_numpy(float)

    was_elevated = cl_lag3 >= (ema60 - 0.20 * p5)
    crash_short = was_elevated & ((cl_lag3 - cl) >= crash_p5 * p5) & (cl < lo2) & (cl < op)
    return np.where(crash_short, -1, 0)


def gen_a5_15m_white_swan_5d_breakout_long(df15, atr_m=1.9, max_bias_pct=4.5, noise_arr=None):
    """A5｜15分K 純多『5日箱頂突破＋長紅白天鵝引擎』"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    p5 = df15["park5"].to_numpy(float)
    ma20 = df15["d_ma20"].to_numpy(float)
    hi5 = df15["d_hi5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_cl = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr20 = pd.Series(tr).shift(1).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    bias20 = (cl - ma20) / np.maximum(ma20, 1.0) * 100.0

    fresh_cross = (prev_cl <= hi5 + 0.02 * p5) & (cl >= hi5 + 0.06 * p5)
    long_hit = fresh_cross & (cl > ma20) & (bias20 <= max_bias_pct) & ((cl - op) >= atr_m * atr20)
    return np.where(long_hit, 1, 0)


def gen_a6_10m_asymmetric_step_targets(df10, l_atr=2.3, s_atr=3.0, noise_arr=None):
    """A6｜10分K 不對稱『動能突破 ＋ 多 5R / 空 3R 差異化大點數停利』"""
    cl = df10["close"].to_numpy(float)
    op = df10["open"].to_numpy(float)
    hi = df10["high"].to_numpy(float)
    lo = df10["low"].to_numpy(float)
    p5 = df10["park5"].to_numpy(float)
    ma20 = df10["d_ma20"].to_numpy(float)
    lo3 = df10["d_lo3"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_cl = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr20 = pd.Series(tr).shift(1).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    box_hi36 = pd.Series(hi).shift(1).rolling(36).max().to_numpy(float)
    box_lo54 = pd.Series(lo).shift(1).rolling(54).min().to_numpy(float)

    body = cl - op
    long_hit = (cl > ma20) & (cl > box_hi36) & (body >= l_atr * atr20) & (body >= 0.20 * p5)
    short_hit = (cl < lo3) & (cl < box_lo54) & (-body >= s_atr * atr20) & (-body >= 0.34 * p5)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_a7_15m_asymmetric_gap_and_go(df15, l_gap=0.35, s_gap=0.55, noise_arr=None):
    """A7｜15分K 不對稱『開盤重磅事件跳空不補 Gap & Go 2.0』"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    p5 = df15["park5"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    hh = df15["hh"].to_numpy(int)
    prev_d1345 = df15["prev_d1345_cl"].to_numpy(float)
    hi3 = df15["d_hi3"].to_numpy(float)
    lo5 = df15["d_lo5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_bar_cl = np.r_[cl[0], cl[:-1]]
    gap_rest = op - prev_bar_cl
    gap_overnight = np.where(hh == 8, op - prev_d1345, 0.0)
    rng = np.maximum(hi - lo, 1.0)
    pos_in_bar = (cl - lo) / rng
    is_open_bar = (b_no == 0)

    up_gap_ok = (gap_rest >= l_gap * p5) | (gap_overnight >= (l_gap * 1.5) * p5)
    dn_gap_ok = (-gap_rest >= s_gap * p5) | (-gap_overnight >= (s_gap * 1.4) * p5)

    gap_long = is_open_bar & up_gap_ok & (cl > hi3) & (cl > op) & (pos_in_bar >= 0.78)
    gap_short = is_open_bar & dn_gap_ok & (cl < lo5) & (cl < op) & (pos_in_bar <= 0.20)
    return np.where(gap_long, 1, np.where(gap_short, -1, 0))


def summarize_asymmetric_strategy(name, trades):
    if len(trades) < 12:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    dirs = np.array([t["dir"] for t in trades], int)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 6 else _calc_pf(r6[int(len(r6) * 0.6):])
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))
    top3 = sorted(p6, reverse=True)[:3]
    top3_str = "/".join(f"{x:+.0f}" for x in top3)

    l_mask = dirs == 1
    s_mask = dirs == -1
    l_cnt, s_cnt = int(l_mask.sum()), int(s_mask.sum())
    l_pf = _calc_pf(r6[l_mask]) if l_cnt >= 5 else 0.0
    s_pf = _calc_pf(r6[s_mask]) if s_cnt >= 5 else 0.0
    split_txt = f" [多PF {l_pf}/空PF {s_pf}]" if (l_cnt > 0 and s_cnt > 0) else ""

    tag = "🏆送審五關" if (pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10) else ("🔍潛力觀察" if pf6 >= 1.12 else "❌無效")
    txt = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆(多{l_cnt}/空{s_cnt}){split_txt}｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜總 <b>{tot_p:+,}點</b>｜"
        f"最大3筆(<b>{top3_str}點</b>)｜R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點滑價 <b>{pf12}</b>)"
    )
    return txt, {
        "name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf,
        "long_ratio": l_cnt / len(trades), "l_cnt": l_cnt, "s_cnt": s_cnt, "l_pf": l_pf, "s_pf": s_pf,
    }


def run_convex_5gates_audit(name, trades, rand_pool_r6, neighbor_fn, noise_fn, rng):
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

    nb_pfs = neighbor_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    sample_sz = min(n_tr, len(rand_pool_r6))
    rand_sums = np.array([float(rng.choice(rand_pool_r6, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    risk_pct = 0.50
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
    is_cert = (passed_cnt >= 4) and g4_ok
    verdict = "🏆 通過五關認證（可納編為全天候順勢突破主力！）" if is_cert else "❌ 未過五關（可針對弱項微調）"

    return [
        f"⚖️ <b>【{name.split('｜')[0]}】五關審計：{passed_cnt}/5 關｜{verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機進場MC：{'✅' if g4_ok else '❌'} (5,000次同風控隨機進場 <b>p={p_val:.4f}</b>｜隨機基準均 {rand_pool_r6.mean():+.2f}R)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} (0.5%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ]


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261224)

    tfs, n_days = load_and_resample_tx_multi_tf(start_5y)
    df5, df10, df15, df30 = tfs[5], tfs[10], tfs[15], tfs[30]

    scale5 = np.maximum((df5["high"] - df5["low"]).to_numpy(float) * 0.08, 1.0)
    scale10 = np.maximum((df10["high"] - df10["low"]).to_numpy(float) * 0.08, 1.0)
    scale15 = np.maximum((df15["high"] - df15["low"]).to_numpy(float) * 0.08, 1.0)
    scale30 = np.maximum((df30["high"] - df30["low"]).to_numpy(float) * 0.08, 1.0)

    # 不對稱多空出場模板：
    # 多方：不設早保本防洗盤 (+1.5R~+1.8R 才移保本)，寬吊燈跨日夜長抱 15h~36h 吃千點主升段
    # 空方：急跌快打 (+1.0R~+1.1R 即推保本)，緊吊燈或 3.0R~3.8R 止盈，持倉僅 3h~8h 嚴防 V 轉反噬
    L_WIDE_15M  = {"sl_m": 0.50, "be_r": 1.6, "tr_trig_r": 2.2, "tr_back_r": 1.25, "tp_r": None, "hold_bars": 64}
    S_FAST_15M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.80, "tp_r": 3.5,  "hold_bars": 18}

    L_SWING_30M = {"sl_m": 0.55, "be_r": 1.8, "tr_trig_r": 2.3, "tr_back_r": 1.30, "tp_r": None, "hold_bars": 72}
    S_FAST_30M  = {"sl_m": 0.45, "be_r": 1.1, "tr_trig_r": 1.7, "tr_back_r": 0.85, "tp_r": 3.2,  "hold_bars": 16}

    S_CRASH_5M  = {"sl_m": 0.42, "be_r": 1.0, "tr_trig_r": 1.6, "tr_back_r": 0.80, "tp_r": 3.8,  "hold_bars": 36}

    L_STEP_10M  = {"sl_m": 0.50, "be_r": 1.5, "tr_trig_r": 2.2, "tr_back_r": 1.10, "tp_r": 5.0,  "hold_bars": 90}
    S_STEP_10M  = {"sl_m": 0.45, "be_r": 1.0, "tr_trig_r": 1.6, "tr_back_r": 0.75, "tp_r": 3.0,  "hold_bars": 30}

    def _scale_cfg(cfg, mult):
        c = dict(cfg)
        c["sl_m"] = round(cfg["sl_m"] * mult, 4)
        return c

    specs = [
        {
            "name": "A1｜15分K不對稱『衝擊波肯特納突破』(多2.6σ抱16h無上限 / 空3.6σ破3日底快打4.5h)",
            "df": df15, "l_cfg": L_WIDE_15M, "s_cfg": S_FAST_15M,
            "sig_fn": lambda: gen_a1_15m_asymmetric_keltner(df15, 2.6, 3.6),
            "nb_sigs": lambda: [(gen_a1_15m_asymmetric_keltner(df15, lk, sk), sm) for lk, sk in [(2.25, 3.15), (2.95, 4.05)] for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a1_15m_asymmetric_keltner(df15, 2.6, 3.6, rng.normal(0, 1, len(df15)) * scale15),
        },
        {
            "name": "A2｜30分K不對稱『10h壓縮甦醒突破』(多站月線抱36h無上限 / 空月線下重挫快打8h)",
            "df": df30, "l_cfg": L_SWING_30M, "s_cfg": S_FAST_30M,
            "sig_fn": lambda: gen_a2_30m_asymmetric_squeeze(df30, 0.78, 0.72),
            "nb_sigs": lambda: [(gen_a2_30m_asymmetric_squeeze(df30, lc, sc), sm) for lc, sc in [(0.68, 0.62), (0.88, 0.82)] for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a2_30m_asymmetric_squeeze(df30, 0.78, 0.72, rng.normal(0, 1, len(df30)) * scale30),
        },
        {
            "name": "A3｜15分K不對稱『深V軋空 vs 高檔倒V閃崩』(多急跌V轉抱16h / 空誘多破2日底快打4.5h)",
            "df": df15, "l_cfg": L_WIDE_15M, "s_cfg": S_FAST_15M,
            "sig_fn": lambda: gen_a3_15m_asymmetric_deep_v(df15, 0.45, 0.35),
            "nb_sigs": lambda: [(gen_a3_15m_asymmetric_deep_v(df15, ld, sp_), sm) for ld, sp_ in [(0.38, 0.30), (0.52, 0.40)] for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a3_15m_asymmetric_deep_v(df15, 0.45, 0.35, rng.normal(0, 1, len(df15)) * scale15),
        },
        {
            "name": "A4｜5分K純空『真・黑天鵝瀑布閃崩避險空2.0』(15分暴殺≥0.52P5破2日底・3.8R快打3h)",
            "df": df5, "l_cfg": S_CRASH_5M, "s_cfg": S_CRASH_5M,
            "sig_fn": lambda: gen_a4_5m_true_black_swan_short(df5, 0.52),
            "nb_sigs": lambda: [(gen_a4_5m_true_black_swan_short(df5, cp), sm) for cp in (0.44, 0.60) for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a4_5m_true_black_swan_short(df5, 0.52, rng.normal(0, 1, len(df5)) * scale5),
        },
        {
            "name": "A5｜15分K純多『5日箱頂突破＋長紅白天鵝引擎』(未過熱起漲・不早保本抱24h吃千點段)",
            "df": df15, "l_cfg": {**L_WIDE_15M, "hold_bars": 96}, "s_cfg": S_FAST_15M,
            "sig_fn": lambda: gen_a5_15m_white_swan_5d_breakout_long(df15, 1.9, 4.5),
            "nb_sigs": lambda: [(gen_a5_15m_white_swan_5d_breakout_long(df15, am, 4.5), sm) for am in (1.62, 2.18) for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a5_15m_white_swan_5d_breakout_long(df15, 1.9, 4.5, rng.normal(0, 1, len(df15)) * scale15),
        },
        {
            "name": "A6｜10分K不對稱『動能突破＋多5R/空3R差異化大停利』(多抱15h目標5R / 空破3日底抱5h目標3R)",
            "df": df10, "l_cfg": L_STEP_10M, "s_cfg": S_STEP_10M,
            "sig_fn": lambda: gen_a6_10m_asymmetric_step_targets(df10, 2.3, 3.0),
            "nb_sigs": lambda: [(gen_a6_10m_asymmetric_step_targets(df10, la, sa), sm) for la, sa in [(1.95, 2.55), (2.65, 3.45)] for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a6_10m_asymmetric_step_targets(df10, 2.3, 3.0, rng.normal(0, 1, len(df10)) * scale10),
        },
        {
            "name": "A7｜15分K不對稱『開盤重磅跳空不補 Gap & Go 2.0』(多破3日高抱16h / 空恐慌破5日低快打4.5h)",
            "df": df15, "l_cfg": L_WIDE_15M, "s_cfg": S_FAST_15M,
            "sig_fn": lambda: gen_a7_15m_asymmetric_gap_and_go(df15, 0.35, 0.55),
            "nb_sigs": lambda: [(gen_a7_15m_asymmetric_gap_and_go(df15, lg, sg), sm) for lg, sg in [(0.30, 0.47), (0.40, 0.63)] for sm in (0.85, 1.15)],
            "noise_sig": lambda: gen_a7_15m_asymmetric_gap_and_go(df15, 0.35, 0.55, rng.normal(0, 1, len(df15)) * scale15),
        },
    ]

    sec_overview = [
        f"⚡ <b>【台指不對稱多空標準：全天候順勢突破 ＆ 黑/白天鵝引擎 5年實測】</b>（{today_str}）",
        f"📦 樣本：{n_days} 交易日夜全盤｜多空徹底分治：多單不早移保本跨日夜抱 15~36h 吃千點主升段；空單門檻加嚴 1.5 倍＋破多日底才出手，3~8h 快打鎖利防 V 轉",
        "━━━━━━━━━━━━━━━━━━",
    ]

    qualified = []
    best_fallback = None

    for sp in specs:
        base_sig = sp["sig_fn"]()
        trs, eval_fn = simulate_asymmetric_convex_trades(sp["df"], base_sig, sp["l_cfg"], sp["s_cfg"])
        txt, info = summarize_asymmetric_strategy(sp["name"], trs)
        sec_overview.append(txt)
        if info is None:
            continue

        def _make_nb_fn(sp_item, side_filter=0):
            def _fn():
                pfs = []
                for nb_s, sl_mult_scale in sp_item["nb_sigs"]():
                    use_s = np.where(nb_s == side_filter, side_filter, 0) if side_filter != 0 else nb_s
                    nb_trs, _ = simulate_asymmetric_convex_trades(
                        sp_item["df"], use_s,
                        _scale_cfg(sp_item["l_cfg"], sl_mult_scale),
                        _scale_cfg(sp_item["s_cfg"], sl_mult_scale),
                    )
                    pfs.append(_calc_pf([t["r6"] for t in nb_trs]))
                return pfs
            return _fn

        def _make_noise_fn(sp_item, side_filter=0):
            def _fn():
                pfs = []
                for _ in range(40):
                    ns = sp_item["noise_sig"]()
                    use_s = np.where(ns == side_filter, side_filter, 0) if side_filter != 0 else ns
                    n_trs, _ = simulate_asymmetric_convex_trades(sp_item["df"], use_s, sp_item["l_cfg"], sp_item["s_cfg"])
                    pfs.append(_calc_pf([t["r6"] for t in n_trs]))
                return pfs
            return _fn

        bundle = (info, sp, trs, eval_fn, _make_nb_fn(sp, 0), _make_noise_fn(sp, 0))
        if info["pf6"] >= 1.25 and info["oos_pf"] >= 1.15 and info["pf12"] >= 1.10 and info["n"] >= 18:
            qualified.append(bundle)
        else:
            # 若雙向合併被其中一邊拖累，但『獨立多方腿』或『獨立空方腿』單邊極強 (PF >= 1.35 & >= 18筆)，自動拆出強勢單邊送審五關
            for s_code, s_label, s_cnt, s_pf in [(1, "純多腿", info["l_cnt"], info["l_pf"]), (-1, "純空腿", info["s_cnt"], info["s_pf"])]:
                if info["l_cnt"] > 0 and info["s_cnt"] > 0 and s_cnt >= 18 and s_pf >= 1.35:
                    sub_sig = np.where(base_sig == s_code, s_code, 0)
                    sub_trs, sub_eval = simulate_asymmetric_convex_trades(sp["df"], sub_sig, sp["l_cfg"], sp["s_cfg"])
                    sub_name = f"{sp['name'].split('｜')[0]}-{s_label}｜(自動拆解強勢單邊)"
                    _, sub_info = summarize_asymmetric_strategy(sub_name, sub_trs)
                    if sub_info and sub_info["pf6"] >= 1.25 and sub_info["oos_pf"] >= 1.15 and sub_info["pf12"] >= 1.10:
                        qualified.append((sub_info, sp, sub_trs, sub_eval, _make_nb_fn(sp, s_code), _make_noise_fn(sp, s_code)))

        if best_fallback is None or info["pf6"] > best_fallback[0]["pf6"]:
            best_fallback = bundle

    sec_audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【不對稱順勢引擎：自營商五關 ＋ 5,000次同風控隨機進場蒙地卡羅審計】</b>"]
    targets = qualified if qualified else ([best_fallback] if (best_fallback and best_fallback[0]["pf6"] >= 1.15) else [])

    if not targets:
        sec_audits.append("ℹ️ 本批無策略跨過五關送審門檻（R-PF ≥ 1.15）。")
    else:
        for info, sp, trs, eval_fn, nb_fn, noise_fn in targets:
            rand_pool = build_asymmetric_random_pool(sp["df"], eval_fn, info["long_ratio"], rng, pool_size=4000)
            sec_audits.extend(run_convex_5gates_audit(info["name"], trs, rand_pool, nb_fn, noise_fn, rng))

    send_chunked_telegram([sec_overview, sec_audits])


if __name__ == "__main__":
    main()
