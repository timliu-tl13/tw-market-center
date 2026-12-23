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
            send_telegram_text(out, label=f"台指全天候順勢突發事件實測({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"台指全天候順勢突發事件實測({part})")


# ==============================================================================
# 極速純 NumPy datetime64[D] 重取樣引擎（跨 pandas 1.x / 2.x / 3.0 零精度差異）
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

    # 1. 計算每日日盤 (08:45~13:45) 無偷看 Parkinson5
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

    # 校驗 1m 夜盤時間戳歸屬
    op15 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = day_ohlc[["date", "d_cl"]].merge(op15, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    # 使用純 NumPy datetime64[D] 計算自 1970-01-01 起之整數分鐘（徹底避開 pandas 3.0 datetime64[us] 單位陷阱）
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

    # 嚴格零偷看對齊 Parkinson5 與前一日 13:45 日盤收盤價：每個交易日 k 的日盤在當日 13:45 才確立
    td_close_ts = td_dates_arr.astype("datetime64[D]").astype(np.int64) * 1440 + (13 * 60 + 45)
    known_idx = np.clip(np.searchsorted(td_close_ts, ts_min, side="right") - 1, 0, len(td_close_ts) - 1)
    p5_1m = p5_vals_arr[known_idx]
    prev_day1345_cl_1m = cl_d[known_idx]

    # 依休市間隔 (>=60分鐘) 自動切分每個獨立日盤與夜盤 session_id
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
            "prev_d1345_cl": prev_day1345_cl_1m[starts],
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
# 通用極速『平時保本控損、大行情無上限/大目標咬住』凸性順勢模擬核心
# ==============================================================================
def simulate_convex_trades(
    df_tf,
    sig_dir,          # +1 做多, -1 放空, 0 無訊號 (K棒 i 收盤確認，嚴格於 i+1 開盤進場)
    sl_p5_mult=0.45,
    be_trig_r=1.0,    # 浮盈達 +1.0R 立即推保本 (+0.08R)，平時假突破小賺小虧
    trail_trig_r=1.8, # 浮盈達 +1.8R 啟動寬吊燈追蹤，咬住 1,000~2,500 點單邊大行情
    trail_back_r=1.10,
    tp_r=None,        # None = 無上限讓利潤奔跑；亦可指定 4.0R~4.5R 大點數停利
    max_hold_bars=36,
):
    n = len(df_tf)
    ops = df_tf["open"].to_numpy(float)
    his = df_tf["high"].to_numpy(float)
    los = df_tf["low"].to_numpy(float)
    cls = df_tf["close"].to_numpy(float)
    p5s = df_tf["park5"].to_numpy(float)
    dates = df_tf["date"].to_numpy(str)
    sig = np.asarray(sig_dir, dtype=int)

    def _eval_one_trade(en_i, d_sign, sl_pts):
        en_p = ops[en_i]
        if en_p <= 0:
            return None
        cur_sl = sl_pts
        best_pnl = 0.0
        tp_pts = (sl_pts * tp_r) if (tp_r is not None) else 1e9
        end_i = min(en_i + max_hold_bars - 1, n - 1)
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
            if be_trig_r is not None and best_pnl >= be_trig_r * sl_pts:
                cur_sl = min(cur_sl, -0.08 * sl_pts)
            if trail_trig_r is not None and best_pnl >= trail_trig_r * sl_pts:
                cur_sl = min(cur_sl, -(best_pnl - trail_back_r * sl_pts))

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
            "max_fav_pts": round(best_pnl, 0),
            "net6": net6,
            "net12": net12,
            "r6": net6 / sl_pts,
            "r12": net12 / sl_pts,
        }

    trades = []
    next_free = 60
    for i in range(60, n - 1):
        if i < next_free or sig[i] == 0:
            continue
        sl_pts = float(np.clip(p5s[i] * sl_p5_mult, 70.0, 900.0))
        tr = _eval_one_trade(i + 1, int(sig[i]), sl_pts)
        if tr is not None:
            trades.append(tr)
            next_free = int(tr["exit_i"])

    return trades, _eval_one_trade


def build_random_baseline_pool(df_tf, eval_fn, sl_p5_mult, long_ratio, rng, pool_size=4000):
    n = len(df_tf)
    p5s = df_tf["park5"].to_numpy(float)
    cand_indices = rng.integers(61, n - 2, size=pool_size)
    cand_dirs = np.where(rng.random(size=pool_size) < long_ratio, 1, -1)
    pool_r6 = []
    for en_i, d_s in zip(cand_indices, cand_dirs):
        sl_pts = float(np.clip(p5s[en_i - 1] * sl_p5_mult, 70.0, 900.0))
        tr = eval_fn(int(en_i), int(d_s), sl_pts)
        if tr is not None:
            pool_r6.append(tr["r6"])
    return np.array(pool_r6, dtype=float)


# ==============================================================================
# 6 大多週期 (5m / 10m / 15m / 30m) 突發事件 & 結構扭轉順勢突破訊號生成器
# ==============================================================================
def gen_signals_t1_15m_shock_keltner(df15, k_mult=2.4, body_mult=1.5, noise_arr=None):
    """T1｜15分K 全天候『黑/白天鵝衝擊波』肯特納突破 (雙向多空・無視原日線偏見即時順勢轉向)"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    p5 = df15["park5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_cl = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr20 = pd.Series(tr).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    ema20 = pd.Series(cl).ewm(span=20, adjust=False).mean().shift(1).bfill().to_numpy(float)
    prev_atr = np.r_[atr20[0], atr20[:-1]]

    body = cl - op
    long_hit = (cl > ema20 + k_mult * prev_atr) & (body >= body_mult * prev_atr) & ((cl - prev_cl) >= 0.20 * p5)
    short_hit = (cl < ema20 - k_mult * prev_atr) & (-body >= body_mult * prev_atr) & ((prev_cl - cl) >= 0.20 * p5)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_signals_t2_15m_deep_v_reversal(df15, dip_p5=0.35, rev_p5=0.15, noise_arr=None):
    """T2｜15分K『深V絕地大反轉』軋空/殺多引擎 (專抓夜盤先跌百點突發利多暴拉千點 / 日盤先漲突發黑天鵝暴殺)"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    s_id = df15["sess_id"].to_numpy(int)
    s_op = df15["sess_open"].to_numpy(float)
    s_plo = df15["sess_prev_lo"].to_numpy(float)
    s_phi = df15["sess_prev_hi"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    p5 = df15["park5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    raw_long = (b_no >= 2) & ((s_op - s_plo) >= dip_p5 * p5) & (cl >= s_op + rev_p5 * p5) & (cl > op)
    raw_short = (b_no >= 2) & ((s_phi - s_op) >= dip_p5 * p5) & (cl <= s_op - rev_p5 * p5) & (cl < op)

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


def gen_signals_t3_30m_squeeze_donchian(df30, box_bars=16, comp_p5=0.95, noise_arr=None):
    """T3｜30分K『沉睡巨獸甦醒 (8小時橫盤壓縮突破)』跨日夜波段順勢"""
    cl = df30["close"].to_numpy(float)
    op = df30["open"].to_numpy(float)
    hi = df30["high"].to_numpy(float)
    lo = df30["low"].to_numpy(float)
    p5 = df30["park5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    box_hi = pd.Series(hi).shift(1).rolling(box_bars).max().to_numpy(float)
    box_lo = pd.Series(lo).shift(1).rolling(box_bars).min().to_numpy(float)
    box_rng = box_hi - box_lo
    is_compressed = (box_rng > 25.0) & (box_rng <= comp_p5 * p5)

    long_hit = is_compressed & (cl > box_hi + 0.06 * p5) & (cl > op)
    short_hit = is_compressed & (cl < box_lo - 0.06 * p5) & (cl < op)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_signals_t4_5m_black_swan_crash_short(df5, drop_3b_p5=0.40, noise_arr=None):
    """T4｜5分K『高溫多頭黑天鵝閃電避險空』(專抓多頭盤突發戰爭/利空直線急殺)"""
    cl = df5["close"].to_numpy(float)
    op = df5["open"].to_numpy(float)
    lo = df5["low"].to_numpy(float)
    p5 = df5["park5"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    cl_lag3 = pd.Series(cl).shift(3).bfill().to_numpy(float)
    ema60 = pd.Series(cl).ewm(span=60, adjust=False).mean().shift(3).bfill().to_numpy(float)
    lo_36 = pd.Series(lo).shift(1).rolling(36).min().bfill().to_numpy(float)

    was_elevated = cl_lag3 >= (ema60 - 0.25 * p5)
    crash_short = was_elevated & ((cl_lag3 - cl) >= drop_3b_p5 * p5) & (cl < lo_36) & (cl < op)
    return np.where(crash_short, -1, 0)


def gen_signals_t5_10m_momentum_step_4r(df10, box_bars=18, atr_mult=1.8, noise_arr=None):
    """T5｜10分K『動能階梯鎖利 ＋ 4R 大點數停利』全時段順勢突破"""
    cl = df10["close"].to_numpy(float)
    op = df10["open"].to_numpy(float)
    hi = df10["high"].to_numpy(float)
    lo = df10["low"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_cl = np.r_[cl[0], cl[:-1]]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_cl), np.abs(lo - prev_cl)))
    atr20 = pd.Series(tr).shift(1).rolling(20, min_periods=10).mean().bfill().to_numpy(float)
    box_hi = pd.Series(hi).shift(1).rolling(box_bars).max().to_numpy(float)
    box_lo = pd.Series(lo).shift(1).rolling(box_bars).min().to_numpy(float)

    body = cl - op
    long_hit = (cl > box_hi) & (body >= atr_mult * atr20)
    short_hit = (cl < box_lo) & (-body >= atr_mult * atr20)
    return np.where(long_hit, 1, np.where(short_hit, -1, 0))


def gen_signals_t6_15m_runaway_gap_and_go(df15, gap_p5=0.25, noise_arr=None):
    """T6｜15分K『開盤重大突發事件跳空不補 (Runaway Gap & Go)』順勢追擊"""
    cl = df15["close"].to_numpy(float)
    op = df15["open"].to_numpy(float)
    hi = df15["high"].to_numpy(float)
    lo = df15["low"].to_numpy(float)
    p5 = df15["park5"].to_numpy(float)
    b_no = df15["sess_bar_no"].to_numpy(int)
    hh = df15["hh"].to_numpy(int)
    prev_d1345 = df15["prev_d1345_cl"].to_numpy(float)
    if noise_arr is not None:
        cl = cl + noise_arr

    prev_bar_cl = np.r_[cl[0], cl[:-1]]
    gap_rest = op - prev_bar_cl
    gap_overnight = np.where(hh == 8, op - prev_d1345, 0.0)
    rng = np.maximum(hi - lo, 1.0)
    pos_in_bar = (cl - lo) / rng

    is_open_bar = (b_no == 0)
    big_up_gap = (gap_rest >= gap_p5 * p5) | (gap_overnight >= (gap_p5 * 1.6) * p5)
    big_dn_gap = (-gap_rest >= gap_p5 * p5) | (-gap_overnight >= (gap_p5 * 1.6) * p5)

    gap_long = is_open_bar & big_up_gap & (cl > op) & (pos_in_bar >= 0.72)
    gap_short = is_open_bar & big_dn_gap & (cl < op) & (pos_in_bar <= 0.28)
    return np.where(gap_long, 1, np.where(gap_short, -1, 0))


def summarize_convex_strategy(name, trades):
    if len(trades) < 15:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    dirs = np.array([t["dir"] for t in trades], int)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 8 else _calc_pf(r6[int(len(r6) * 0.6):])
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))
    top3 = sorted(p6, reverse=True)[:3]
    top3_str = "/".join(f"{x:+.0f}" for x in top3)
    long_cnt = int((dirs == 1).sum())
    short_cnt = int((dirs == -1).sum())

    tag = "🏆送審五關" if (pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10) else ("🔍潛力觀察" if pf6 >= 1.12 else "❌無效")
    txt = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆(多{long_cnt}/空{short_cnt})｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜總 <b>{tot_p:+,}點</b>｜"
        f"最大3筆(<b>{top3_str}點</b>)｜R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點滑價 <b>{pf12}</b>)"
    )
    return txt, {"name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf, "long_ratio": long_cnt / len(trades)}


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
    verdict = "🏆 通過五關認證（可納編為全天候黑/白天鵝順勢主力！）" if is_cert else "❌ 未過五關（可針對弱項微調）"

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

    specs = [
        {
            "name": "T1｜15分K全天候『黑/白天鵝衝擊波』肯特納突破(雙向・保本+無上限抱9h)",
            "df": df15, "sl_m": 0.45,
            "run": lambda: simulate_convex_trades(df15, gen_signals_t1_15m_shock_keltner(df15, 2.4, 1.5), 0.45, 1.0, 1.8, 1.10, None, 36),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t1_15m_shock_keltner(df15, km, 1.5), sm, 1.0, 1.8, 1.10, None, 36)[0]])
                for km in (2.05, 2.75) for sm in (0.38, 0.52)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t1_15m_shock_keltner(df15, 2.4, 1.5, rng.normal(0, 1, len(df15)) * scale15), 0.45, 1.0, 1.8, 1.10, None, 36)[0]])
                for _ in range(40)
            ],
        },
        {
            "name": "T2｜15分K『深V絕地大反轉』軋空/殺多引擎(先跌轉暴漲/先漲轉暴殺・抱12h)",
            "df": df15, "sl_m": 0.45,
            "run": lambda: simulate_convex_trades(df15, gen_signals_t2_15m_deep_v_reversal(df15, 0.35, 0.15), 0.45, 1.0, 1.8, 1.15, None, 48),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t2_15m_deep_v_reversal(df15, dp, 0.15), sm, 1.0, 1.8, 1.15, None, 48)[0]])
                for dp in (0.30, 0.40) for sm in (0.38, 0.52)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t2_15m_deep_v_reversal(df15, 0.35, 0.15, rng.normal(0, 1, len(df15)) * scale15), 0.45, 1.0, 1.8, 1.15, None, 48)[0]])
                for _ in range(40)
            ],
        },
        {
            "name": "T3｜30分K『沉睡巨獸甦醒(8h橫盤壓縮突破)』跨日夜波段(雙向・無上限抱36h)",
            "df": df30, "sl_m": 0.55,
            "run": lambda: simulate_convex_trades(df30, gen_signals_t3_30m_squeeze_donchian(df30, 16, 0.95), 0.55, 1.0, 2.0, 1.25, None, 72),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df30, gen_signals_t3_30m_squeeze_donchian(df30, 16, cp), sm, 1.0, 2.0, 1.25, None, 72)[0]])
                for cp in (0.81, 1.09) for sm in (0.47, 0.63)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df30, gen_signals_t3_30m_squeeze_donchian(df30, 16, 0.95, rng.normal(0, 1, len(df30)) * scale30), 0.55, 1.0, 2.0, 1.25, None, 72)[0]])
                for _ in range(40)
            ],
        },
        {
            "name": "T4｜5分K『高溫多頭黑天鵝閃電避險空』(15分直線急殺破3h底・抱4h)",
            "df": df5, "sl_m": 0.40,
            "run": lambda: simulate_convex_trades(df5, gen_signals_t4_5m_black_swan_crash_short(df5, 0.40), 0.40, 0.9, 1.6, 0.90, 4.5, 48),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df5, gen_signals_t4_5m_black_swan_crash_short(df5, dp), sm, 0.9, 1.6, 0.90, 4.5, 48)[0]])
                for dp in (0.34, 0.46) for sm in (0.34, 0.46)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df5, gen_signals_t4_5m_black_swan_crash_short(df5, 0.40, rng.normal(0, 1, len(df5)) * scale5), 0.40, 0.9, 1.6, 0.90, 4.5, 48)[0]])
                for _ in range(40)
            ],
        },
        {
            "name": "T5｜10分K『動能階梯保本＋4R大點數停利』全時段突破(雙向・抱9h)",
            "df": df10, "sl_m": 0.45,
            "run": lambda: simulate_convex_trades(df10, gen_signals_t5_10m_momentum_step_4r(df10, 18, 1.8), 0.45, 0.9, 1.8, 0.90, 4.0, 54),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df10, gen_signals_t5_10m_momentum_step_4r(df10, 18, am), sm, 0.9, 1.8, 0.90, 4.0, 54)[0]])
                for am in (1.55, 2.05) for sm in (0.38, 0.52)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df10, gen_signals_t5_10m_momentum_step_4r(df10, 18, 1.8, rng.normal(0, 1, len(df10)) * scale10), 0.45, 0.9, 1.8, 0.90, 4.0, 54)[0]])
                for _ in range(40)
            ],
        },
        {
            "name": "T6｜15分K『開盤重大事件跳空不補(Gap & Go)』失控噴出追擊(雙向・抱9h)",
            "df": df15, "sl_m": 0.45,
            "run": lambda: simulate_convex_trades(df15, gen_signals_t6_15m_runaway_gap_and_go(df15, 0.25), 0.45, 1.0, 1.8, 1.15, None, 36),
            "nb": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t6_15m_runaway_gap_and_go(df15, gp), sm, 1.0, 1.8, 1.15, None, 36)[0]])
                for gp in (0.21, 0.29) for sm in (0.38, 0.52)
            ],
            "noise": lambda: [
                _calc_pf([t["r6"] for t in simulate_convex_trades(df15, gen_signals_t6_15m_runaway_gap_and_go(df15, 0.25, rng.normal(0, 1, len(df15)) * scale15), 0.45, 1.0, 1.8, 1.15, None, 36)[0]])
                for _ in range(40)
            ],
        },
    ]

    sec_overview = [
        f"🌪️ <b>【全天候黑/白天鵝 ＆ 結構大反轉順勢突破引擎（5m/10m/15m/30m）5年實測】</b>（{today_str}）",
        f"📦 樣本：{n_days} 個交易日夜全盤（5m:{len(df5):,} / 10m:{len(df10):,} / 15m:{len(df15):,} / 30m:{len(df30):,} 根）",
        "💡 平時達 +1R 即推保本控損（小賺小虧），突發千點大行情靠寬吊燈無上限/4R咬住",
        "━━━━━━━━━━━━━━━━━━",
    ]

    qualified = []
    best_fallback = None

    for sp in specs:
        trs, eval_fn = sp["run"]()
        txt, info = summarize_convex_strategy(sp["name"], trs)
        sec_overview.append(txt)
        if info is None:
            continue
        bundle = (info, sp, trs, eval_fn)
        if info["pf6"] >= 1.25 and info["oos_pf"] >= 1.15 and info["pf12"] >= 1.10 and info["n"] >= 20:
            qualified.append(bundle)
        if best_fallback is None or info["pf6"] > best_fallback[0]["pf6"]:
            best_fallback = bundle

    sec_audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【自營商五關 ＋ 5,000次同風控隨機進場蒙地卡羅審計】</b>"]
    targets = qualified if qualified else ([best_fallback] if (best_fallback and best_fallback[0]["pf6"] >= 1.15) else [])

    if not targets:
        sec_audits.append("ℹ️ 本批無策略跨過五關送審門檻（R-PF ≥ 1.15）。")
    else:
        for info, sp, trs, eval_fn in targets:
            rand_pool = build_random_baseline_pool(sp["df"], eval_fn, sp["sl_m"], info["long_ratio"], rng, pool_size=4000)
            sec_audits.extend(run_convex_5gates_audit(sp["name"], trs, rand_pool, sp["nb"], sp["noise"], rng))

    send_chunked_telegram([sec_overview, sec_audits])


if __name__ == "__main__":
    main()
