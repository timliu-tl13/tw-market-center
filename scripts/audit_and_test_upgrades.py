import os
import sys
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
)
try:
    from quant_upgrades import calc_parkinson_range_pts
except Exception:
    calc_parkinson_range_pts = None

TXO_CACHE_PATH = "data/txo_features_5y.parquet"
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
            send_telegram_text(out, label=f"台指8大突破回測與五關審計({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"台指8大突破回測與五關審計({part})")


def get_us_open_tw_hm(date_str):
    dt_d = datetime.strptime(date_str, "%Y-%m-%d")
    ny_open = datetime(dt_d.year, dt_d.month, dt_d.day, 9, 30, tzinfo=NY_TZ)
    tw_open = ny_open.astimezone(TW_TZ)
    return tw_open.hour, tw_open.minute


def _hm_to_night_min(t5_str):
    hh = int(t5_str[:2])
    mm = int(t5_str[3:5])
    return (hh - 15) * 60 + mm if hh >= 15 else (hh + 9) * 60 + mm


def _hm_to_day_min(t5_str):
    hh = int(t5_str[:2])
    mm = int(t5_str[3:5])
    return (hh * 60 + mm) - (8 * 60 + 45)


def build_tx_master_panel(start_5y, today_str):
    """整合 1m 日夜盤路徑、日線波動壓縮指標、三大法人買賣超與 TXO 選擇權指標（嚴格零偷看）"""
    if not os.path.exists(TX_1M_CACHE_PATH):
        raise FileNotFoundError(f"找不到 {TX_1M_CACHE_PATH}")

    m1 = pd.read_parquet(TX_1M_CACHE_PATH)
    m1["date"] = m1["date"].astype(str).str.slice(0, 10)
    m1["t5"] = m1["time"].astype(str).str.slice(0, 5)
    for c in ("open", "max", "min", "close"):
        m1[c] = pd.to_numeric(m1[c], errors="coerce")
    m1 = m1[(m1["close"] > 0) & (m1["date"] >= start_5y)].sort_values(["date", "t5"]).reset_index(drop=True)

    day_bars = m1[(m1["t5"] >= "08:45") & (m1["t5"] <= "13:45")].copy()
    panel = day_bars.groupby("date", as_index=False).agg(
        d_op=("open", "first"), d_hi=("max", "max"), d_lo=("min", "min"), d_cl=("close", "last"), cnt=("close", "count")
    )
    panel = panel[panel["cnt"] >= 60].sort_values("date").reset_index(drop=True)

    # 13:25 尾盤確認價與 13:26 進場開盤價（供 B2 尾盤創高跨夜突破使用）
    p1325 = day_bars[day_bars["t5"] <= "13:25"].groupby("date", as_index=False).agg(
        hi_1325=("max", "max"), lo_1325=("min", "min"), cl_1325=("close", "last")
    )
    open1326 = day_bars[(day_bars["t5"] >= "13:26") & (day_bars["t5"] <= "13:35")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op_1326"})
    panel = panel.merge(p1325, on="date", how="left").merge(open1326, on="date", how="left")

    # 校驗夜盤時間戳歸屬並建立日/夜 1m 字典與跨夜 OHLC
    op1500 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = panel[["date", "d_cl"]].merge(op1500, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    td_list = panel["date"].tolist()
    day_sessions = {}
    for d_cur, ddf in day_bars.groupby("date", sort=False):
        if len(ddf) >= 60:
            sub = ddf[["t5", "open", "max", "min", "close"]].reset_index(drop=True)
            sub["dmin"] = [_hm_to_day_min(t) for t in sub["t5"].to_numpy(str)]
            day_sessions[str(d_cur)] = sub

    aft_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:00"].groupby("date", sort=False)}
    morn_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] <= "05:00"].groupby("date", sort=False)}
    all_1m_dates = sorted(m1["date"].unique().tolist())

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
                night_sessions[d_cur] = ndf
                overnight_before[d_nxt] = (
                    float(ndf["open"].iloc[0]),
                    float(ndf["max"].max()),
                    float(ndf["min"].min()),
                    float(ndf["close"].iloc[-1]),
                )

    # 無偷看 Parkinson5 與壓縮/突破特徵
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

    panel["d_rng"] = panel["d_hi"] - panel["d_lo"]
    panel["is_nr4"] = panel["d_rng"] <= panel["d_rng"].rolling(4).min()
    panel["comp_ratio"] = panel["d_rng"] / panel["park5"].replace(0, np.nan)

    panel["ma20"] = panel["d_cl"].rolling(20).mean()
    panel["ma60"] = panel["d_cl"].rolling(60).mean()
    panel["ma60_slope"] = panel["ma60"] - panel["ma60"].shift(5)
    panel["std20"] = panel["d_cl"].rolling(20).std()
    panel["bb_width"] = (2.0 * panel["std20"]) / panel["ma20"].replace(0, np.nan)
    panel["bb_w_pct60"] = panel["bb_width"].rolling(60, min_periods=30).apply(
        lambda x: float((x <= x.iloc[-1]).mean()), raw=False
    )

    for win in (5, 10, 20):
        panel[f"prev_{win}d_hi"] = panel["d_hi"].shift(1).rolling(win).max()
        panel[f"prev_{win}d_lo"] = panel["d_lo"].shift(1).rolling(win).min()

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

    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)[["date", "txo_pc_bias20", "txo_vix_chg"]].drop_duplicates("date")
        panel = panel.merge(txo, on="date", how="left")
    panel["txo_pc_bias20"] = pd.to_numeric(panel.get("txo_pc_bias20", 0.0), errors="coerce").fillna(0.0)
    panel["txo_vix_chg"] = pd.to_numeric(panel.get("txo_vix_chg", 0.0), errors="coerce").fillna(0.0)

    return panel, day_sessions, night_sessions, overnight_before


# ==============================================================================
# 模擬引擎 A：1m 日內 / 美股夜盤『波動壓縮蓄勢 ＋ 取消窄停利蓋頭』趨勢突破
# ==============================================================================
def sim_intraday_uncapped_breakout(
    panel,
    day_sessions,
    night_sessions,
    mode,
    sl_mult=0.55,
    buf_ratio=0.10,
    comp_thr=0.80,
):
    pool_by_idx = [None] * len(panel)
    hit_indices = []

    for i in range(20, len(panel) - 1):
        row = panel.iloc[i]
        prev_row = panel.iloc[i - 1]
        d_str = str(row["date"])

        if mode == "B1_day_comp_orb":
            sdf = day_sessions.get(d_str)
            if sdf is None:
                continue
            p5 = float(prev_row["park5"])
            sl_pts = float(np.clip(p5 * sl_mult, 70.0, 450.0))
            mins = sdf["dmin"].to_numpy(int)
            ops, his, los, cls = sdf["open"].to_numpy(float), sdf["max"].to_numpy(float), sdf["min"].to_numpy(float), sdf["close"].to_numpy(float)

            ib_m = (mins >= 0) & (mins < 45)  # 08:45 ~ 09:30
            if ib_m.sum() < 15:
                continue
            ib_hi, ib_lo = float(his[ib_m].max()), float(los[ib_m].min())
            ib_rng = ib_hi - ib_lo
            if ib_rng < 30.0 or ib_rng > p5 * 0.90:
                continue
            trig_p = ib_hi + buf_ratio * ib_rng

            en_k, en_p = None, None
            for k in range(len(mins)):
                if mins[k] < 45:
                    continue
                if mins[k] > 135:  # 11:00 截止進場
                    break
                if his[k] >= trig_p:
                    en_k = k
                    en_p = max(float(ops[k]), trig_p)
                    break
            if en_k is None:
                continue

            peak_p = en_p
            raw_pnl = None
            last_cl = en_p
            for k in range(en_k, len(mins)):
                if mins[k] > 285:
                    break
                last_cl = float(cls[k])
                cur_stop = en_p - sl_pts
                if (peak_p - en_p) >= sl_pts * 1.2:
                    cur_stop = max(cur_stop, peak_p - 0.90 * sl_pts)
                if k > en_k and float(ops[k]) <= cur_stop:
                    raw_pnl = float(ops[k]) - en_p
                    break
                if float(los[k]) <= cur_stop:
                    raw_pnl = cur_stop - en_p
                    break
                if float(his[k]) > peak_p:
                    peak_p = float(his[k])
            if raw_pnl is None:
                raw_pnl = last_cl - en_p

            tr_obj = {"date": d_str, "sl_pts": sl_pts, "net6": raw_pnl - 6.0, "net12": raw_pnl - 12.0, "r6": (raw_pnl - 6.0) / sl_pts, "r12": (raw_pnl - 12.0) / sl_pts}
            pool_by_idx[i] = tr_obj

            is_comp = bool(prev_row["is_nr4"]) or (float(prev_row["comp_ratio"]) <= comp_thr)
            is_bull = pd.notna(prev_row["ma20"]) and (float(prev_row["d_cl"]) > float(prev_row["ma20"]))
            if is_comp and is_bull:
                hit_indices.append(i)

        elif mode == "B3_us_uncapped_long":
            sdf = night_sessions.get(d_str)
            if sdf is None:
                continue
            p5 = float(row["park5"])
            sl_pts = float(np.clip(p5 * sl_mult, 70.0, 450.0))
            us_h, us_m = get_us_open_tw_hm(d_str)
            ib_s = (us_h - 15) * 60 + us_m
            ib_e = ib_s + 30
            cut_m = ib_e + 120

            mins = sdf["nmin"].to_numpy(int)
            ops, his, los, cls = sdf["open"].to_numpy(float), sdf["max"].to_numpy(float), sdf["min"].to_numpy(float), sdf["close"].to_numpy(float)

            eu_m = (mins >= 0) & (mins < ib_s)
            ib_m = (mins >= ib_s) & (mins < ib_e)
            if ib_m.sum() < 10 or eu_m.sum() < 30:
                continue
            eu_rng = float(his[eu_m].max() - los[eu_m].min())
            ib_hi, ib_lo = float(his[ib_m].max()), float(los[ib_m].min())
            ib_rng = ib_hi - ib_lo
            if ib_rng < 25.0 or ib_rng > 400.0:
                continue
            trig_p = ib_hi + buf_ratio * ib_rng

            en_k, en_p = None, None
            for k in range(len(mins)):
                if mins[k] < ib_e:
                    continue
                if mins[k] > cut_m:
                    break
                if his[k] >= trig_p:
                    en_k = k
                    en_p = max(float(ops[k]), trig_p)
                    break
            if en_k is None:
                continue

            peak_p = en_p
            raw_pnl = None
            last_cl = en_p
            for k in range(en_k, len(mins)):
                if mins[k] > 830:  # 04:50 平倉
                    break
                last_cl = float(cls[k])
                cur_stop = en_p - sl_pts
                if (peak_p - en_p) >= sl_pts * 1.3:
                    cur_stop = max(cur_stop, peak_p - 0.95 * sl_pts)
                if k > en_k and float(ops[k]) <= cur_stop:
                    raw_pnl = float(ops[k]) - en_p
                    break
                if float(los[k]) <= cur_stop:
                    raw_pnl = cur_stop - en_p
                    break
                if float(his[k]) > peak_p:
                    peak_p = float(his[k])
            if raw_pnl is None:
                raw_pnl = last_cl - en_p

            tr_obj = {"date": d_str, "sl_pts": sl_pts, "net6": raw_pnl - 6.0, "net12": raw_pnl - 12.0, "r6": (raw_pnl - 6.0) / sl_pts, "r12": (raw_pnl - 12.0) / sl_pts}
            pool_by_idx[i] = tr_obj

            is_eu_quiet = eu_rng <= p5 * comp_thr
            is_bull = pd.notna(row["ma20"]) and (float(row["d_cl"]) > float(row["ma20"]))
            if is_eu_quiet and is_bull:
                hit_indices.append(i)

    trades = [pool_by_idx[idx] for idx in hit_indices if pool_by_idx[idx] is not None]
    valid_pool = [x for x in pool_by_idx if x is not None]
    return trades, valid_pool


# ==============================================================================
# 模擬引擎 B：尾盤 13:25 創高收最高『跨夜 24h 動能突破多』(B2)
# ==============================================================================
def sim_b2_afternoon_close_high_breakout(panel, night_sessions, day_sessions, sl_mult=0.60, pos_thr=0.85):
    pool_by_idx = [None] * len(panel)
    hit_indices = []

    for i in range(20, len(panel) - 1):
        row = panel.iloc[i]
        prev_row = panel.iloc[i - 1]
        nxt_row = panel.iloc[i + 1]
        d_cur, d_nxt = str(row["date"]), str(nxt_row["date"])

        en_p = float(row["op_1326"]) if pd.notna(row["op_1326"]) else float(row["d_cl"])
        if en_p <= 0:
            continue
        p5 = float(prev_row["park5"])
        sl_pts = float(np.clip(p5 * sl_mult, 80.0, 500.0))

        segs = []
        d_cur_1m = day_sessions.get(d_cur)
        if d_cur_1m is not None:
            segs.append(d_cur_1m[d_cur_1m["t5"] >= "13:26"][["open", "max", "min", "close"]])
        n_1m = night_sessions.get(d_cur)
        if n_1m is not None:
            segs.append(n_1m[["open", "max", "min", "close"]])
        d_nxt_1m = day_sessions.get(d_nxt)
        if d_nxt_1m is not None:
            segs.append(d_nxt_1m[d_nxt_1m["t5"] <= "13:30"][["open", "max", "min", "close"]])
        if len(segs) < 2:
            continue

        path = pd.concat(segs, ignore_index=True)
        ops, his, los, cls = path["open"].to_numpy(float), path["max"].to_numpy(float), path["min"].to_numpy(float), path["close"].to_numpy(float)
        peak_p = en_p
        raw_pnl = None
        for k in range(len(ops)):
            cur_stop = en_p - sl_pts
            if (peak_p - en_p) >= sl_pts * 1.3:
                cur_stop = max(cur_stop, peak_p - 0.95 * sl_pts)
            if k > 0 and ops[k] <= cur_stop:
                raw_pnl = ops[k] - en_p
                break
            if los[k] <= cur_stop:
                raw_pnl = cur_stop - en_p
                break
            if his[k] > peak_p:
                peak_p = his[k]
        if raw_pnl is None:
            raw_pnl = float(cls[-1]) - en_p

        tr_obj = {"date": d_cur, "sl_pts": sl_pts, "net6": raw_pnl - 6.0, "net12": raw_pnl - 12.0, "r6": (raw_pnl - 6.0) / sl_pts, "r12": (raw_pnl - 12.0) / sl_pts}
        pool_by_idx[i] = tr_obj

        rng_1325 = float(row["hi_1325"] - row["lo_1325"]) if pd.notna(row["hi_1325"]) else 0.0
        pos_1325 = (float(row["cl_1325"]) - float(row["lo_1325"])) / rng_1325 if rng_1325 > 20.0 else 0.5
        broke_yest_hi = pd.notna(row["cl_1325"]) and (float(row["cl_1325"]) > float(prev_row["d_hi"]))
        above_ma20 = pd.notna(prev_row["ma20"]) and (float(row["cl_1325"]) > float(prev_row["ma20"]))
        if broke_yest_hi and (pos_1325 >= pos_thr) and above_ma20:
            hit_indices.append(i)

    trades = [pool_by_idx[idx] for idx in hit_indices if pool_by_idx[idx] is not None]
    valid_pool = [x for x in pool_by_idx if x is not None]
    return trades, valid_pool


# ==============================================================================
# 模擬引擎 C：多日波段突破 (T日收盤突破 -> T+1 08:45 進場 ＋ 日夜全盤吊燈停損 ＋ 不疊倉)
# ==============================================================================
def sim_multiday_chandelier_breakout(
    panel,
    overnight_before,
    cond_mask,
    max_hold_days=8,
    init_sl_mult=0.80,
    chand_mult=1.50,
    is_long=True,
):
    n_days = len(panel)
    dates = panel["date"].astype(str).to_numpy()
    d_ops = panel["d_op"].to_numpy(float)
    d_his = panel["d_hi"].to_numpy(float)
    d_los = panel["d_lo"].to_numpy(float)
    d_cls = panel["d_cl"].to_numpy(float)
    park5s = panel["park5"].to_numpy(float)

    def _sim_from_sig_idx(sig_i):
        en_i = sig_i + 1
        if en_i >= n_days:
            return None
        en_p = float(d_ops[en_i])
        if en_p <= 0:
            return None
        p5 = float(park5s[sig_i])
        init_sl = float(np.clip(p5 * init_sl_mult, 90.0, 600.0))
        chand_w = float(np.clip(p5 * chand_mult, 120.0, 900.0))

        cur_stop = (en_p - init_sl) if is_long else (en_p + init_sl)
        best_ext = en_p
        last_j = min(en_i + max_hold_days - 1, n_days - 1)
        raw_pnl, exit_j = None, last_j

        for j in range(en_i, last_j + 1):
            segs = []
            if j > en_i and dates[j] in overnight_before:
                n_op, n_hi, n_lo, _ = overnight_before[dates[j]]
                segs.append((n_op, n_hi, n_lo))
            segs.append((float(d_ops[j]), float(d_his[j]), float(d_los[j])))

            stopped = False
            for s_idx_seg, (s_op, s_hi, s_lo) in enumerate(segs):
                is_first_bar = (j == en_i and s_idx_seg == 0)
                if is_long:
                    if (not is_first_bar) and s_op <= cur_stop:
                        raw_pnl, exit_j, stopped = s_op - en_p, j, True
                        break
                    if s_lo <= cur_stop:
                        raw_pnl, exit_j, stopped = cur_stop - en_p, j, True
                        break
                    if s_hi > best_ext:
                        best_ext = s_hi
                else:
                    if (not is_first_bar) and s_op >= cur_stop:
                        raw_pnl, exit_j, stopped = en_p - s_op, j, True
                        break
                    if s_hi >= cur_stop:
                        raw_pnl, exit_j, stopped = en_p - cur_stop, j, True
                        break
                    if s_lo < best_ext:
                        best_ext = s_lo
            if stopped:
                break

            if j == last_j:
                raw_pnl = (float(d_cls[j]) - en_p) if is_long else (en_p - float(d_cls[j]))
                exit_j = j
                break

            if is_long:
                cur_stop = max(cur_stop, best_ext - chand_w)
            else:
                cur_stop = min(cur_stop, best_ext + chand_w)

        net6 = raw_pnl - 6.0
        net12 = raw_pnl - 12.0
        return {
            "date": dates[sig_i],
            "exit_idx": exit_j,
            "sl_pts": init_sl,
            "net6": net6,
            "net12": net12,
            "r6": net6 / init_sl,
            "r12": net12 / init_sl,
        }

    start_idx = min(60, max(1, n_days // 4))
    pool_all = [_sim_from_sig_idx(i) for i in range(start_idx, n_days - 1)]
    valid_pool = [x for x in pool_all if x is not None]
    pool_map = {start_idx + idx: val for idx, val in enumerate(pool_all) if val is not None}

    cond_arr = np.asarray(cond_mask, dtype=bool)
    trades = []
    next_free_i = start_idx
    for i in range(start_idx, n_days - 1):
        if i < next_free_i or (not cond_arr[i]):
            continue
        tr = pool_map.get(i)
        if tr is None:
            continue
        trades.append(tr)
        next_free_i = int(tr["exit_idx"])

    return trades, valid_pool


def format_summary_row(name, trades):
    if len(trades) < 12:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 6 else _calc_pf(r6[int(len(r6) * 0.6):])
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))

    tag = "🏆送審五關" if (pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10) else ("🔍微弱" if pf6 >= 1.10 else "❌無效")
    txt = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ 5年 <b>{len(trades)}筆</b>｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜總 <b>{tot_p:+,}點</b>｜"
        f"R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點雙倍滑價 <b>{pf12}</b>)"
    )
    return txt, {"name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf, "avg_p": avg_p}


def audit_five_gates(name, trades, valid_pool, neighbor_runs_fn, noise_runs_fn, rng):
    """自營商級五關 ＋ 三重蒙地卡羅審計（含同風控全母體無放回隨機進場置換檢定 p <= 0.05）"""
    n_tr = len(trades)
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    dates_tr = [t["date"] for t in trades]

    # G1: IS (60%) / OOS (40%) & 3 分段存活
    sp60 = int(n_tr * 0.60)
    is_r, oos_r = r6[:sp60], r6[sp60:]
    oos_pf = _calc_pf(oos_r)
    eras = np.array_split(r6, 3)
    era_pos = sum(1 for e in eras if e.sum() > 0)
    g1_ok = (is_r.sum() > 0) and (oos_r.sum() > 0) and (oos_pf >= 1.15) and (era_pos >= 2)

    # G2: 去極端值 (去 Top 5% 或 單年佔比 <= 65%) ＋ 12 點雙倍滑價 PF >= 1.10
    k_top = max(2, int(np.ceil(n_tr * 0.05)))
    pf_trim = _calc_pf(np.sort(r6)[:-k_top]) if n_tr > k_top else 0.0
    pf_2x = _calc_pf(r12)
    yr_s = pd.Series(r6).groupby([d[:4] for d in dates_tr]).sum()
    max_yr_share = float(yr_s.max() / max(1e-9, r6.sum())) if r6.sum() > 0 else 1.0
    g2_ok = (pf_2x >= 1.10) and ((pf_trim >= 1.05) or (max_yr_share <= 0.65))

    # G3: 2D 參數高原 (4 組 ±15% 鄰域變體)
    nb_pfs = neighbor_runs_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    # G4: 蒙地卡羅 I — 全母體同風控無放回隨機進場置換 5,000 次 (排除大盤多頭漂移假象！)
    valid_all_r = np.array([x["r6"] for x in valid_pool], float)
    sample_sz = min(n_tr, len(valid_all_r))
    rand_sums = np.array([float(rng.choice(valid_all_r, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
    p_val = round(float((np.sum(rand_sums >= float(r6.sum())) + 1) / (MC_PERMS + 1)), 4)
    g4_ok = p_val <= 0.05

    # G5: 蒙地卡羅 II (Block=3 環狀重抽 5,000 次 @ B級 0.50% 倉位) & III (特徵 8% 高斯微擾)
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

    noise_pfs = noise_runs_fn()
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2) if noise_pfs else _calc_pf(r6)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    is_certified = (passed_cnt >= 4) and g4_ok
    verdict = "🏆 通過五關認證（可納編正式順勢突破主力）" if is_certified else "❌ 未過五關（不納編）"

    return [
        f"⚖️ <b>【{name.split('｜')[0]}】五關審計：{passed_cnt}/5 關｜{verdict}</b>",
        f"  ├ G1 時序盲測：{'✅' if g1_ok else '❌'} (後40% OOS-PF <b>{oos_pf}</b>｜3分段獲利 {era_pos}/3)",
        f"  ├ G2 極端與滑價：{'✅' if g2_ok else '❌'} (去Top5% PF <b>{pf_trim}</b>｜單年佔比 {max_yr_share*100:.0f}%｜12點滑價PF <b>{pf_2x}</b>)",
        f"  ├ G3 2D參數高原：{'✅' if g3_ok else '❌'} (鄰域4組中位PF <b>{np.median(nb_pfs):.2f}</b> / 最低 {min(nb_pfs):.2f})",
        f"  ├ G4 隨機進場MC：{'✅' if g4_ok else '❌'} (5,000次同風控隨機進場 <b>p={p_val:.4f}</b>｜母體基準均 {valid_all_r.mean():+.2f}R)",
        f"  └ G5 區塊MC與微擾：{'✅' if g5_ok else '❌'} (0.5%倉位 MC95 MDD <b>-{mc95_mdd}%</b> / 正路徑 {pos_rate}%｜微擾P05-PF <b>{p05_pf}</b>)",
    ]


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261223)

    panel, day_sessions, night_sessions, overnight_before = build_tx_master_panel(start_5y, today_str)

    specs = []

    # B1: 日內波動壓縮早盤箱型突破多 (NR4/窄幅蓄勢 + 09:30突破不蓋頭抱到13:30)
    specs.append({
        "name": "B1｜日內NR4波動壓縮＋09:30箱頂突破多(不蓋頭抱至13:30)",
        "run": lambda: sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B1_day_comp_orb", 0.55, 0.10, 0.80),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B1_day_comp_orb", sm, br, 0.80)[0]])
            for sm in (0.47, 0.63) for br in (0.085, 0.115)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B1_day_comp_orb", 0.55, 0.10, float(0.80 + rng.normal(0, 0.05)))[0]])
            for _ in range(120)
        ],
    })

    # B2: 尾盤 13:25 突破前日高點＋收最高前15% 跨夜24h動能突破多
    specs.append({
        "name": "B2｜13:25破前日高＋強勢收高(前15%)跨夜動能突破多(隔日13:30平)",
        "run": lambda: sim_b2_afternoon_close_high_breakout(panel, night_sessions, day_sessions, 0.60, 0.85),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_b2_afternoon_close_high_breakout(panel, night_sessions, day_sessions, sm, pt)[0]])
            for sm in (0.51, 0.69) for pt in (0.80, 0.90)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_b2_afternoon_close_high_breakout(panel, night_sessions, day_sessions, 0.60, float(np.clip(0.85 + rng.normal(0, 0.03), 0.70, 0.95)))[0]])
            for _ in range(120)
        ],
    })

    # B3: 美股開盤 30m IB 突破 2.0 (歐盤蓄勢未耗盡 + 站上月線 + 取消停利蓋頭抱到04:50)
    specs.append({
        "name": "B3｜美股開盤30m IB突破2.0(歐盤量縮蓄勢＋取消蓋頭抱至04:50)",
        "run": lambda: sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B3_us_uncapped_long", 0.55, 0.15, 0.75),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B3_us_uncapped_long", sm, br, 0.75)[0]])
            for sm in (0.47, 0.63) for br in (0.125, 0.175)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_intraday_uncapped_breakout(panel, day_sessions, night_sessions, "B3_us_uncapped_long", 0.55, 0.15, float(0.75 + rng.normal(0, 0.05)))[0]])
            for _ in range(120)
        ],
    })

    # B4: 20日唐奇安通道創波段新高順勢多 (海龜改良 + 季線翻揚 + 10日Parkinson吊燈)
    b4_cond = lambda hi_col="prev_20d_hi": (panel["d_cl"] > panel[hi_col]) & (panel["ma60_slope"] > 0)
    cl_std = float(panel["d_rng"].median() * 0.08)
    specs.append({
        "name": "B4｜20日唐奇安通道創新高波段順勢多(季線向上・最長10日吊燈)",
        "run": lambda: sim_multiday_chandelier_breakout(panel, overnight_before, b4_cond(), 10, 0.80, 1.50, True),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(panel, overnight_before, b4_cond(), hd, sm, 1.50, True)[0]])
            for hd in (8, 12) for sm in (0.68, 0.92)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(
                panel, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_20d_hi"]) & (panel["ma60_slope"] > 0),
                10, 0.80, 1.50, True
            )[0]])
            for _ in range(200)
        ],
    })

    # B5: 布林通道擠壓釋放突破多 (BB寬度近60日低檔<=40%分位 + 收破上軌創10日高)
    b5_cond = lambda pct_thr=0.40, k_sd=1.8: (
        (panel["bb_w_pct60"].shift(1) <= pct_thr)
        & (panel["d_cl"] > panel["ma20"] + k_sd * panel["std20"])
        & (panel["d_cl"] > panel["prev_10d_hi"])
    )
    specs.append({
        "name": "B5｜布林波動擠壓釋放突破多(BB寬度低檔壓縮＋破上軌・8日吊燈)",
        "run": lambda: sim_multiday_chandelier_breakout(panel, overnight_before, b5_cond(0.40, 1.8), 8, 0.80, 1.45, True),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(panel, overnight_before, b5_cond(pt, 1.8), 8, sm, 1.45, True)[0]])
            for pt in (0.34, 0.46) for sm in (0.68, 0.92)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(
                panel, overnight_before,
                (panel["bb_w_pct60"].shift(1) + rng.normal(0, 0.03, len(panel)) <= 0.40)
                & (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["ma20"] + 1.8 * panel["std20"])
                & (panel["d_cl"] > panel["prev_10d_hi"]),
                8, 0.80, 1.45, True
            )[0]])
            for _ in range(200)
        ],
    })

    # B6: 外資現貨買超助推 ＋ 10日箱型突破多
    b6_cond = lambda f_thr=80.0: (panel["d_cl"] > panel["prev_10d_hi"]) & ((panel["f_yi"] >= f_thr) | (panel["f_3d_yi"] >= f_thr * 1.8))
    f_std = float(max(10.0, panel["f_yi"].std() * 0.08))
    specs.append({
        "name": "B6｜外資現貨買超助推(≥80億)＋破10日箱頂順勢多(最長5日吊燈)",
        "run": lambda: sim_multiday_chandelier_breakout(panel, overnight_before, b6_cond(80.0), 5, 0.75, 1.35, True),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(panel, overnight_before, b6_cond(ft), 5, sm, 1.35, True)[0]])
            for ft in (68.0, 92.0) for sm in (0.64, 0.86)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(
                panel, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_10d_hi"])
                & ((panel["f_yi"] + rng.normal(0, f_std, len(panel)) >= 80.0) | (panel["f_3d_yi"] >= 144.0)),
                5, 0.75, 1.35, True
            )[0]])
            for _ in range(200)
        ],
    })

    # B7: TXO 選擇權莊家倒莊軋空突破多
    b7_cond = lambda pc_thr=0.0: (
        (panel["d_cl"] > panel["prev_5d_hi"])
        & (panel["d_cl"] > panel["ma20"])
        & (panel["txo_pc_bias20"] > pc_thr)
        & (panel["txo_vix_chg"] <= 0.5)
    )
    pc_std = float(max(0.5, panel["txo_pc_bias20"].std() * 0.08))
    specs.append({
        "name": "B7｜TXO選擇權莊家軋空突破多(破5日高＋P/C支撐＋VIX降溫・5日吊燈)",
        "run": lambda: sim_multiday_chandelier_breakout(panel, overnight_before, b7_cond(0.0), 5, 0.75, 1.35, True),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(panel, overnight_before, b7_cond(pt), 5, sm, 1.35, True)[0]])
            for pt in (-1.0, 1.0) for sm in (0.64, 0.86)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(
                panel, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_5d_hi"])
                & (panel["d_cl"] > panel["ma20"])
                & (panel["txo_pc_bias20"] + rng.normal(0, pc_std, len(panel)) > 0.0)
                & (panel["txo_vix_chg"] <= 0.5),
                5, 0.75, 1.35, True
            )[0]])
            for _ in range(200)
        ],
    })

    # B8: 20日破底 ＋ 法人大賣 ＋ VIX恐慌升溫『急跌破底順勢空』(3日快打)
    b8_cond = lambda inst_thr=-100.0: (
        (panel["d_cl"] < panel["prev_20d_lo"])
        & (panel["inst_yi"] <= inst_thr)
        & (panel["txo_vix_chg"] > 0.0)
    )
    inst_std = float(max(10.0, panel["inst_yi"].std() * 0.08))
    specs.append({
        "name": "B8｜20日箱底跌破＋法人大賣(≤-100億)＋VIX升溫破底順勢空(3日快打)",
        "run": lambda: sim_multiday_chandelier_breakout(panel, overnight_before, b8_cond(-100.0), 3, 0.75, 1.25, False),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(panel, overnight_before, b8_cond(it), 3, sm, 1.25, False)[0]])
            for it in (-85.0, -115.0) for sm in (0.64, 0.86)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_multiday_chandelier_breakout(
                panel, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) < panel["prev_20d_lo"])
                & (panel["inst_yi"] + rng.normal(0, inst_std, len(panel)) <= -100.0)
                & (panel["txo_vix_chg"] > 0.0),
                3, 0.75, 1.25, False
            )[0]])
            for _ in range(200)
        ],
    })

    sec_overview = [
        f"🚀 <b>【台指期 8 大順勢突破策略家族（日內/跨夜/短線/波段）5年無偷看實測】</b>（{today_str}）",
        f"📦 樣本：日盤 <b>{len(panel)}</b> 日｜夜盤 <b>{len(night_sessions)}</b> 晚（含單趟6點與12點雙倍滑價壓測・多日不疊倉）",
        "━━━━━━━━━━━━━━━━━━",
    ]

    qualified_audits = []
    fallback_best = None

    for sp in specs:
        trs, v_pool = sp["run"]()
        row_txt, info = format_summary_row(sp["name"], trs)
        sec_overview.append(row_txt)
        if info is None:
            continue
        bundle = (info, sp, trs, v_pool)
        if info["pf6"] >= 1.25 and info["oos_pf"] >= 1.15 and info["pf12"] >= 1.10 and info["n"] >= 15:
            qualified_audits.append(bundle)
        if fallback_best is None or info["pf6"] > fallback_best[0]["pf6"]:
            fallback_best = bundle

    sec_audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【自營商五關 ＋ 5,000次同風控隨機進場蒙地卡羅審計】</b>"]
    targets = qualified_audits if qualified_audits else ([fallback_best] if (fallback_best and fallback_best[0]["pf6"] >= 1.15) else [])

    if not targets:
        sec_audits.append("ℹ️ 本批無策略跨過五關送審門檻（R-PF ≥ 1.15）。")
    else:
        for info, sp, trs, v_pool in targets:
            sec_audits.extend(audit_five_gates(sp["name"], trs, v_pool, sp["nb"], sp["noise"], rng))

    send_chunked_telegram([sec_overview, sec_audits])


if __name__ == "__main__":
    main()
