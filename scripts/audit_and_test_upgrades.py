import os
import sys
import warnings
from datetime import datetime, timedelta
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
INTRADAY_FEAT_PATH = "data/intraday_breadth_features.parquet"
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
            send_telegram_text(out, label=f"台指突破R2調優與五關審計({part})")
            part += 1
            buf, cur_len = [txt_sec], len(txt_sec)
        else:
            buf.append(txt_sec)
            cur_len += len(txt_sec) + 2
    if buf:
        out = "\n".join(buf)
        print(out)
        send_telegram_text(out, label=f"台指突破R2調優與五關審計({part})")


def build_r2_master_panel(start_5y, today_str):
    """建立 Round 2 台指突破總面板：結合 1m 尾盤/夜盤進場路徑、10大權值盤中廣度、法人與 TXO 籌碼"""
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

    # 1. 擷取 09:30 早盤快照與 09:31 進場點（供 R6 現貨廣度共振突破使用）
    b0930 = day_bars[day_bars["t5"] <= "09:30"].groupby("date", as_index=False).agg(
        hi_0930=("max", "max"), lo_0930=("min", "min"), cl_0930=("close", "last")
    )
    op0931 = day_bars[(day_bars["t5"] >= "09:31") & (day_bars["t5"] <= "09:40")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op_0931"})

    # 2. 擷取 13:25 尾盤確認快照與 13:26 進場點（供 R1/R2 尾盤搶在隔夜跳空前卡位突破使用）
    b1325 = day_bars[day_bars["t5"] <= "13:25"].groupby("date", as_index=False).agg(
        hi_1325=("max", "max"), lo_1325=("min", "min"), cl_1325=("close", "last")
    )
    op1326 = day_bars[(day_bars["t5"] >= "13:26") & (day_bars["t5"] <= "13:35")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op_1326"})

    panel = (
        panel.merge(b0930, on="date", how="left")
        .merge(op0931, on="date", how="left")
        .merge(b1325, on="date", how="left")
        .merge(op1326, on="date", how="left")
    )

    # 校驗夜盤時間戳歸屬
    op1500 = m1[(m1["t5"] >= "15:00") & (m1["t5"] <= "15:20")].groupby("date", as_index=False)["open"].first().rename(columns={"open": "op15"})
    chk = panel[["date", "d_cl"]].merge(op1500, on="date", how="inner")
    chk["prev_cl"] = chk["d_cl"].shift(1)
    is_cal_ts = float((chk["op15"] - chk["d_cl"]).abs().median()) <= float((chk["op15"] - chk["prev_cl"]).abs().median())

    td_list = panel["date"].tolist()
    day_sessions = {
        str(d): g[["t5", "open", "max", "min", "close"]].reset_index(drop=True)
        for d, g in day_bars.groupby("date", sort=False) if len(g) >= 60
    }
    aft_1500 = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:00"].groupby("date", sort=False)}
    aft_1515 = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] >= "15:15"].groupby("date", sort=False)}
    morn_by_d = {str(d): g[["t5", "open", "max", "min", "close"]] for d, g in m1[m1["t5"] <= "05:00"].groupby("date", sort=False)}
    all_1m_dates = sorted(m1["date"].unique().tolist())

    night_full = {}
    night_from_1515 = {}
    overnight_before = {}

    for i in range(len(td_list) - 1):
        d_cur, d_nxt = td_list[i], td_list[i + 1]
        segs_full, segs_1515 = [], []
        if is_cal_ts:
            if d_cur in aft_1500:
                segs_full.append(aft_1500[d_cur])
            if d_cur in aft_1515:
                segs_1515.append(aft_1515[d_cur])
            for dm in all_1m_dates:
                if d_cur < dm <= d_nxt and dm in morn_by_d:
                    segs_full.append(morn_by_d[dm])
                    segs_1515.append(morn_by_d[dm])
        else:
            if d_nxt in aft_1500:
                segs_full.append(aft_1500[d_nxt])
            if d_nxt in aft_1515:
                segs_1515.append(aft_1515[d_nxt])
            if d_nxt in morn_by_d:
                segs_full.append(morn_by_d[d_nxt])
                segs_1515.append(morn_by_d[d_nxt])

        if segs_full:
            nf = pd.concat(segs_full, ignore_index=True)
            if len(nf) >= 30:
                night_full[d_cur] = nf
                overnight_before[d_nxt] = (
                    float(nf["open"].iloc[0]),
                    float(nf["max"].max()),
                    float(nf["min"].min()),
                    float(nf["close"].iloc[-1]),
                )
        if segs_1515:
            n15 = pd.concat(segs_1515, ignore_index=True)
            if len(n15) >= 30:
                night_from_1515[d_cur] = n15

    # 無偷看 Parkinson5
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
    panel["day_pos"] = (panel["d_cl"] - panel["d_lo"]) / panel["d_rng"].replace(0, np.nan)
    panel["pos_1325"] = (panel["cl_1325"] - panel["lo_1325"]) / (panel["hi_1325"] - panel["lo_1325"]).replace(0, np.nan)
    panel["ma20"] = panel["d_cl"].rolling(20).mean()
    panel["ma60"] = panel["d_cl"].rolling(60).mean()
    panel["bias20"] = (panel["d_cl"] - panel["ma20"]) / panel["ma20"].replace(0, np.nan) * 100.0

    for win in (3, 5, 10, 20):
        panel[f"prev_{win}d_hi"] = panel["d_hi"].shift(1).rolling(win).max()
        panel[f"prev_{win}d_cl_hi"] = panel["d_cl"].shift(1).rolling(win).max()
        panel[f"prev_{win}d_lo"] = panel["d_lo"].shift(1).rolling(win).min()

    panel["box5_rng"] = panel["prev_5d_hi"] - panel["prev_5d_lo"]
    panel["box5_comp"] = panel["box5_rng"] / panel["park5"].replace(0, np.nan)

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

    if os.path.exists(TXO_CACHE_PATH):
        txo = pd.read_parquet(TXO_CACHE_PATH)[["date", "txo_pc_bias20", "txo_vix_chg"]].drop_duplicates("date")
        panel = panel.merge(txo, on="date", how="left")
    panel["txo_pc_bias20"] = pd.to_numeric(panel.get("txo_pc_bias20", 0.0), errors="coerce").fillna(0.0)
    panel["txo_vix_chg"] = pd.to_numeric(panel.get("txo_vix_chg", 0.0), errors="coerce").fillna(0.0)

    if os.path.exists(INTRADAY_FEAT_PATH):
        try:
            ibf = pd.read_parquet(INTRADAY_FEAT_PATH)
            ibf["date"] = ibf["date"].astype(str).str.slice(0, 10)
            keep_ibf = [c for c in ("date", "tx_gap_pct", "s30_tech_ret", "s30_core_bk", "s15_tsmc_ret") if c in ibf.columns]
            panel = panel.merge(ibf[keep_ibf].drop_duplicates("date"), on="date", how="left")
        except Exception:
            pass

    return panel, day_sessions, night_full, night_from_1515, overnight_before


# ==============================================================================
# 核心引擎 1：尾盤 13:26 進場（搶在歐美隔夜跳空前卡位 N 日箱頂突破）
# ==============================================================================
def sim_1326_pre_gap_breakout(
    panel,
    day_sessions,
    night_full,
    cond_mask,
    exit_mode="next_1330",
    sl_mult=0.60,
    tp_r=2.0,
):
    n_days = len(panel)
    pool_all = [None] * n_days

    for i in range(25, n_days - 1):
        row = panel.iloc[i]
        prev_row = panel.iloc[i - 1]
        nxt_row = panel.iloc[i + 1]
        d_cur, d_nxt = str(row["date"]), str(nxt_row["date"])

        en_p = float(row["op_1326"]) if pd.notna(row["op_1326"]) else float(row["d_cl"])
        if en_p <= 0:
            continue
        p5 = float(prev_row["park5"])
        sl_pts = float(np.clip(p5 * sl_mult, 80.0, 480.0))
        tp_pts = sl_pts * tp_r if tp_r is not None else None

        segs = []
        dc_df = day_sessions.get(d_cur)
        if dc_df is not None:
            segs.append(dc_df[dc_df["t5"] >= "13:26"][["open", "max", "min", "close"]])
        nf_df = night_full.get(d_cur)
        if nf_df is not None:
            segs.append(nf_df[["open", "max", "min", "close"]])
        if exit_mode == "next_1330":
            dn_df = day_sessions.get(d_nxt)
            if dn_df is not None:
                segs.append(dn_df[dn_df["t5"] <= "13:30"][["open", "max", "min", "close"]])
        if len(segs) < 2:
            continue

        path = pd.concat(segs, ignore_index=True)
        ops, his, los, cls = path["open"].to_numpy(float), path["max"].to_numpy(float), path["min"].to_numpy(float), path["close"].to_numpy(float)
        raw_pnl = None
        for k in range(len(ops)):
            if k > 0 and (ops[k] - en_p) <= -sl_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if k > 0 and (tp_pts is not None) and (ops[k] - en_p) >= tp_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if (los[k] - en_p) <= -sl_pts:
                raw_pnl = -sl_pts
                break
            if (tp_pts is not None) and (his[k] - en_p) >= tp_pts:
                raw_pnl = tp_pts
                break

        if raw_pnl is None:
            if exit_mode == "next_0845":
                raw_pnl = float(nxt_row["d_op"]) - en_p
            else:
                raw_pnl = float(cls[-1]) - en_p

        pool_all[i] = {
            "date": d_cur,
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }

    cond_arr = np.asarray(cond_mask, dtype=bool)
    trades = [pool_all[i] for i in range(25, n_days - 1) if cond_arr[i] and pool_all[i] is not None]
    valid_pool = [x for x in pool_all[25:n_days - 1] if x is not None]
    return trades, valid_pool


# ==============================================================================
# 核心引擎 2：15:15 夜盤開盤後進場（已確認當日外資/TXO籌碼 ＋ N日收盤箱頂突破）
# ==============================================================================
def sim_1515_chip_confirmed_breakout(
    panel,
    night_from_1515,
    day_sessions,
    overnight_before,
    cond_mask,
    hold_days=3,
    sl_mult=0.65,
    tp_r=2.2,
):
    n_days = len(panel)
    dates = panel["date"].astype(str).to_numpy()
    d_ops = panel["d_op"].to_numpy(float)
    d_his = panel["d_hi"].to_numpy(float)
    d_los = panel["d_lo"].to_numpy(float)
    d_cls = panel["d_cl"].to_numpy(float)
    park5s = panel["park5"].to_numpy(float)

    pool_all = [None] * n_days
    for i in range(25, n_days - 1):
        d_cur = dates[i]
        n15 = night_from_1515.get(d_cur)
        if n15 is None or len(n15) < 20:
            continue
        en_p = float(n15["open"].iloc[0])
        if en_p <= 0:
            continue
        sl_pts = float(np.clip(float(park5s[i]) * sl_mult, 85.0, 500.0))
        tp_pts = sl_pts * tp_r if tp_r is not None else None

        d_nxt = dates[i + 1]
        segs_d1 = [n15[["open", "max", "min", "close"]]]
        dn_df = day_sessions.get(d_nxt)
        if dn_df is not None:
            segs_d1.append(dn_df[dn_df["t5"] <= "13:30"][["open", "max", "min", "close"]])
        p_d1 = pd.concat(segs_d1, ignore_index=True)

        ops, his, los, cls = p_d1["open"].to_numpy(float), p_d1["max"].to_numpy(float), p_d1["min"].to_numpy(float), p_d1["close"].to_numpy(float)
        raw_pnl, exit_j = None, i + 1
        best_hi = en_p
        for k in range(len(ops)):
            if k > 0 and (ops[k] - en_p) <= -sl_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if k > 0 and (tp_pts is not None) and (ops[k] - en_p) >= tp_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if (los[k] - en_p) <= -sl_pts:
                raw_pnl = -sl_pts
                break
            if (tp_pts is not None) and (his[k] - en_p) >= tp_pts:
                raw_pnl = tp_pts
                break
            if his[k] > best_hi:
                best_hi = float(his[k])

        if raw_pnl is None and hold_days <= 1:
            raw_pnl = float(cls[-1]) - en_p

        if raw_pnl is None and hold_days >= 2:
            cur_stop = en_p - sl_pts
            if (best_hi - en_p) >= sl_pts * 0.9:
                cur_stop = max(cur_stop, en_p + 10.0)
            last_j = min(i + hold_days, n_days - 1)
            for j in range(i + 2, last_j + 1):
                segs_j = []
                if dates[j] in overnight_before:
                    no, nh, nl, _ = overnight_before[dates[j]]
                    segs_j.append((no, nh, nl))
                segs_j.append((float(d_ops[j]), float(d_his[j]), float(d_los[j])))
                stopped = False
                for s_op, s_hi, s_lo in segs_j:
                    if s_op <= cur_stop:
                        raw_pnl, exit_j, stopped = s_op - en_p, j, True
                        break
                    if (tp_pts is not None) and (s_op - en_p) >= tp_pts:
                        raw_pnl, exit_j, stopped = s_op - en_p, j, True
                        break
                    if s_lo <= cur_stop:
                        raw_pnl, exit_j, stopped = cur_stop - en_p, j, True
                        break
                    if (tp_pts is not None) and (s_hi - en_p) >= tp_pts:
                        raw_pnl, exit_j, stopped = tp_pts, j, True
                        break
                    if s_hi > best_hi:
                        best_hi = s_hi
                if stopped:
                    break
                if j == last_j:
                    raw_pnl, exit_j = float(d_cls[j]) - en_p, j
                    break
                cur_stop = max(cur_stop, best_hi - sl_pts * 1.15)

        if raw_pnl is None:
            raw_pnl = float(cls[-1]) - en_p

        pool_all[i] = {
            "date": d_cur,
            "exit_idx": exit_j,
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }

    cond_arr = np.asarray(cond_mask, dtype=bool)
    trades, next_free = [], 25
    for i in range(25, n_days - 1):
        if i < next_free or (not cond_arr[i]):
            continue
        tr = pool_all[i]
        if tr is None:
            continue
        trades.append(tr)
        next_free = int(tr["exit_idx"]) if hold_days >= 2 else (i + 1)

    valid_pool = [x for x in pool_all[25:n_days - 1] if x is not None]
    return trades, valid_pool


# ==============================================================================
# 核心引擎 3：T+1 08:45 進場『嚴格跳空上限防追高濾網 (Gap Cap) ＋ 箱型突破』
# ==============================================================================
def sim_0845_gap_capped_breakout(panel, day_sessions, cond_mask, max_gap_p5=0.35, sl_mult=0.55, tp_r=1.8):
    n_days = len(panel)
    dates = panel["date"].astype(str).to_numpy()
    pool_all = [None] * n_days
    gap_ok_arr = np.zeros(n_days, dtype=bool)

    for i in range(25, n_days - 1):
        row = panel.iloc[i]
        d_nxt = dates[i + 1]
        dn_df = day_sessions.get(d_nxt)
        if dn_df is None:
            continue
        p5 = float(row["park5"])
        prev_cl = float(row["d_cl"])
        op_0845 = float(dn_df["open"].iloc[0])
        gap_pts = op_0845 - prev_cl
        if (-0.20 * p5) <= gap_pts <= (max_gap_p5 * p5):
            gap_ok_arr[i] = True

        sl_pts = float(np.clip(p5 * sl_mult, 75.0, 480.0))
        tp_pts = sl_pts * tp_r
        sub = dn_df[dn_df["t5"] <= "13:30"]
        ops, his, los, cls = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)

        raw_pnl = None
        for k in range(len(ops)):
            if k > 0 and (ops[k] - op_0845) <= -sl_pts:
                raw_pnl = float(ops[k] - op_0845)
                break
            if k > 0 and (ops[k] - op_0845) >= tp_pts:
                raw_pnl = float(ops[k] - op_0845)
                break
            if (los[k] - op_0845) <= -sl_pts:
                raw_pnl = -sl_pts
                break
            if (his[k] - op_0845) >= tp_pts:
                raw_pnl = tp_pts
                break
        if raw_pnl is None:
            raw_pnl = float(cls[-1]) - op_0845

        pool_all[i] = {
            "date": dates[i],
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }

    cond_arr = np.asarray(cond_mask, dtype=bool) & gap_ok_arr
    trades = [pool_all[i] for i in range(25, n_days - 1) if cond_arr[i] and pool_all[i] is not None]
    valid_pool = [pool_all[i] for i in range(25, n_days - 1) if gap_ok_arr[i] and pool_all[i] is not None]
    return trades, valid_pool


# ==============================================================================
# 核心引擎 4：09:31 日內『N日多日箱頂突破 ＋ 10大權值現貨廣度共振』(R6)
# ==============================================================================
def sim_0931_multiday_breadth_breakout(panel, day_sessions, win_days=3, tech_thr=0.25, sl_mult=0.55, tp_r=1.8):
    n_days = len(panel)
    dates = panel["date"].astype(str).to_numpy()
    pool_all = [None] * n_days
    hit_arr = np.zeros(n_days, dtype=bool)
    has_breadth = "s30_tech_ret" in panel.columns and panel["s30_tech_ret"].notna().sum() > 100

    for i in range(25, n_days):
        row = panel.iloc[i]
        prev_row = panel.iloc[i - 1]
        d_cur = dates[i]
        dc_df = day_sessions.get(d_cur)
        if dc_df is None or pd.isna(row.get("op_0931")):
            continue
        sub = dc_df[(dc_df["t5"] >= "09:31") & (dc_df["t5"] <= "13:30")]
        if len(sub) < 20:
            continue

        en_p = float(sub["open"].iloc[0])
        p5 = float(prev_row["park5"])
        sl_pts = float(np.clip(p5 * sl_mult, 70.0, 480.0))
        tp_pts = sl_pts * tp_r
        ops, his, los, cls = sub["open"].to_numpy(float), sub["max"].to_numpy(float), sub["min"].to_numpy(float), sub["close"].to_numpy(float)

        raw_pnl = None
        for k in range(len(ops)):
            if k > 0 and (ops[k] - en_p) <= -sl_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if k > 0 and (ops[k] - en_p) >= tp_pts:
                raw_pnl = float(ops[k] - en_p)
                break
            if (los[k] - en_p) <= -sl_pts:
                raw_pnl = -sl_pts
                break
            if (his[k] - en_p) >= tp_pts:
                raw_pnl = tp_pts
                break
        if raw_pnl is None:
            raw_pnl = float(cls[-1]) - en_p

        pool_all[i] = {
            "date": d_cur,
            "sl_pts": sl_pts,
            "net6": raw_pnl - 6.0,
            "net12": raw_pnl - 12.0,
            "r6": (raw_pnl - 6.0) / sl_pts,
            "r12": (raw_pnl - 12.0) / sl_pts,
        }

        hi_box = float(row[f"prev_{win_days}d_hi"]) if pd.notna(row.get(f"prev_{win_days}d_hi")) else 9e9
        cl_0930 = float(row["cl_0930"]) if pd.notna(row.get("cl_0930")) else 0.0
        gap_pct = (float(row["d_op"]) - float(prev_row["d_cl"])) / float(prev_row["d_cl"]) * 100.0
        broke_box = (cl_0930 > hi_box) and (gap_pct <= 1.0)
        if has_breadth and pd.notna(row.get("s30_tech_ret")):
            breadth_ok = (float(row["s30_tech_ret"]) >= tech_thr) and (float(row.get("s30_core_bk", 0.5)) <= 0.30)
        else:
            rng30 = float(row["hi_0930"] - row["lo_0930"])
            breadth_ok = ((cl_0930 - float(row["lo_0930"])) / rng30 >= 0.75) if rng30 > 15 else False
        if broke_box and breadth_ok:
            hit_arr[i] = True

    idx_start = next((i for i in range(25, n_days) if has_breadth and pd.notna(panel.iloc[i].get("s30_tech_ret"))), 25)
    trades = [pool_all[i] for i in range(idx_start, n_days) if hit_arr[i] and pool_all[i] is not None]
    valid_pool = [pool_all[i] for i in range(idx_start, n_days) if pool_all[i] is not None]
    return trades, valid_pool


def format_summary_row(name, trades):
    if len(trades) < 15:
        return f"• {name}：樣本不足 ({len(trades)}筆)", None
    r6 = np.array([t["r6"] for t in trades], float)
    r12 = np.array([t["r12"] for t in trades], float)
    p6 = np.array([t["net6"] for t in trades], float)
    dates = np.array([t["date"] for t in trades], str)
    oos_r6 = r6[dates >= "2024-01-01"]

    pf6 = _calc_pf(r6)
    pf12 = _calc_pf(r12)
    oos_pf = _calc_pf(oos_r6) if len(oos_r6) >= 8 else _calc_pf(r6[int(len(r6) * 0.6):])
    wr = round(float((p6 > 0).mean() * 100.0), 1)
    avg_p = round(float(p6.mean()), 1)
    tot_p = int(round(float(p6.sum()), 0))

    tag = "🏆送審五關" if (pf6 >= 1.25 and oos_pf >= 1.15 and pf12 >= 1.10) else ("🔍微弱" if pf6 >= 1.12 else "❌無效")
    txt = (
        f"• <b>{name}</b>｜<b>{tag}</b>\n"
        f"  └ {len(trades)}筆｜勝率 <b>{wr}%</b>｜均 <b>{avg_p:+.1f}點</b>｜總 <b>{tot_p:+,}點</b>｜"
        f"R-PF <b>{pf6}</b> (OOS <b>{oos_pf}</b> / 12點滑價 <b>{pf12}</b>)"
    )
    return txt, {"name": name, "n": len(trades), "pf6": pf6, "pf12": pf12, "oos_pf": oos_pf, "avg_p": avg_p}


def audit_five_gates(name, trades, valid_pool, neighbor_runs_fn, noise_runs_fn, rng):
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
    g2_ok = (pf_2x >= 1.10) and (pf_trim >= 1.05) and (max_yr_share <= 0.65)

    nb_pfs = neighbor_runs_fn()
    g3_ok = len(nb_pfs) >= 4 and all(p > 1.0 for p in nb_pfs) and (float(np.median(nb_pfs)) >= 1.15)

    valid_all_r = np.array([x["r6"] for x in valid_pool], float)
    sample_sz = min(n_tr, len(valid_all_r))
    rand_sums = np.array([float(rng.choice(valid_all_r, size=sample_sz, replace=False).sum()) for _ in range(MC_PERMS)])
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

    noise_pfs = noise_runs_fn()
    p05_pf = round(float(np.percentile(noise_pfs, 5)), 2) if noise_pfs else _calc_pf(r6)
    g5_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (pos_rate >= 90.0) and (p05_pf >= 1.05)

    passed_cnt = sum([g1_ok, g2_ok, g3_ok, g4_ok, g5_ok])
    is_certified = (passed_cnt >= 4) and g4_ok
    verdict = "🏆 通過五關認證（夠格晉升第 9 支順勢突破主力！）" if is_certified else "❌ 未過五關（不納編）"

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
    rng = np.random.default_rng(20261224)

    panel, day_sessions, night_full, night_from_1515, overnight_before = build_r2_master_panel(start_5y, today_str)
    cl_std = float(panel["d_rng"].median() * 0.08)
    f_std = float(max(10.0, panel["f_yi"].std() * 0.08))
    pc_std = float(max(0.5, panel["txo_pc_bias20"].std() * 0.08))

    specs = []

    # R1: 13:26 尾盤破 5 日高點＋強勢收最高(前20%) 搶隔夜跳空前卡位多
    r1_cond = lambda pos_t=0.80: (
        (panel["cl_1325"] > panel["prev_5d_hi"])
        & (panel["pos_1325"] >= pos_t)
        & (panel["cl_1325"] > panel["ma20"])
        & (panel["bias20"] <= 5.5)
    )
    specs.append({
        "name": "R1｜13:26尾盤破5日箱頂＋收最高(前20%)卡位突破多(隔日13:30平・2R)",
        "run": lambda: sim_1326_pre_gap_breakout(panel, day_sessions, night_full, r1_cond(0.80), "next_1330", 0.60, 2.0),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_1326_pre_gap_breakout(panel, day_sessions, night_full, r1_cond(pt), "next_1330", sm, 2.0)[0]])
            for pt in (0.75, 0.85) for sm in (0.51, 0.69)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_1326_pre_gap_breakout(
                panel, day_sessions, night_full,
                (panel["cl_1325"] + rng.normal(0, cl_std, len(panel)) > panel["prev_5d_hi"])
                & (panel["pos_1325"] >= 0.80) & (panel["cl_1325"] > panel["ma20"]) & (panel["bias20"] <= 5.5),
                "next_1330", 0.60, 2.0
            )[0]])
            for _ in range(150)
        ],
    })

    # R2: 13:26 尾盤破 10 日高點＋強勢收最高 隔早 08:45 開盤收割跳空多
    r2_cond = lambda pos_t=0.80: (
        (panel["cl_1325"] > panel["prev_10d_hi"])
        & (panel["pos_1325"] >= pos_t)
        & (panel["cl_1325"] > panel["ma20"])
    )
    specs.append({
        "name": "R2｜13:26尾盤破10日箱頂＋收最高隔夜跳空收割多(隔早08:45開盤平)",
        "run": lambda: sim_1326_pre_gap_breakout(panel, day_sessions, night_full, r2_cond(0.80), "next_0845", 0.60, 2.0),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_1326_pre_gap_breakout(panel, day_sessions, night_full, r2_cond(pt), "next_0845", sm, 2.0)[0]])
            for pt in (0.75, 0.85) for sm in (0.51, 0.69)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_1326_pre_gap_breakout(
                panel, day_sessions, night_full,
                (panel["cl_1325"] + rng.normal(0, cl_std, len(panel)) > panel["prev_10d_hi"])
                & (panel["pos_1325"] >= pos_t if False else (panel["pos_1325"] >= 0.80)) & (panel["cl_1325"] > panel["ma20"]),
                "next_0845", 0.60, 2.0
            )[0]])
            for _ in range(150)
        ],
    })

    # R3: 15:15 夜盤進場 — 收盤破 5 日高 ＋ TXO 莊家軋空(P/C乖離>0 & VIX未升) 跨夜突破多
    r3_cond = lambda pc_t=0.0: (
        (panel["d_cl"] > panel["prev_5d_cl_hi"])
        & (panel["d_cl"] > panel["ma20"])
        & (panel["txo_pc_bias20"] > pc_t)
        & (panel["txo_vix_chg"] <= 0.5)
    )
    specs.append({
        "name": "R3｜15:15進場・破5日收盤高＋TXO莊家軋空跨夜多(免付08:45跳空稅・隔日13:30平)",
        "run": lambda: sim_1515_chip_confirmed_breakout(panel, night_from_1515, day_sessions, overnight_before, r3_cond(0.0), 1, 0.60, 2.0),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_1515_chip_confirmed_breakout(panel, night_from_1515, day_sessions, overnight_before, r3_cond(pt), 1, sm, 2.0)[0]])
            for pt in (-0.8, 0.8) for sm in (0.51, 0.69)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_1515_chip_confirmed_breakout(
                panel, night_from_1515, day_sessions, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_5d_cl_hi"])
                & (panel["d_cl"] > panel["ma20"])
                & (panel["txo_pc_bias20"] + rng.normal(0, pc_std, len(panel)) > 0.0)
                & (panel["txo_vix_chg"] <= 0.5),
                1, 0.60, 2.0
            )[0]])
            for _ in range(150)
        ],
    })

    # R4: 15:15 夜盤進場 — 收盤破 10 日高 ＋ 外資買超助推(≥50億) 3日短波段突破多
    r4_cond = lambda f_t=50.0: (
        (panel["d_cl"] > panel["prev_10d_cl_hi"])
        & (panel["d_cl"] > panel["ma20"])
        & (panel["f_yi"] >= f_t)
        & (panel["bias20"] <= 6.0)
    )
    specs.append({
        "name": "R4｜15:15進場・破10日收盤高＋外資助推(≥50億)3日波段突破多(2.5R箱型鎖利)",
        "run": lambda: sim_1515_chip_confirmed_breakout(panel, night_from_1515, day_sessions, overnight_before, r4_cond(50.0), 3, 0.70, 2.5),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_1515_chip_confirmed_breakout(panel, night_from_1515, day_sessions, overnight_before, r4_cond(ft), 3, sm, 2.5)[0]])
            for ft in (40.0, 60.0) for sm in (0.60, 0.80)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_1515_chip_confirmed_breakout(
                panel, night_from_1515, day_sessions, overnight_before,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_10d_cl_hi"])
                & (panel["d_cl"] > panel["ma20"])
                & (panel["f_yi"] + rng.normal(0, f_std, len(panel)) >= 50.0)
                & (panel["bias20"] <= 6.0),
                3, 0.70, 2.5
            )[0]])
            for _ in range(150)
        ],
    })

    # R5: 08:45 進場『嚴格跳空上限防追高 (Gap <= 0.35*Parkinson5)』＋ 破5日高&TXO軋空當沖多
    r5_cond = lambda: (
        (panel["d_cl"] > panel["prev_5d_hi"])
        & (panel["d_cl"] > panel["ma20"])
        & (panel["txo_pc_bias20"] > 0.0)
    )
    specs.append({
        "name": "R5｜08:45防追高跳空限制(Gap≤0.35P5)＋昨破5日高TXO順勢當沖多(13:30平)",
        "run": lambda: sim_0845_gap_capped_breakout(panel, day_sessions, r5_cond(), 0.35, 0.55, 1.8),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_0845_gap_capped_breakout(panel, day_sessions, r5_cond(), gp, sm, 1.8)[0]])
            for gp in (0.30, 0.40) for sm in (0.47, 0.63)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_0845_gap_capped_breakout(
                panel, day_sessions,
                (panel["d_cl"] + rng.normal(0, cl_std, len(panel)) > panel["prev_5d_hi"])
                & (panel["d_cl"] > panel["ma20"])
                & (panel["txo_pc_bias20"] + rng.normal(0, pc_std, len(panel)) > 0.0),
                0.35, 0.55, 1.8
            )[0]])
            for _ in range(150)
        ],
    })

    # R6: 09:31 日內『突破過去3日最高價 ＋ 6大電子現貨廣度共振擴散』突破多
    specs.append({
        "name": "R6｜09:31盤中突破過去3日箱頂＋6大電子廣度共振(≥+0.25%)當沖多(1.8R)",
        "run": lambda: sim_0931_multiday_breadth_breakout(panel, day_sessions, 3, 0.25, 0.55, 1.8),
        "nb": lambda: [
            _calc_pf([t["r6"] for t in sim_0931_multiday_breadth_breakout(panel, day_sessions, 3, tt, sm, 1.8)[0]])
            for tt in (0.20, 0.30) for sm in (0.47, 0.63)
        ],
        "noise": lambda: [
            _calc_pf([t["r6"] for t in sim_0931_multiday_breadth_breakout(
                panel, day_sessions, 3, float(0.25 + rng.normal(0, 0.03)), 0.55, 1.8
            )[0]])
            for _ in range(120)
        ],
    })

    sec_overview = [
        f"🔥 <b>【台指突破 Round 2 調優：搶隔夜跳空前卡位(13:26/15:15) ＆ 防追高突破】</b>（{today_str}）",
        "💡 針對 R1 診斷修正：避開 T+1 08:45 隔夜跳空追高稅，改於 13:26 尾盤或 15:15 籌碼確認後直接卡位，並加入 1.8R~2.5R 目標鎖利消除單一極端大單依賴",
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
        if info["pf6"] >= 1.25 and info["oos_pf"] >= 1.15 and info["pf12"] >= 1.10 and info["n"] >= 18:
            qualified_audits.append(bundle)
        if fallback_best is None or info["pf6"] > fallback_best[0]["pf6"]:
            fallback_best = bundle

    sec_audits = ["━━━━━━━━━━━━━━━━━━", "🏛️ <b>【Round 2 自營商五關 ＋ 5,000次同風控隨機進場蒙地卡羅審計】</b>"]
    targets = qualified_audits if qualified_audits else ([fallback_best] if (fallback_best and fallback_best[0]["pf6"] >= 1.15) else [])

    if not targets:
        sec_audits.append("ℹ️ 本批無策略跨過五關送審門檻（R-PF ≥ 1.15）。")
    else:
        for info, sp, trs, v_pool in targets:
            sec_audits.extend(audit_five_gates(sp["name"], trs, v_pool, sp["nb"], sp["noise"], rng))

    send_chunked_telegram([sec_overview, sec_audits])


if __name__ == "__main__":
    main()
