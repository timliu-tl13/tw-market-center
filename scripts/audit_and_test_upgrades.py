import os
import sys
import json
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    build_futures_dataset,
    calc_futures_trade_pnl,
    send_telegram_text,
    TX_1M_CACHE_PATH,
    DASHBOARD_DATA_PATH
)
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade
)
from quant_upgrades import calc_parkinson_range_pts

STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
BLACK_K_HIST_PATH = "public/black_k_history.json"
CERT_OUT_PATH = "public/strategy_certification_report.json"

MC_PERMUTATIONS = 5000
MC_BOOTSTRAPS = 5000
MC_JITTER_RUNS = 500
BLOCK_LEN_TRADES = 3
PORTFOLIO_BLOCK_DAYS = 10


def _calc_pf(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    gw = float(a[a > 0].sum())
    gl = float(np.abs(a[a < 0].sum()))
    if gl > 1e-9:
        return round(gw / gl, 2)
    return 9.99 if gw > 0 else 0.0


def _circular_block_bootstrap_mdd(eq_arr, block_len, n_iter, target_len, rng):
    """環狀區塊重抽蒙地卡羅（Moving Block Bootstrap）：保留波動與連續虧損群聚效應"""
    n = len(eq_arr)
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0
    b = max(1, min(block_len, n))
    n_blocks = int(np.ceil(target_len / float(b)))
    starts = rng.integers(0, n, size=(n_iter, n_blocks))
    offsets = np.arange(b)[None, None, :]
    idx = ((starts[:, :, None] + offsets) % n).reshape(n_iter, -1)[:, :target_len]

    paths = eq_arr[idx]
    cum = np.cumsum(paths, axis=1)
    with_zero = np.hstack([np.zeros((n_iter, 1)), cum])
    peaks = np.maximum.accumulate(with_zero, axis=1)
    mdds = np.max(peaks - with_zero, axis=1)

    mc95_mdd = round(float(np.percentile(mdds, 95)), 2)
    mc99_mdd = round(float(np.percentile(mdds, 99)), 2)
    pos_rate = round(float((cum[:, -1] > 0.0).mean() * 100.0), 1)
    med_ret = round(float(np.median(cum[:, -1])), 1)
    return mc95_mdd, mc99_mdd, pos_rate, med_ret


def evaluate_prop_5_gates(
    strat_id,
    strat_name,
    window_note,
    is_multi_year,
    trade_r_arr,
    stress_r_arr,
    daily_eq_df,
    plateau_r_list,
    uncond_pool_r,
    jitter_pf_arr,
    rng
):
    """
    自營商級五關＋三重蒙地卡羅認證核心：
    - trade_r_arr: 逐筆基準報酬（R 倍數或淨 %），用於 G1 盲測、G2 去極端值、G4 隨機進場置換檢定
    - stress_r_arr: 雙倍滑價逐筆報酬，用於 G2 摩擦壓測
    - daily_eq_df: ['date', 'eq_pct'] 逐日帳戶淨值影響，用於 G5 區塊重抽連輸回撤壓測
    - plateau_r_list: [sig_tight, sig_loose, sl_tight, sl_loose] 二維鄰域 4 組報酬陣列
    - jitter_pf_arr: 500 次盤中報價微擾雜訊之 PF 分佈
    """
    r_arr = np.asarray(trade_r_arr, dtype=float)
    s_arr = np.asarray(stress_r_arr, dtype=float)
    n_tr = len(r_arr)
    if n_tr < 10 or daily_eq_df.empty:
        return {
            "id": strat_id, "name": strat_name, "passed_gates": 0,
            "summary": f"⚠️ [{strat_id}] {strat_name}：樣本不足 ({n_tr}筆)，跳過五關檢定。"
        }

    base_pf = _calc_pf(r_arr)
    base_wr = round(float((r_arr > 0).mean() * 100.0), 1)

    eq_sorted = daily_eq_df.sort_values("date")["eq_pct"].to_numpy(dtype=float)
    cum_eq = np.insert(np.cumsum(eq_sorted), 0, 0.0)
    act_eq_mdd = round(float(np.max(np.maximum.accumulate(cum_eq) - cum_eq)), 2)

    # ---------------- G1: 時序盲測 (60/40) ＋ 前中後 3 分段存活率 ----------------
    sp = max(4, int(n_tr * 0.60))
    r_is, r_oos = r_arr[:sp], r_arr[sp:]
    pf_oos = _calc_pf(r_oos)
    terciles = np.array_split(r_arr, 3)
    pos_terciles = sum(1 for tc in terciles if len(tc) > 0 and float(tc.sum()) > 0.0)
    g1_pass = (float(r_is.sum()) > 0.0) and (float(r_oos.sum()) > 0.0) and (pf_oos >= 1.15) and (pos_terciles >= 2)

    # ---------------- G2: 去極端暴利單 (剃除 Top 5% 最少2筆) ＋ 雙倍滑價 ----------------
    k_cut = max(2, int(np.ceil(n_tr * 0.05)))
    sorted_r = np.sort(r_arr)
    censored_r = sorted_r[:-k_cut] if len(sorted_r) > k_cut + 3 else sorted_r[:-1]
    pf_ex_outlier = _calc_pf(censored_r)
    pf_2x_cost = _calc_pf(s_arr)
    g2_pass = (float(censored_r.sum()) > 0.0) and (pf_ex_outlier >= 1.05) and (float(s_arr.sum()) > 0.0) and (pf_2x_cost >= 1.10)

    # ---------------- G3: 2D 參數高原 (訊號±15% × 停損±15% 共 4 組) ----------------
    p_pfs = [_calc_pf(x) for x in plateau_r_list if len(x) >= 5]
    all_4_positive = (len(p_pfs) == 4) and all(pf > 1.0 for pf in p_pfs)
    med_plateau_pf = round(float(np.median(p_pfs)), 2) if p_pfs else 0.0
    min_plateau_pf = round(float(np.min(p_pfs)), 2) if p_pfs else 0.0
    g3_pass = all_4_positive and (med_plateau_pf >= 1.15)

    # ---------------- G4: 蒙地卡羅 I — 5,000 次同風控隨機進場置換 ----------------
    pool_a = np.asarray(uncond_pool_r, dtype=float)
    pool_a = pool_a[np.isfinite(pool_a)]
    obs_sum = float(r_arr.sum())
    if len(pool_a) > n_tr + 5:
        rand_sums = np.empty(MC_PERMUTATIONS, dtype=float)
        for i in range(MC_PERMUTATIONS):
            rand_sums[i] = float(rng.choice(pool_a, size=n_tr, replace=False).sum())
        p_val = round(float((np.sum(rand_sums >= obs_sum) + 1) / (MC_PERMUTATIONS + 1)), 4)
    else:
        p_val = 0.50
    g4_pass = (p_val <= 0.05)

    # ---------------- G5: 蒙地卡羅 II & III — 區塊重抽回撤 ＋ 報價微擾雜訊 ----------------
    mc95_mdd, mc99_mdd, mc_pos_rate, _ = _circular_block_bootstrap_mdd(
        eq_sorted, block_len=BLOCK_LEN_TRADES, n_iter=MC_BOOTSTRAPS, target_len=len(eq_sorted), rng=rng
    )
    j_arr = np.asarray(jitter_pf_arr, dtype=float)
    jitter_p05_pf = round(float(np.percentile(j_arr, 5)), 2) if len(j_arr) > 0 else 0.0
    g5_boot_ok = (mc95_mdd <= 8.0) and (mc99_mdd <= 12.0) and (mc_pos_rate >= 90.0)
    g5_jit_ok = (jitter_p05_pf >= 1.05)
    g5_pass = g5_boot_ok and g5_jit_ok

    gates = [g1_pass, g2_pass, g3_pass, g4_pass, g5_pass]
    passed_cnt = int(sum(gates))

    if passed_cnt == 5 and is_multi_year:
        verdict = "🏆 5/5 認證主力(AA可配)"
    elif passed_cnt == 5 and (not is_multi_year):
        verdict = "🔥 5/5 通過(未滿1年・限B級)"
    elif passed_cnt == 4:
        verdict = "✅ 4/5 準主力(B~AA級)"
    elif passed_cnt == 3:
        verdict = "🟡 3/5 留校輕倉(限B級0.5%)"
    else:
        verdict = f"⚠️ {passed_cnt}/5 建議降級或淘汰"

    text_block = (
        f"• <b>[{strat_id}] {strat_name}</b>｜<b>{verdict}</b>\n"
        f"  ├ 基準({window_note})：{n_tr}筆｜勝率 {base_wr}%｜PF <b>{base_pf}</b>｜實測淨值MDD -{act_eq_mdd}%\n"
        f"  ├ G1時序({'✅' if g1_pass else '❌'} OOS-PF {pf_oos} / 分段{pos_terciles}/3正)｜"
        f"G2去極值&2x滑價({'✅' if g2_pass else '❌'} 去Top{k_cut}PF {pf_ex_outlier} / 雙倍成本PF {pf_2x_cost})\n"
        f"  ├ G3二維高原({'✅' if g3_pass else '❌'} 中位PF {med_plateau_pf} / 最差{min_plateau_pf})｜"
        f"G4隨機置換MC({'✅' if g4_pass else '❌'} p={p_val:.4f})\n"
        f"  └ G5區塊&雜訊MC({'✅' if g5_pass else '❌'} MC95 -{mc95_mdd}% / MC99 -{mc99_mdd}% / 勝徑{mc_pos_rate}% / 雜訊P05-PF {jitter_p05_pf})"
    )

    return {
        "id": strat_id,
        "name": strat_name,
        "window": window_note,
        "is_multi_year": is_multi_year,
        "trades": n_tr,
        "base_pf": base_pf,
        "oos_pf": pf_oos,
        "ex_outlier_pf": pf_ex_outlier,
        "stress_2x_pf": pf_2x_cost,
        "plateau_med_pf": med_plateau_pf,
        "mc_perm_p": p_val,
        "mc95_mdd_pct": mc95_mdd,
        "mc99_mdd_pct": mc99_mdd,
        "jitter_p05_pf": jitter_p05_pf,
        "passed_gates": passed_cnt,
        "verdict": verdict,
        "daily_eq": daily_eq_df[["date", "eq_pct"]].copy(),
        "summary": text_block
    }


def _run_jitter_pf_trials(df_work, r_col, mask_fn, noisy_cols, n_runs, rng, top_k_per_date=None):
    """對市場特徵欄位注入 8% 標準差高斯微擾雜訊重跑 500 次，檢驗報價滑動敏感度"""
    stds = {c: float(df_work[c].std(ddof=1) or 1e-6) * 0.08 for c in noisy_cols}
    base_arrays = {c: df_work[c].to_numpy(dtype=float) for c in noisy_cols}
    r_vals = df_work[r_col].to_numpy(dtype=float)
    dates_arr = df_work["date"].to_numpy() if top_k_per_date else None
    n_rows = len(df_work)

    pfs = []
    for _ in range(n_runs):
        noisy_env = {c: base_arrays[c] + rng.normal(0.0, stds[c], size=n_rows) for c in noisy_cols}
        mask = mask_fn(noisy_env, df_work)
        if not np.any(mask):
            pfs.append(0.0)
            continue
        if top_k_per_date is None:
            pfs.append(_calc_pf(r_vals[mask]))
        else:
            # df_work 已預先按 [date, vol_share desc] 排序，直接取每日頭 K 筆
            sel_dates = dates_arr[mask]
            sel_r = r_vals[mask]
            keep = np.ones(len(sel_r), dtype=bool)
            cur_d = None
            cnt = 0
            for idx_i, d_v in enumerate(sel_dates):
                if d_v != cur_d:
                    cur_d = d_v
                    cnt = 1
                else:
                    cnt += 1
                    if cnt > top_k_per_date:
                        keep[idx_i] = False
            pfs.append(_calc_pf(sel_r[keep]))
    return np.asarray(pfs, dtype=float)


def audit_intraday_tx_strategies(rng):
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return []

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_day_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    snap_rows = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 80:
            continue
        op = float(g.iloc[0]["open"])
        g30 = g[g["t5"] <= "09:30"]
        if op <= 0 or g30.empty:
            continue
        p30 = float(g30.iloc[-1]["close"])
        hi30, lo30 = float(g30["max"].max()), float(g30["min"].min())
        pos30 = (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5
        snap_rows.append({
            "date": str(d), "d_high": float(g["max"].max()),
            "d_low": float(g["min"].min()), "d_close": float(g.iloc[-1]["close"]), "pos30": pos30
        })

    base_df = pd.DataFrame(snap_rows).sort_values("date").reset_index(drop=True)
    highs, lows, closes = base_df["d_high"].to_numpy(float), base_df["d_low"].to_numpy(float), base_df["d_close"].to_numpy(float)
    park_list = [np.nan] + [
        calc_parkinson_range_pts(highs[max(0, i - 5):i], lows[max(0, i - 5):i], closes[max(0, i - 5):i], window=5)
        for i in range(1, len(base_df))
    ]
    base_df["prev_park5_pts"] = park_list

    feat_df = pd.read_parquet(INTRADAY_FEAT_PATH)
    feat_df["date"] = feat_df["date"].astype(str).str.slice(0, 10)
    df = base_df.merge(feat_df, on="date", how="inner").sort_values("date").reset_index(drop=True)
    df["prev_park5_pts"] = df["prev_park5_pts"].fillna(df["prev_atr3_pts"])
    df["weekday"] = pd.to_datetime(df["date"]).dt.weekday
    win_txt = f"3年1m {df['date'].iloc[0][:7]}~{df['date'].iloc[-1][:7]}"

    def _sim_series(entry_t, exit_t, direction, use_park, sl_mult, tp_r):
        r6_map, r12_map = {}, {}
        for _, r in df.iterrows():
            d = str(r["date"])
            tx_g = tx_day_groups.get(d)
            if tx_g is None:
                continue
            v_ref = float(r["prev_park5_pts"]) if use_park else float(r["prev_atr3_pts"])
            sl = float(np.clip(v_ref * sl_mult, 70.0, 900.0))
            tp = (sl * tp_r) if tp_r is not None else None
            res = simulate_tx_1m_intraday_trade(tx_g, entry_t, direction, sl_pts=sl, tp_pts=tp, exit_time_str=exit_t, cost_pts=0.0)
            if res:
                raw_p = float(res["net_pts"])
                r6_map[d] = (raw_p - 6.0) / sl
                r12_map[d] = (raw_p - 12.0) / sl
        return r6_map, r12_map

    specs = [
        {
            "id": "I2b", "name": "09:15 開高台積翻黑空 (Parkinson・週三休)", "risk_pct": 1.0,
            "entry": "09:16", "exit": "13:30", "dir": "short", "park": True, "sl_m": 0.55, "tp_r": 1.5,
            "pool_q": "weekday != 2",
            "base_q": "(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (weekday != 2)",
            "tight_q": "(tx_gap_pct >= 0.175) & (s15_tsmc_ret <= -0.04) & (s15_tech_bk >= 0.65) & (weekday != 2)",
            "loose_q": "(tx_gap_pct >= 0.125) & (s15_tsmc_ret <= 0.04) & (s15_tech_bk >= 0.50) & (weekday != 2)",
            "noisy_cols": ["tx_gap_pct", "s15_tsmc_ret", "s15_tech_bk"],
            "jitter_fn": lambda e, w: (e["tx_gap_pct"] >= 0.15) & (e["s15_tsmc_ret"] <= 0.0) & (e["s15_tech_bk"] >= 0.65) & (w["weekday"].to_numpy() != 2),
        },
        {
            "id": "I6", "name": "09:30 平開強電子擴散多 (Parkinson 1.5R)", "risk_pct": 0.5,
            "entry": "09:31", "exit": "13:30", "dir": "long", "park": True, "sl_m": 0.55, "tp_r": 1.5,
            "pool_q": "date.notna()",
            "base_q": "(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.80) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.25)",
            "tight_q": "(tx_gap_pct > -0.21) & (tx_gap_pct <= 0.68) & (pos30 >= 0.70) & (s30_tech_ret >= 0.40) & (s30_core_bk <= 0.21)",
            "loose_q": "(tx_gap_pct > -0.29) & (tx_gap_pct <= 0.92) & (pos30 >= 0.58) & (s30_tech_ret >= 0.30) & (s30_core_bk <= 0.30)",
            "noisy_cols": ["tx_gap_pct", "pos30", "s30_tech_ret", "s30_core_bk"],
            "jitter_fn": lambda e, w: (e["tx_gap_pct"] > -0.25) & (e["tx_gap_pct"] <= 0.80) & (e["pos30"] >= 0.65) & (e["s30_tech_ret"] >= 0.35) & (e["s30_core_bk"] <= 0.25),
        },
        {
            "id": "I5", "name": "09:30 開低電金翻紅多 (11:30快閃)", "risk_pct": 0.5,
            "entry": "09:31", "exit": "11:30", "dir": "long", "park": False, "sl_m": 0.60, "tp_r": None,
            "pool_q": "date.notna()",
            "base_q": "(tx_gap_pct <= -0.25) & (s30_core_bk <= 0.30) & (s30_tech_ret >= 0.30)",
            "tight_q": "(tx_gap_pct <= -0.29) & (s30_core_bk <= 0.25) & (s30_tech_ret >= 0.35)",
            "loose_q": "(tx_gap_pct <= -0.21) & (s30_core_bk <= 0.35) & (s30_tech_ret >= 0.25)",
            "noisy_cols": ["tx_gap_pct", "s30_core_bk", "s30_tech_ret"],
            "jitter_fn": lambda e, w: (e["tx_gap_pct"] <= -0.25) & (e["s30_core_bk"] <= 0.30) & (e["s30_tech_ret"] >= 0.30),
        }
    ]

    out = []
    for sp in specs:
        r6_base, r12_base = _sim_series(sp["entry"], sp["exit"], sp["dir"], sp["park"], sp["sl_m"], sp["tp_r"])
        r6_sl_t, _ = _sim_series(sp["entry"], sp["exit"], sp["dir"], sp["park"], sp["sl_m"] * 0.85, sp["tp_r"])
        r6_sl_l, _ = _sim_series(sp["entry"], sp["exit"], sp["dir"], sp["park"], sp["sl_m"] * 1.15, sp["tp_r"])

        w = df[df["date"].isin(r6_base.keys())].copy()
        w["r6"] = w["date"].map(r6_base)
        w["r12"] = w["date"].map(r12_base)
        w["r6_slt"] = w["date"].map(r6_sl_t)
        w["r6_sll"] = w["date"].map(r6_sl_l)

        m_b = w.eval(sp["base_q"], engine="python").fillna(False)
        m_t = w.eval(sp["tight_q"], engine="python").fillna(False)
        m_l = w.eval(sp["loose_q"], engine="python").fillna(False)
        m_pool = w.eval(sp["pool_q"], engine="python").fillna(False)

        sub_b = w[m_b].copy()
        sub_b["eq_pct"] = sub_b["r6"] * sp["risk_pct"]

        jit_pfs = _run_jitter_pf_trials(w, "r6", sp["jitter_fn"], sp["noisy_cols"], MC_JITTER_RUNS, rng)

        out.append(evaluate_prop_5_gates(
            sp["id"], sp["name"], win_txt, True,
            sub_b["r6"].to_numpy(),
            sub_b["r12"].to_numpy(),
            sub_b[["date", "eq_pct"]],
            [w[m_t]["r6"].to_numpy(), w[m_l]["r6"].to_numpy(), sub_b["r6_slt"].dropna().to_numpy(), sub_b["r6_sll"].dropna().to_numpy()],
            w[m_pool]["r6"].to_numpy(),
            jit_pfs, rng
        ))
    return out


def audit_daily_tx_strategies(start_5y, today_str, rng):
    df, _ = build_futures_dataset(start_5y, today_str)
    if df.empty:
        return []

    df = df.sort_values("date").reset_index(drop=True)
    dt_f = pd.to_datetime(df["date"])
    nxt_f = dt_f.shift(-1)
    df["next_is_3rd_wed"] = ((nxt_f.dt.weekday == 2) & (nxt_f.dt.day >= 15) & (nxt_f.dt.day <= 21)).fillna(False).astype(int)

    specs = [
        {
            "id": "S7", "name": "法人賣超正價差空 (TXO濾網・08:45進)", "is_long": False, "risk_pct": 1.0,
            "pool_q": "txo_pc_bias20.notna() & fwd_1d_dayopen_pts.notna()",
            "base_q": "(inst_total_yi < -100) & (basis_pct > 0.25) & (txo_pc_bias20 < 0)",
            "tight_q": "(inst_total_yi < -115) & (basis_pct > 0.29) & (txo_pc_bias20 < -1.0)",
            "loose_q": "(inst_total_yi < -85) & (basis_pct > 0.21) & (txo_pc_bias20 < 1.0)",
            "noisy_cols": ["inst_total_yi", "basis_pct", "txo_pc_bias20"],
            "jitter_fn": lambda e, w: (e["inst_total_yi"] < -100.0) & (e["basis_pct"] > 0.25) & (e["txo_pc_bias20"] < 0.0),
        },
        {
            "id": "S8", "name": "月結算日偏多順勢 (08:45進)", "is_long": True, "risk_pct": 1.0,
            "pool_q": "fwd_1d_dayopen_pts.notna()",
            "base_q": "(next_is_3rd_wed == 1) & (bias_ma20 > 0.0) & (foreign_yi > 0.0)",
            "tight_q": "(next_is_3rd_wed == 1) & (bias_ma20 > 0.35) & (foreign_yi > 12.0)",
            "loose_q": "(next_is_3rd_wed == 1) & (bias_ma20 > -0.35) & (foreign_yi > -12.0)",
            "noisy_cols": ["bias_ma20", "foreign_yi"],
            "jitter_fn": lambda e, w: (w["next_is_3rd_wed"].to_numpy() == 1) & (e["bias_ma20"] > 0.0) & (e["foreign_yi"] > 0.0),
        }
    ]

    out = []
    for sp in specs:
        pool = df[df.eval(sp["pool_q"], engine="python").fillna(False)].copy()
        if pool.empty:
            continue

        def _calc_r(mult, cost_p):
            sl_s = (pool["atr3_pts"] * mult).clip(lower=80.0, upper=500.0)
            pts = calc_futures_trade_pnl(
                pool, 1, is_long=sp["is_long"], dyn_sl_series=sl_s,
                use_intraday=False, use_day_open=True, cost_pts=cost_p, use_trailing=True
            )
            return pts.to_numpy(dtype=float) / sl_s.to_numpy(dtype=float)

        pool["r6"] = _calc_r(0.60, 6.0)
        pool["r12"] = _calc_r(0.60, 12.0)
        pool["r6_slt"] = _calc_r(0.60 * 0.85, 6.0)
        pool["r6_sll"] = _calc_r(0.60 * 1.15, 6.0)
        win_txt = f"5年日K {pool['date'].iloc[0][:7]}~{pool['date'].iloc[-1][:7]}"

        m_b = pool.eval(sp["base_q"], engine="python").fillna(False)
        m_t = pool.eval(sp["tight_q"], engine="python").fillna(False)
        m_l = pool.eval(sp["loose_q"], engine="python").fillna(False)

        sub_b = pool[m_b].copy()
        sub_b["eq_pct"] = sub_b["r6"] * sp["risk_pct"]
        jit_pfs = _run_jitter_pf_trials(pool, "r6", sp["jitter_fn"], sp["noisy_cols"], MC_JITTER_RUNS, rng)

        out.append(evaluate_prop_5_gates(
            sp["id"], sp["name"], win_txt, True,
            sub_b["r6"].to_numpy(),
            sub_b["r12"].to_numpy(),
            sub_b[["date", "eq_pct"]],
            [pool[m_t]["r6"].to_numpy(), pool[m_l]["r6"].to_numpy(), sub_b["r6_slt"].to_numpy(), sub_b["r6_sll"].to_numpy()],
            pool["r6"].to_numpy(),
            jit_pfs, rng
        ))
    return out


def audit_s2_stock_5m_strategy(rng):
    files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet"))) + sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    if not files:
        return None

    df = pd.concat([pd.read_parquet(fp) for fp in files], ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    df = df[(df["code"].str.len() == 4) & df["code"].str.isdigit() & (~df["code"].str.startswith(("00", "28", "58", "60")))].copy()
    df = df.drop_duplicates(["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)

    daily = df.groupby(["code", "date"], as_index=False).agg(
        d_open=("open", "first"), d_close=("close", "last"), d_vol=("volume", "sum")
    ).sort_values(["code", "date"]).reset_index(drop=True)
    daily["prev_c"] = daily.groupby("code")["d_close"].shift(1)
    daily["prev2_c"] = daily.groupby("code")["d_close"].shift(2)
    daily["prev_vol"] = daily.groupby("code")["d_vol"].shift(1)
    daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
    daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]

    # 對照母體池：全市場前日上漲 ≥3.5%、成交≥8千萬且隔早開高 ≥0.5% 之強勢開高股於 09:15 放空
    liquid_hot = daily[
        (daily["prev_c"] >= 15.0) & (daily["prev_amt"] >= 8e7)
        & (daily["prev_vol"] > 0) & (daily["prev_ret"] >= 3.5)
    ].copy()

    df_hot = df[df["code"].isin(liquid_hot["code"].unique())].copy()
    df_hot["tp_v"] = ((df_hot["high"].astype(float) + df_hot["low"].astype(float) + df_hot["close"].astype(float)) / 3.0) * df_hot["volume"].astype(float)

    s15 = df_hot[df_hot["time"] <= "09:10"].groupby(["code", "date"], as_index=False).agg(
        op0900=("open", "first"), hi15=("high", "max"), lo15=("low", "min"),
        cl15=("close", "last"), vol15=("volume", "sum"), pv15=("tp_v", "sum")
    )
    s15["vwap15"] = s15["pv15"] / s15["vol15"].replace(0, np.nan)
    m15 = liquid_hot.merge(s15, on=["code", "date"], how="inner")
    m15["gap_pct"] = (m15["op0900"] - m15["prev_c"]) / m15["prev_c"] * 100.0
    m15["vol_share"] = m15["vol15"] / m15["prev_vol"]
    m15["diff_vwap_pct"] = (m15["cl15"] - m15["vwap15"]) / m15["vwap15"] * 100.0
    m15["diff_open_pct"] = (m15["cl15"] - m15["op0900"]) / m15["op0900"] * 100.0
    pool = m15[m15["gap_pct"] >= 0.5].copy()
    if pool.empty:
        return None

    pool["cd_key"] = pool["code"] + "_" + pool["date"]
    sub_5m = df_hot[(df_hot["time"] >= "09:15") & (df_hot["time"] <= "13:20")].copy()
    sub_5m["cd_key"] = sub_5m["code"] + "_" + sub_5m["date"]
    sub_5m = sub_5m[sub_5m["cd_key"].isin(set(pool["cd_key"].tolist()))]
    bar_groups = {k: g for k, g in sub_5m.groupby("cd_key", sort=False)}

    raw_b, raw_slt, raw_sll = {}, {}, {}
    for _, r in pool.iterrows():
        k = r["cd_key"]
        bars = bar_groups.get(k)
        if bars is None or len(bars) < 3 or str(bars.iloc[0]["time"]) != "09:15":
            continue
        ep = float(bars.iloc[0]["open"])
        pc = float(r["prev_c"])
        if ep <= pc * 0.985 or ep >= pc * 1.090:
            continue
        hi15 = float(r["hi15"])
        lu_p = pc * 1.098
        hi_arr = bars["high"].to_numpy(dtype=float)
        cl_end = float(bars["close"].iloc[-1])

        def _sim_one_sl(cap_m, hi_buf, min_m):
            sl_p = min(ep * cap_m, max(hi15 * hi_buf, ep * min_m))
            for hb in hi_arr:
                if hb >= lu_p:
                    return -((lu_p - ep) / ep * 100.0 + 0.50)
                if hb >= sl_p:
                    return -((sl_p - ep) / ep * 100.0)
            return (ep - cl_end) / ep * 100.0

        raw_b[k] = _sim_one_sl(1.045, 1.008, 1.015)
        raw_slt[k] = _sim_one_sl(1.038, 1.005, 1.012)
        raw_sll[k] = _sim_one_sl(1.052, 1.011, 1.018)

    pool = pool[pool["cd_key"].isin(raw_b.keys())].sort_values(["date", "vol_share"], ascending=[True, False]).reset_index(drop=True)
    pool["net_30"] = pool["cd_key"].map(raw_b) - 0.30
    pool["net_50"] = pool["cd_key"].map(raw_b) - 0.50
    pool["net_slt"] = pool["cd_key"].map(raw_slt) - 0.30
    pool["net_sll"] = pool["cd_key"].map(raw_sll) - 0.30

    def _top3(expr):
        return pool[pool.eval(expr, engine="python").fillna(False)].groupby("date", sort=False).head(3).copy()

    p_base = _top3("(prev_ret >= 5.5) & (gap_pct >= 1.0) & (gap_pct <= 6.5) & (vol_share >= 0.20) & (diff_vwap_pct < 0.0) & (diff_open_pct < 0.0)").sort_values(["date", "code"])
    p_tight = _top3("(prev_ret >= 6.3) & (gap_pct >= 1.15) & (gap_pct <= 5.8) & (vol_share >= 0.23) & (diff_vwap_pct < -0.1) & (diff_open_pct < -0.1)")
    p_loose = _top3("(prev_ret >= 4.7) & (gap_pct >= 0.85) & (gap_pct <= 7.2) & (vol_share >= 0.17) & (diff_vwap_pct < 0.05) & (diff_open_pct < 0.05)")

    # 單檔配置 10 萬（佔 100 萬帳戶 10%，每日最多 3 檔）計算逐日淨值衝擊
    daily_eq = p_base.groupby("date", as_index=False).agg(
        eq_pct=("net_30", lambda s: float(s.sum()) * 0.10)
    )

    jit_fn = lambda e, w: (
        (e["prev_ret"] >= 5.5) & (e["gap_pct"] >= 1.0) & (e["gap_pct"] <= 6.5)
        & (e["vol_share"] >= 0.20) & (e["diff_vwap_pct"] < 0.0) & (e["diff_open_pct"] < 0.0)
    )
    jit_pfs = _run_jitter_pf_trials(
        pool, "net_30", jit_fn,
        ["prev_ret", "gap_pct", "vol_share", "diff_vwap_pct", "diff_open_pct"],
        MC_JITTER_RUNS, rng, top_k_per_date=3
    )

    n_days_cov = pool["date"].nunique()
    is_multi_yr = (n_days_cov >= 220)
    win_txt = f"{n_days_cov}日5m {pool['date'].min()[5:]}~{pool['date'].max()[5:]}"

    return evaluate_prop_5_gates(
        "S2", "隔日沖爆量破VWAP空 (09:15當沖)", win_txt, is_multi_yr,
        p_base["net_30"].to_numpy(),
        p_base["net_50"].to_numpy(),
        daily_eq,
        [p_tight["net_30"].to_numpy(), p_loose["net_30"].to_numpy(), p_base["net_slt"].to_numpy(), p_base["net_sll"].to_numpy()],
        pool["net_30"].to_numpy(),
        jit_pfs, rng
    )


def inspect_s1_live_oos_status():
    short_cnt, short_wr = 0, None
    if os.path.exists(DASHBOARD_DATA_PATH):
        try:
            with open(DASHBOARD_DATA_PATH, "r", encoding="utf-8") as f:
                pt = json.load(f).get("pick_tracker", {})
            short_cnt = int(pt.get("short_count", 0) or 0)
            short_wr = pt.get("short_win_rate")
        except Exception:
            pass

    hist_days = 0
    if os.path.exists(BLACK_K_HIST_PATH):
        try:
            with open(BLACK_K_HIST_PATH, "r", encoding="utf-8") as f:
                hist_days = len(json.load(f))
        except Exception:
            pass

    wr_txt = f"｜近期T+1勝率 {short_wr}%" if short_wr is not None else ""
    return (
        f"• <b>[S1] 隔日打黑K v5.0 (09:15無量誘多空)</b>｜<b>📋 樣本外前推考核制 (限B級0.5%)</b>\n"
        f"  └ 依賴每日 V7 券商分點家數差，無 5 年歷史分點庫可跑回測五關；已累積 {hist_days} 日晚間名單、T+1 樣本外追蹤 {short_cnt} 筆{wr_txt}（滿 30 筆實盤後檢核 PF≥1.20 決定留任）。"
    )


def run_prop_5_gate_certification():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261221)

    intra_res = audit_intraday_tx_strategies(rng)
    daily_res = audit_daily_tx_strategies(start_5y, today_str, rng)
    s2_res = audit_s2_stock_5m_strategy(rng)

    all_res = [*intra_res, *daily_res]
    if s2_res is not None:
        all_res.append(s2_res)

    lines = [
        f"🏛️ <b>【7大精銳・自營商級五關＋三重蒙地卡羅總體檢】</b>（{today_str}）",
        "🔬 G1時序盲測&分段｜G2去Top5%暴利&雙倍滑價｜G3訊號×停損2D高原｜G4隨機置換5千次(p≤0.05)｜G5區塊重抽5千次&報價雜訊5百次",
        "━━━━━━━━━━━━━━━━━━",
    ]
    for r in all_res:
        lines.append(r["summary"])
    lines.append(inspect_s1_live_oos_status())

    # 組合層級：對齊近 3 年完整交易日曆，以 10 個交易日(雙週)為區塊模擬 5,000 個「1年期(245日)實盤路徑」
    if os.path.exists(INTRADAY_FEAT_PATH):
        cal_dates = sorted(pd.read_parquet(INTRADAY_FEAT_PATH)["date"].astype(str).str.slice(0, 10).unique().tolist())
    else:
        cal_dates = []

    eq_frames = [r["daily_eq"].assign(_id=r["id"]) for r in all_res if "daily_eq" in r and not r["daily_eq"].empty]
    if eq_frames and len(cal_dates) >= 200:
        comb = pd.concat(eq_frames, ignore_index=True)
        comb = comb[comb["date"] >= cal_dates[0]]
        same_day_multi = int((comb.groupby("date")["_id"].nunique() >= 2).sum())

        full_cal_s = comb.groupby("date")["eq_pct"].sum().reindex(cal_dates, fill_value=0.0)
        arr_cal = full_cal_s.to_numpy(dtype=float)
        cum_3y = np.insert(np.cumsum(arr_cal), 0, 0.0)
        act_3y_mdd = round(float(np.max(np.maximum.accumulate(cum_3y) - cum_3y)), 2)

        ann_mc95_mdd, ann_mc99_mdd, ann_pos_pct, ann_med_ret = _circular_block_bootstrap_mdd(
            arr_cal, block_len=PORTFOLIO_BLOCK_DAYS, n_iter=MC_BOOTSTRAPS, target_len=245, rng=rng
        )
        lines.extend([
            "━━━━━━━━━━━━━━━━━━",
            f"🛡️ <b>【合體組合・雙週區塊蒙地卡羅 (5,000個模擬年度)】</b>（{cal_dates[0]}~{cal_dates[-1]} 共 {len(cal_dates)} 交易日）",
            f"• 3年歷史合體淨值累計：<b>{arr_cal.sum():+.1f}%</b>｜歷史合體最大回撤：<b>-{act_3y_mdd}%</b>（多策略同日觸發僅 {same_day_multi} 日）",
            f"• 模擬1年期中位數報酬：<b>{ann_med_ret:+.1f}%/年</b>｜年度獲利機率：<b>{ann_pos_pct}%</b>",
            f"• 年度極端回撤壓測：<b>MC-95% MDD -{ann_mc95_mdd}%</b>｜<b>MC-99% 尾端回撤 -{ann_mc99_mdd}%</b>"
        ])

    report_payload = {
        "updated_at": now_tw.strftime("%Y-%m-%d %H:%M"),
        "framework": "Prop-Desk 5-Gate + Triple Monte Carlo (5000 Perm / 5000 BlockBoot / 500 Jitter)",
        "results": [{k: v for k, v in r.items() if k not in ("daily_eq", "summary")} for r in all_res]
    }
    os.makedirs(os.path.dirname(CERT_OUT_PATH), exist_ok=True)
    with open(CERT_OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, ensure_ascii=False, indent=2)

    msg = "\n".join(lines)
    print(msg)
    send_telegram_text(msg, label="7大精銳自營商級五關與三重蒙地卡羅體檢")


if __name__ == "__main__":
    run_prop_5_gate_certification()
