import os
import sys
import subprocess
import warnings
from glob import glob
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# 若 Alpha Lab 環境尚未安裝 lightgbm / scikit-learn，自動靜默補裝（約 4~5 秒）
try:
    import lightgbm as lgb
except ImportError:
    print("📦 自動安裝 lightgbm / scikit-learn / scipy 供全週期機器學習盲測...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "lightgbm", "scikit-learn", "scipy"])
    import lightgbm as lgb

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from daily_alpha_lab import (
    sfloat,
    build_futures_dataset,
    safe_eval_condition,
    send_telegram_text,
    STOCK_CACHE_PATH,
    TX_1M_CACHE_PATH
)
from build_and_backtest_intraday_breadth import (
    INTRADAY_FEAT_PATH,
    _clean_tx_1m_frame,
    simulate_tx_1m_intraday_trade
)
from quant_upgrades import calc_parkinson_range_pts

DEALER_HEDGE_PATH = "data/dealer_hedging_5y.parquet"
STOCK_5M_DAILY_DIR = "data/stock_5m/daily"
STOCK_5M_MONTHLY_DIR = "data/stock_5m/monthly"
MC_PERMUTATIONS = 4000

LGB_SMALL_PARAMS = {
    "objective": "huber",
    "alpha": 1.0,
    "learning_rate": 0.035,
    "num_leaves": 4,
    "max_depth": 2,
    "min_child_samples": 22,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 2.0,
    "reg_lambda": 5.0,
    "n_estimators": 75,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

LGB_STOCK_PARAMS = {
    "objective": "huber",
    "alpha": 1.0,
    "learning_rate": 0.035,
    "num_leaves": 10,
    "max_depth": 3,
    "min_child_samples": 90,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.75,
    "reg_alpha": 3.0,
    "reg_lambda": 5.0,
    "n_estimators": 120,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

LGB_OLD_T20_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 12,
    "max_depth": 3,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_alpha": 3.0,
    "reg_lambda": 5.0,
    "n_estimators": 140,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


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


def _calc_mdd(arr):
    a = np.asarray(arr, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return 0.0
    cum = np.insert(np.cumsum(a), 0, 0.0)
    return round(float(np.max(np.maximum.accumulate(cum) - cum)), 2)


def _time_decay_weights(dates_series, ref_date_str, half_life_days=365.0, floor_w=0.25):
    ref_dt = pd.to_datetime(ref_date_str)
    days_ago = (ref_dt - pd.to_datetime(dates_series)).dt.days.clip(lower=0).to_numpy(float)
    return floor_w + (1.0 - floor_w) * np.exp(-np.log(2.0) * days_ago / half_life_days)


def send_chunked_telegram(sections):
    """按戰役區塊自動分則推播，避免超過 Telegram 單則字數上限截斷 HTML 標籤"""
    buf = []
    cur_len = 0
    part_idx = 1
    for sec in sections:
        sec_txt = "\n".join(sec)
        if cur_len + len(sec_txt) > 3400 and buf:
            txt = "\n".join(buf)
            print(txt)
            send_telegram_text(txt, label=f"全週期ML對決報告({part_idx})")
            part_idx += 1
            buf = [sec_txt]
            cur_len = len(sec_txt)
        else:
            buf.append(sec_txt)
            cur_len += len(sec_txt) + 2
    if buf:
        txt = "\n".join(buf)
        print(txt)
        send_telegram_text(txt, label=f"全週期ML對決報告({part_idx})")


# ==============================================================================
# 戰役一：研究員現貨多單護盾（台指波段大回檔空單：5年規則實測 ＋ 純ML盲測對決 ＋ 2026H2明細）
# ==============================================================================
def _identify_major_drawdown_episodes(df, dd_thresh_pct=-4.5, merge_gap_days=12):
    roll_hi20 = df["max"].rolling(20, min_periods=5).max()
    dd_pct = (df["min"] - roll_hi20) / roll_hi20 * 100.0
    hit_indices = np.where(dd_pct.to_numpy(float) <= dd_thresh_pct)[0]
    if len(hit_indices) == 0:
        return []

    clusters = []
    cur_s, cur_e = max(0, int(hit_indices[0]) - 4), int(hit_indices[0])
    for idx in hit_indices[1:]:
        idx_i = int(idx)
        if idx_i - cur_e <= merge_gap_days:
            cur_e = idx_i
        else:
            clusters.append((cur_s, cur_e))
            cur_s, cur_e = max(0, idx_i - 4), idx_i
    clusters.append((cur_s, cur_e))

    dates = df["date"].astype(str).to_numpy()
    hi_a, lo_a = df["max"].to_numpy(float), df["min"].to_numpy(float)
    eps = []
    for s_i, e_i in clusters:
        pk = float(np.max(hi_a[max(0, s_i - 10):e_i + 1]))
        tr = float(np.min(lo_a[s_i:e_i + 1]))
        eps.append({
            "start_idx": s_i, "end_idx": e_i,
            "start_date": dates[s_i], "end_date": dates[e_i],
            "drop_pts": int(round(tr - pk, 0)),
            "drop_pct": round((tr - pk) / pk * 100.0, 1),
        })
    return eps


def _precompute_hedge_short_outcomes(df, sl_mult=1.0, be_r=0.80, lock_trig_r=1.50, lock_keep_r=0.85, tp_r=2.30, max_hold=7, cost_pts=6.0):
    n = len(df)
    dates = df["date"].astype(str).to_numpy()
    op_full, hi_full, lo_full, cl_full = df["open"].to_numpy(float), df["max"].to_numpy(float), df["min"].to_numpy(float), df["close"].to_numpy(float)
    op_day, hi_day, lo_day = df["day_open"].to_numpy(float), df["day_max"].to_numpy(float), df["day_min"].to_numpy(float)
    ret_1d = df["ret_1d"].to_numpy(float)
    park5 = df["park5_pts"].to_numpy(float)

    outcomes = [None] * n
    for i in range(n - 2):
        en_idx = i + 1
        entry_p = op_day[en_idx]
        if entry_p <= 0 or not np.isfinite(park5[i]):
            continue
        init_sl = float(np.clip(park5[i] * sl_mult, 120.0, 750.0))
        tp_pts = init_sl * tp_r if tp_r is not None else None
        cur_sl = init_sl
        best_fav = 0.0
        v_bounce_next = False
        raw_pnl = None
        ex_idx = en_idx
        ex_reason = "到期平倉"

        last_j = min(i + max_hold, n - 1)
        for j in range(en_idx, last_j + 1):
            b_op = op_day[j] if j == en_idx else op_full[j]
            b_hi = hi_day[j] if j == en_idx else hi_full[j]
            b_lo = lo_day[j] if j == en_idx else lo_full[j]
            b_cl = cl_full[j]

            if v_bounce_next and j > en_idx:
                raw_pnl, ex_idx, ex_reason = (entry_p - b_op), j, "防V轉開盤補"
                break
            if j > en_idx:
                op_pnl = entry_p - b_op
                if op_pnl <= -cur_sl:
                    raw_pnl, ex_idx, ex_reason = op_pnl, j, ("跳空鎖利" if cur_sl < 0 else "跳空停損")
                    break
                if tp_pts is not None and op_pnl >= tp_pts:
                    raw_pnl, ex_idx, ex_reason = op_pnl, j, f"跳空{tp_r}R收割"
                    break

            if (entry_p - b_hi) <= -cur_sl:
                raw_pnl, ex_idx = -cur_sl, j
                ex_reason = "階梯鎖利" if cur_sl < -30 else ("保本護盾" if cur_sl < 0 else "觸硬停損")
                break

            fav_pnl = entry_p - b_lo
            if tp_pts is not None and fav_pnl >= tp_pts:
                raw_pnl, ex_idx, ex_reason = tp_pts, j, f"達{tp_r}R收割"
                break

            if fav_pnl > best_fav:
                best_fav = fav_pnl
            if best_fav >= init_sl * be_r:
                cur_sl = min(cur_sl, -25.0)
            if best_fav >= init_sl * lock_trig_r:
                cur_sl = min(cur_sl, -max(init_sl * lock_keep_r, best_fav - init_sl * 0.65))
            if (j - en_idx + 1) >= 2 and ret_1d[j] >= 1.40:
                v_bounce_next = True

            if j == last_j:
                raw_pnl, ex_idx, ex_reason = (entry_p - b_cl), j, f"滿{max_hold}日平倉"

        if raw_pnl is not None:
            net_6 = float(raw_pnl - cost_pts)
            outcomes[i] = {
                "sig_idx": i, "en_idx": en_idx, "ex_idx": ex_idx,
                "sig_date": dates[i], "entry_date": dates[en_idx], "exit_date": dates[ex_idx],
                "label_end_date": dates[min(i + max_hold, n - 1)],
                "hold_d": ex_idx - en_idx + 1, "entry_p": int(round(entry_p, 0)),
                "net_pts": round(net_6, 1), "r6": net_6 / init_sl,
                "reason": ex_reason,
            }
    return outcomes


def prepare_tx_daily_df(start_5y, today_str):
    df, _ = build_futures_dataset(start_5y, today_str)
    if df.empty:
        return df
    df = df.sort_values("date").reset_index(drop=True).copy()
    cl, hi, lo = df["close"].to_numpy(float), df["max"].to_numpy(float), df["min"].to_numpy(float)

    df["ma5"] = df["close"].rolling(5).mean()
    df["ma10"] = df["close"].rolling(10).mean()
    df["ma20"] = df["close"].rolling(20).mean()
    df["ma60"] = df["close"].rolling(60).mean()
    df["bias_ma5"] = (df["close"] - df["ma5"]) / df["ma5"] * 100.0
    df["bias_ma10"] = (df["close"] - df["ma10"]) / df["ma10"] * 100.0
    df["bias_ma60"] = (df["close"] - df["ma60"]) / df["ma60"] * 100.0
    df["ma20_slope5"] = (df["ma20"] - df["ma20"].shift(5)) / df["ma20"].shift(5) * 100.0
    df["ma20_falling"] = (df["ma20_slope5"] < 0).astype(int)
    df["below_ma5_10"] = ((df["close"] < df["ma5"]) & (df["close"] < df["ma10"])).astype(int)
    df["ret_3d"] = (df["close"] / df["close"].shift(3) - 1.0) * 100.0
    df["ret_5d"] = (df["close"] / df["close"].shift(5) - 1.0) * 100.0
    df["prev_ret1d"] = df["ret_1d"].shift(1).fillna(0.0)
    df["max_bias20_12d"] = df["bias_ma20"].shift(1).rolling(12, min_periods=5).max().fillna(0.0)

    p5_list = [
        calc_parkinson_range_pts(hi[max(0, i - 4):i + 1], lo[max(0, i - 4):i + 1], cl[max(0, i - 4):i + 1], window=5)
        if i >= 4 else np.nan
        for i in range(len(df))
    ]
    df["park5_pts"] = pd.Series(p5_list, index=df.index).fillna(df["atr3_pts"])
    df["park5_pct"] = df["park5_pts"] / df["close"] * 100.0
    df["basis_ma5"] = df["basis_pct"].rolling(5, min_periods=3).mean()
    df["basis_imp5"] = (df["basis_pct"] - df["basis_ma5"]).fillna(0.0)
    df["foreign_3d_yi"] = df["foreign_yi"].rolling(3, min_periods=2).sum().fillna(0.0)
    df["inst_3d_yi"] = df["inst_total_yi"].rolling(3, min_periods=2).sum().fillna(0.0)

    for col, dv in [("txo_pc_bias20", 0.0), ("txo_vix_chg", 0.0), ("core_bk_ratio", 0.5), ("tech_up_ratio", 0.5), ("tsmc_ret", 0.0)]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(dv) if col in df.columns else dv
    df["vix_2d_chg"] = df["txo_vix_chg"].rolling(2, min_periods=1).sum()

    dt_f = pd.to_datetime(df["date"])
    nxt_f = dt_f.shift(-1)
    df["next_is_3rd_wed"] = ((nxt_f.dt.weekday == 2) & (nxt_f.dt.day >= 15) & (nxt_f.dt.day <= 21)).fillna(False).astype(int)
    return df


def run_battle1_hedge_shield_and_ml(df, rng):
    lines = ["🛡️ <b>【戰役一：研究員現貨多單護盾（台指波段空：規則 vs 純ML自學）】</b>"]
    if df.empty:
        return lines + ["⚠️ 無法載入台指 5 年日線資料。"]

    episodes = _identify_major_drawdown_episodes(df, dd_thresh_pct=-4.5, merge_gap_days=12)
    out_pool = _precompute_hedge_short_outcomes(df, max_hold=7, cost_pts=6.0)
    valid_r_5y = np.array([x["r6"] for x in out_pool if x is not None], float)

    # 1. 規則版 H1~H4 與合體護盾（5年全區間檢驗）
    expr_h1 = "(foreign_3d_yi <= -350) & (below_ma5_10 == 1) & (txo_pc_bias20 < 0.0) & (bias_ma20 >= -3.2) & (bias_ma20 <= 2.5) & (next_day_gap_pct > -0.60)"
    expr_h2 = "(max_bias20_12d >= 1.5) & (bias_ma20 < 0.0) & (bias_ma20 >= -3.0) & (inst_3d_yi <= -250) & (core_bk_ratio >= 0.60) & (next_day_gap_pct > -0.60)"
    expr_h3 = "((txo_vix_chg >= 0.8) | (vix_2d_chg >= 1.2)) & (txo_pc_bias20 <= -2.5) & (foreign_yi <= -130) & (below_ma5_10 == 1) & (bias_ma20 >= -3.5) & (next_day_gap_pct > -0.60)"
    expr_h4 = "(ma20_falling == 1) & (bias_ma20 < -0.3) & (bias_ma20 >= -4.5) & (prev_ret1d > -0.2) & (ret_1d <= -0.6) & (foreign_yi <= -100) & (next_day_gap_pct > -0.60)"
    rule_mask_5y = safe_eval_condition(df, f"({expr_h1}) | ({expr_h2}) | ({expr_h3}) | ({expr_h4})").to_numpy(bool)

    def _collect_non_overlap(sig_mask, min_date=None):
        trs = []
        nxt_free = 0
        for i in range(len(sig_mask)):
            if sig_mask[i] and i >= nxt_free and out_pool[i] is not None:
                if min_date and out_pool[i]["sig_date"] < min_date:
                    continue
                trs.append(out_pool[i])
                nxt_free = out_pool[i]["ex_idx"] + 1
        return trs

    trs_rule_5y = _collect_non_overlap(rule_mask_5y)
    if trs_rule_5y:
        r5 = np.array([t["r6"] for t in trs_rule_5y], float)
        p5 = np.array([t["net_pts"] for t in trs_rule_5y], float)
        caught5 = sum(
            1 for ep in episodes
            if any((t["en_idx"] <= ep["end_idx"]) and (t["ex_idx"] >= ep["start_idx"]) and (t["net_pts"] > 0) for t in trs_rule_5y)
        )
        rand_s = np.array([float(rng.choice(valid_r_5y, size=len(r5), replace=False).sum()) for _ in range(MC_PERMUTATIONS)])
        p_mc = round(float((np.sum(rand_s >= float(r5.sum())) + 1) / (MC_PERMUTATIONS + 1)), 4)
        lines.append(
            f"📌 <b>規則版 H_SHIELD (5年全樣本)</b>：{len(r5)}筆(年均{len(r5)/5:.1f}次)｜勝率 <b>{(p5>0).mean()*100:.1f}%</b>｜"
            f"均 <b>{p5.mean():+.0f}點</b>｜總 <b>{int(p5.sum()):+,}點</b>｜R-PF <b>{_calc_pf(r5)}</b>｜MC p={p_mc:.4f}｜大回檔捕捉 {caught5}/{len(episodes)}波"
        )

    # 2. 純 ML 自學版護盾（2024-01 ~ 2026-12 每季滾動 Walk-Forward，嚴格 7 日隔離帶 Embargo）
    ml_feats = [
        "ret_1d", "ret_3d", "ret_5d", "bias_ma5", "bias_ma10", "bias_ma20", "bias_ma60",
        "ma20_slope5", "max_bias20_12d", "park5_pct", "basis_pct", "basis_imp5",
        "foreign_yi", "foreign_3d_yi", "trust_yi", "inst_total_yi", "inst_3d_yi",
        "txo_pc_bias20", "txo_vix_chg", "vix_2d_chg", "core_bk_ratio", "tech_up_ratio", "tsmc_ret"
    ]
    df["_y_r"] = [np.clip(x["r6"], -1.2, 2.2) if x is not None else np.nan for x in out_pool]
    df["_lbl_end"] = [x["label_end_date"] if x is not None else "9999-12-31" for x in out_pool]

    oos_start = "2024-01-01"
    oos_df = df[df["date"] >= oos_start].copy()
    oos_df["_yq"] = pd.to_datetime(oos_df["date"]).dt.to_period("Q").astype(str)

    ml_pred_series = pd.Series(np.nan, index=df.index, dtype=float)
    ml_gate_series = pd.Series(999.0, index=df.index, dtype=float)

    for _, q_grp in oos_df.groupby("_yq", sort=True):
        q_first_date = str(q_grp["date"].min())
        # 嚴格隔離帶：訓練樣本的 7 日波段結算日必須早於本季第一天 (零偷看)
        tr_sub = df[(df["_lbl_end"] < q_first_date) & df["_y_r"].notna()].dropna(subset=ml_feats)
        if len(tr_sub) < 180:
            continue
        sw = _time_decay_weights(tr_sub["date"], q_first_date, half_life_days=420.0, floor_w=0.30)
        mdl = lgb.LGBMRegressor(**LGB_SMALL_PARAMS)
        mdl.fit(tr_sub[ml_feats], tr_sub["_y_r"].to_numpy(float), sample_weight=sw)

        tr_preds = mdl.predict(tr_sub[ml_feats])
        # 信心門檻：必須預測淨期望值 >= +0.12R 且位居歷史預測前 12% 高確信區，並加上開盤不追大跳空低開保護
        thr = max(0.12, float(np.percentile(tr_preds, 88)))
        ml_pred_series.loc[q_grp.index] = mdl.predict(q_grp[ml_feats])
        ml_gate_series.loc[q_grp.index] = thr

    gap_guard = (df["next_day_gap_pct"] > -0.60).to_numpy(bool)
    ml_mask_oos = ((ml_pred_series >= ml_gate_series).fillna(False).to_numpy(bool)) & gap_guard
    ml_loose_mask = ((ml_pred_series >= 0.02).fillna(False).to_numpy(bool)) & gap_guard

    # 同區間 (2024~2026 OOS) 四種模式正面對決
    eps_oos = [ep for ep in episodes if ep["end_date"] >= oos_start]
    modes = [
        ("① 規則護盾 Rule_SHIELD", rule_mask_5y),
        ("② 純ML自學 ML_WaveShort", ml_mask_oos),
        ("③ 分開並存 (Rule ∪ ML 聯集)", rule_mask_5y | ml_mask_oos),
        ("④ 合併共振 (Rule ∩ ML偏空確認)", rule_mask_5y & ml_loose_mask),
    ]
    lines.append(f"⚔️ <b>同區間盲測對決（2024-01~2026-12 共 3 年 OOS｜期間大回檔 {len(eps_oos)} 波）：</b>")

    trs_map = {}
    for m_name, m_mask in modes:
        trs = _collect_non_overlap(m_mask, min_date=oos_start)
        trs_map[m_name] = trs
        if not trs:
            lines.append(f"• {m_name}：0筆")
            continue
        ra = np.array([t["r6"] for t in trs], float)
        pa = np.array([t["net_pts"] for t in trs], float)
        c_oos = sum(
            1 for ep in eps_oos
            if any((t["en_idx"] <= ep["end_idx"]) and (t["ex_idx"] >= ep["start_idx"]) and (t["net_pts"] > 0) for t in trs)
        )
        lines.append(
            f"• <b>{m_name}</b>：{len(trs)}筆｜勝率 <b>{(pa>0).mean()*100:.1f}%</b>｜均 <b>{pa.mean():+.0f}點</b>｜"
            f"總 <b>{int(pa.sum()):+,}點</b>｜R-PF <b>{_calc_pf(ra)}</b>｜MDD -{int(_calc_mdd(pa))}點｜命中 <b>{c_oos}/{len(eps_oos)}波</b>"
        )

    # 3. 2026 下半年 (7月 / 10月 / 11~12月上半) 大回檔區間與逐筆對沖對帳
    ep_26h2 = [ep for ep in episodes if ep["end_date"] >= "2026-07-01"]
    if ep_26h2:
        ep_txt = " ｜ ".join(f"{e['start_date'][5:]}~{e['end_date'][5:]}({e['drop_pts']}點/{e['drop_pct']}%)" for e in ep_26h2)
        lines.append(f"📉 <b>2026下半年大回檔區間</b>：{ep_txt}")

    for tag_key, short_lbl in [("① 規則護盾 Rule_SHIELD", "規則護盾"), ("② 純ML自學 ML_WaveShort", "純ML護盾")]:
        t26 = [t for t in trs_map.get(tag_key, []) if t["entry_date"] >= "2026-06-25"]
        if t26:
            tot26 = int(sum(x["net_pts"] for x in t26))
            items_s = [
                f"{'✅' if x['net_pts']>0 else '❌'}{x['entry_date'][5:]}({x['net_pts']:+.0f}點/{x['reason']})"
                for x in t26
            ]
            lines.append(f"🎯 <b>{short_lbl} 2026H2 出手 ({len(t26)}筆 共 {tot26:+,}點)</b>：" + "、".join(items_s))

    return lines


# ==============================================================================
# 戰役二：0天隔離帶・台指日內當沖（純 ML 自學 vs 現役五關主力 I2b & I6）
# ==============================================================================
def run_battle2_tx_intraday_0lag_ml(fut_df):
    lines = ["━━━━━━━━━━━━━━━━━━", "⚡ <b>【戰役二：台指日內當沖 0天隔離純ML vs 現役主力 I2b / I6】</b>"]
    if not (os.path.exists(TX_1M_CACHE_PATH) and os.path.exists(INTRADAY_FEAT_PATH)):
        return lines + ["⚠️ 缺少台指 1m 或盤中廣度快取。"]

    tx_1m = _clean_tx_1m_frame(pd.read_parquet(TX_1M_CACHE_PATH))
    tx_1m["t5"] = tx_1m["time"].astype(str).str.slice(0, 5)
    tx_day = tx_1m[(tx_1m["t5"] >= "08:45") & (tx_1m["t5"] <= "13:45")].sort_values(["date", "t5"])
    tx_groups = {str(d): grp for d, grp in tx_day.groupby("date", sort=False)}

    snaps = []
    for d, g in tx_day.groupby("date", sort=True):
        if len(g) < 80:
            continue
        op = float(g.iloc[0]["open"])
        g15 = g[g["t5"] <= "09:15"]
        g30 = g[g["t5"] <= "09:30"]
        if op <= 0 or g15.empty or g30.empty:
            continue
        p15, hi15, lo15 = float(g15.iloc[-1]["close"]), float(g15["max"].max()), float(g15["min"].min())
        p30, hi30, lo30 = float(g30.iloc[-1]["close"]), float(g30["max"].max()), float(g30["min"].min())
        snaps.append({
            "date": str(d),
            "d_high": float(g["max"].max()), "d_low": float(g["min"].min()), "d_close": float(g.iloc[-1]["close"]),
            "r15_tx": (p15 - op) / op * 100.0,
            "pos15": (p15 - lo15) / (hi15 - lo15) if hi15 > lo15 else 0.5,
            "rng15_pts": hi15 - lo15,
            "r30_tx": (p30 - op) / op * 100.0,
            "pos30": (p30 - lo30) / (hi30 - lo30) if hi30 > lo30 else 0.5,
            "rng30_pts": hi30 - lo30,
        })

    bdf = pd.DataFrame(snaps).sort_values("date").reset_index(drop=True)
    hi_a, lo_a, cl_a = bdf["d_high"].to_numpy(float), bdf["d_low"].to_numpy(float), bdf["d_close"].to_numpy(float)
    bdf["prev_park5_pts"] = [np.nan] + [
        calc_parkinson_range_pts(hi_a[max(0, i - 5):i], lo_a[max(0, i - 5):i], cl_a[max(0, i - 5):i], window=5)
        for i in range(1, len(bdf))
    ]

    fdf = pd.read_parquet(INTRADAY_FEAT_PATH)
    fdf["date"] = fdf["date"].astype(str).str.slice(0, 10)
    df = bdf.merge(fdf, on="date", how="inner").sort_values("date").reset_index(drop=True)
    df["prev_park5_pts"] = df["prev_park5_pts"].fillna(df["prev_atr3_pts"])
    df["rng15_park"] = df["rng15_pts"] / df["prev_park5_pts"].replace(0, np.nan)
    df["rng30_park"] = df["rng30_pts"] / df["prev_park5_pts"].replace(0, np.nan)
    df["weekday"] = pd.to_datetime(df["date"]).dt.weekday

    # 併入嚴格 T-1 收盤已知之日線法人與期權背景（shift(-1) 對齊隔日早盤，零偷看）
    if not fut_df.empty:
        ctx = fut_df[["date", "ret_1d", "bias_ma20", "foreign_yi", "inst_total_yi", "basis_pct", "txo_pc_bias20", "txo_vix_chg"]].copy()
        ctx["target_date"] = ctx["date"].shift(-1)
        ctx = ctx.drop(columns=["date"]).rename(columns={
            "ret_1d": "prev_d_ret", "bias_ma20": "prev_d_bias20", "foreign_yi": "prev_d_f_yi",
            "inst_total_yi": "prev_d_inst_yi", "basis_pct": "prev_d_basis",
            "txo_pc_bias20": "prev_d_pc", "txo_vix_chg": "prev_d_vix"
        })
        df = df.merge(ctx, left_on="date", right_on="target_date", how="left").drop(columns=["target_date"])

    # 預先計算全交易日 09:16 放空與 09:31 做多之 1m 真實 R 倍數與點數（Parkinson 0.55x SL, 1.5R TP, 扣 6 點）
    s_r, s_pts, l_r, l_pts = {}, {}, {}, {}
    for _, r in df.iterrows():
        d = str(r["date"])
        tx_g = tx_groups.get(d)
        if tx_g is None:
            continue
        sl = float(np.clip(float(r["prev_park5_pts"]) * 0.55, 70.0, 900.0))
        rs = simulate_tx_1m_intraday_trade(tx_g, "09:16", "short", sl_pts=sl, tp_pts=sl * 1.5, exit_time_str="13:30", cost_pts=6.0)
        rl = simulate_tx_1m_intraday_trade(tx_g, "09:31", "long", sl_pts=sl, tp_pts=sl * 1.5, exit_time_str="13:30", cost_pts=6.0)
        if rs:
            s_pts[d], s_r[d] = float(rs["net_pts"]), float(rs["net_pts"]) / sl
        if rl:
            l_pts[d], l_r[d] = float(rl["net_pts"]), float(rl["net_pts"]) / sl

    df["short_r"] = df["date"].map(s_r)
    df["short_pts"] = df["date"].map(s_pts)
    df["long_r"] = df["date"].map(l_r)
    df["long_pts"] = df["date"].map(l_pts)
    df = df.dropna(subset=["short_r", "long_r"]).reset_index(drop=True)

    ctx_cols = [c for c in ("prev_d_ret", "prev_d_bias20", "prev_d_f_yi", "prev_d_inst_yi", "prev_d_basis", "prev_d_pc", "prev_d_vix") if c in df.columns]
    s15_cols = [c for c in df.columns if c.startswith("s15_")]
    s30_cols = [c for c in df.columns if c.startswith("s30_")]
    feats_0915 = ["tx_gap_pct", "r15_tx", "pos15", "rng15_park", "weekday", *s15_cols, *ctx_cols]
    feats_0930 = ["tx_gap_pct", "r30_tx", "pos30", "rng30_park", "weekday", *s15_cols, *s30_cols, *ctx_cols]

    # 以 2024 全年為初始訓練集，對 2025-01 ~ 2026-12 (整整 2 年) 做『每月滾動重訓・0天隔離帶』盲測
    oos_start = "2025-01-01"
    df["_ym"] = df["date"].str.slice(0, 7)
    oos_months = sorted(df[df["date"] >= oos_start]["_ym"].unique().tolist())

    pred_s, gate_s = pd.Series(np.nan, index=df.index), pd.Series(999.0, index=df.index)
    pred_l, gate_l = pd.Series(np.nan, index=df.index), pd.Series(999.0, index=df.index)

    for ym in oos_months:
        m_grp = df[df["_ym"] == ym]
        m_first = str(m_grp["date"].min())
        # 0天隔離帶：所有 < m_first 的歷史當沖都已在當日 13:30 平倉結算完畢，無任何偷看
        tr = df[df["date"] < m_first]
        if len(tr) < 180:
            continue
        sw = _time_decay_weights(tr["date"], m_first, half_life_days=240.0, floor_w=0.30)

        ms = lgb.LGBMRegressor(**LGB_SMALL_PARAMS)
        ms.fit(tr[feats_0915], tr["short_r"].to_numpy(float), sample_weight=sw)
        ps_tr = ms.predict(tr[feats_0915])
        pred_s.loc[m_grp.index] = ms.predict(m_grp[feats_0915])
        gate_s.loc[m_grp.index] = max(0.12, float(np.percentile(ps_tr, 87)))

        ml = lgb.LGBMRegressor(**LGB_SMALL_PARAMS)
        ml.fit(tr[feats_0930], tr["long_r"].to_numpy(float), sample_weight=sw)
        pl_tr = ml.predict(tr[feats_0930])
        pred_l.loc[m_grp.index] = ml.predict(m_grp[feats_0930])
        gate_l.loc[m_grp.index] = max(0.12, float(np.percentile(pl_tr, 88)))

    oos_sub = df[df["date"] >= oos_start].copy()
    lines.append(f"📅 盲測視窗：<b>2025-01 ~ 2026-12（共 {len(oos_sub)} 交易日｜每月滾動・0天隔離）</b>")

    def _fmt_intra(label, mask_b, r_col, p_col):
        sub = oos_sub[mask_b]
        if len(sub) == 0:
            return f"• {label}：0筆"
        ra, pa = sub[r_col].to_numpy(float), sub[p_col].to_numpy(float)
        return (
            f"• <b>{label}</b>：{len(sub)}筆｜勝率 <b>{(ra>0).mean()*100:.1f}%</b>｜均 <b>{pa.mean():+.1f}點</b>｜"
            f"R-PF <b>{_calc_pf(ra)}</b>｜總 <b>{ra.sum():+.1f}R</b>｜MDD -{_calc_mdd(ra):.1f}R"
        )

    m_i2b = oos_sub.eval("(tx_gap_pct >= 0.15) & (s15_tsmc_ret <= 0.0) & (s15_tech_bk >= 0.65) & (weekday != 2)", engine="python").fillna(False).to_numpy(bool)
    m_mls = (pred_s.loc[oos_sub.index] >= gate_s.loc[oos_sub.index]).fillna(False).to_numpy(bool)
    m_mls_ok = (pred_s.loc[oos_sub.index] >= 0.0).fillna(False).to_numpy(bool)

    lines.append("<b>[A] 09:15 台指日內放空組：</b>")
    lines.append(_fmt_intra("① 現役規則 I2b", m_i2b, "short_r", "short_pts"))
    lines.append(_fmt_intra("② 純ML自學 09:15空", m_mls, "short_r", "short_pts"))
    lines.append(_fmt_intra("③ 分開並存 (I2b ∪ ML)", m_i2b | m_mls, "short_r", "short_pts"))
    lines.append(_fmt_intra("④ 合併過濾 (I2b ∩ ML>0)", m_i2b & m_mls_ok, "short_r", "short_pts"))

    m_i6 = oos_sub.eval("(tx_gap_pct > -0.25) & (tx_gap_pct <= 0.80) & (pos30 >= 0.65) & (s30_tech_ret >= 0.35) & (s30_core_bk <= 0.25)", engine="python").fillna(False).to_numpy(bool)
    m_mll = (pred_l.loc[oos_sub.index] >= gate_l.loc[oos_sub.index]).fillna(False).to_numpy(bool)
    m_mll_ok = (pred_l.loc[oos_sub.index] >= 0.0).fillna(False).to_numpy(bool)

    lines.append("<b>[B] 09:30 台指日內做多組：</b>")
    lines.append(_fmt_intra("① 現役規則 I6", m_i6, "long_r", "long_pts"))
    lines.append(_fmt_intra("② 純ML自學 09:30多", m_mll, "long_r", "long_pts"))
    lines.append(_fmt_intra("③ 分開並存 (I6 ∪ ML)", m_i6 | m_mll, "long_r", "long_pts"))
    lines.append(_fmt_intra("④ 合併過濾 (I6 ∩ ML>0)", m_i6 & m_mll_ok, "long_r", "long_pts"))

    return lines


# ==============================================================================
# 戰役三：0天隔離帶・全市場 2,046 檔個股 5 分 K 當沖（純 ML 多空 vs 現役主力 S2）
# ==============================================================================
def run_battle3_stock_5m_0lag_ml():
    lines = ["━━━━━━━━━━━━━━━━━━", "💣 <b>【戰役三：全市場個股 5分K 當沖 0天隔離純ML vs 現役主力 S2】</b>"]
    files = sorted(glob(os.path.join(STOCK_5M_MONTHLY_DIR, "*.parquet"))) + sorted(glob(os.path.join(STOCK_5M_DAILY_DIR, "*.parquet")))
    if not files:
        return lines + ["⚠️ 找不到 data/stock_5m 快取。"]

    df = pd.concat([pd.read_parquet(fp) for fp in files], ignore_index=True)
    df["code"] = df["code"].astype(str).str.strip()
    df = df[(df["code"].str.len() == 4) & df["code"].str.isdigit() & (~df["code"].str.startswith(("00", "28", "58", "60")))].copy()
    df = df.drop_duplicates(["code", "date", "time"], keep="last").sort_values(["code", "date", "time"]).reset_index(drop=True)

    daily = df.groupby(["code", "date"], as_index=False).agg(
        d_open=("open", "first"), d_high=("high", "max"), d_low=("low", "min"), d_close=("close", "last"), d_vol=("volume", "sum")
    ).sort_values(["code", "date"]).reset_index(drop=True)

    g = daily.groupby("code", group_keys=False)
    daily["prev_c"] = g["d_close"].shift(1)
    daily["prev2_c"] = g["d_close"].shift(2)
    daily["prev4_c"] = g["d_close"].shift(4)
    daily["prev_vol"] = g["d_vol"].shift(1)
    daily["vol_ma5"] = g["d_vol"].transform(lambda s: s.shift(1).rolling(5, min_periods=3).mean())
    daily["prev_ret"] = (daily["prev_c"] - daily["prev2_c"]) / daily["prev2_c"] * 100.0
    daily["prev_ret3"] = (daily["prev_c"] - daily["prev4_c"]) / daily["prev4_c"] * 100.0
    daily["prev_vol_r5"] = daily["prev_vol"] / daily["vol_ma5"].replace(0, np.nan)
    daily["prev_amt"] = daily["prev_c"] * daily["prev_vol"]

    # 流動性母體：昨收 ≥ 15 元且昨成交值 ≥ 8,000 萬（不限昨漲跌，讓純 ML 自行從全市場學習多空結構）
    liq = daily[(daily["prev_c"] >= 15.0) & (daily["prev_amt"] >= 8e7) & (daily["prev_vol"] > 0)].dropna(subset=["prev_ret", "prev_ret3"]).copy()
    if liq.empty:
        return lines + ["⚠️ 流動性母體為空。"]

    df_liq = df.merge(liq[["code", "date"]], on=["code", "date"], how="inner")
    df_liq["tp_v"] = ((df_liq["high"].astype(float) + df_liq["low"].astype(float) + df_liq["close"].astype(float)) / 3.0) * df_liq["volume"].astype(float)

    # 擷取 09:15:00 已知之前 3 根完整 5 分 K (time <= 09:10) 特徵
    s15 = df_liq[df_liq["time"] <= "09:10"].groupby(["code", "date"], as_index=False).agg(
        op0900=("open", "first"), hi15=("high", "max"), lo15=("low", "min"),
        cl15=("close", "last"), vol15=("volume", "sum"), pv15=("tp_v", "sum")
    )
    s15["vwap15"] = s15["pv15"] / s15["vol15"].replace(0, np.nan)

    pool = liq.merge(s15, on=["code", "date"], how="inner")
    pool["gap_pct"] = (pool["op0900"] - pool["prev_c"]) / pool["prev_c"] * 100.0
    pool["ret_open_15"] = (pool["cl15"] - pool["op0900"]) / pool["op0900"] * 100.0
    pool["diff_vwap15_pct"] = (pool["cl15"] - pool["vwap15"]) / pool["vwap15"] * 100.0
    pool["pos15"] = np.where(pool["hi15"] > pool["lo15"], (pool["cl15"] - pool["lo15"]) / (pool["hi15"] - pool["lo15"]), 0.5)
    pool["vol15_share"] = pool["vol15"] / pool["prev_vol"]
    pool["vol15_r5"] = pool["vol15"] / pool["vol_ma5"].replace(0, np.nan)

    # 當日 09:15 全市場早盤橫斷面溫度（同時刻已知，零未來函數）
    pool["_is_bk15"] = (pool["cl15"] < pool["op0900"]).astype(float)
    mkt15 = pool.groupby("date", as_index=False).agg(mkt_gap=("gap_pct", "mean"), mkt_bk15=("_is_bk15", "mean"))
    pool = pool.merge(mkt15, on="date", how="left")

    # 向量化模擬全池 09:15 -> 13:20 當沖空 & 當沖多淨報酬（扣 0.30% 成本＋漲跌停鎖死懲罰 0.50%）
    bars_after = df_liq[(df_liq["time"] >= "09:15") & (df_liq["time"] <= "13:20")].sort_values(["code", "date", "time"])
    en_df = bars_after[bars_after["time"] == "09:15"][["code", "date", "open"]].rename(columns={"open": "en_p"})
    ex_df = bars_after.groupby(["code", "date"], as_index=False).agg(ex_cl=("close", "last"), b_cnt=("close", "count"))

    pool = pool.merge(en_df, on=["code", "date"], how="inner").merge(ex_df, on=["code", "date"], how="inner")
    pool = pool[(pool["b_cnt"] >= 3) & (pool["en_p"] > pool["prev_c"] * 0.915) & (pool["en_p"] < pool["prev_c"] * 1.090)].copy()

    pool["sl_s"] = np.minimum(pool["en_p"] * 1.045, np.maximum(pool["hi15"] * 1.008, pool["en_p"] * 1.015))
    pool["lu_p"] = pool["prev_c"] * 1.098
    pool["sl_l"] = np.maximum(pool["en_p"] * 0.965, np.minimum(pool["vwap15"] * 0.992, pool["en_p"] * 0.985))
    pool["ld_p"] = pool["prev_c"] * 0.902

    b_chk = bars_after[["code", "date", "high", "low"]].merge(
        pool[["code", "date", "sl_s", "lu_p", "sl_l", "ld_p"]], on=["code", "date"], how="inner"
    )
    hit_s = b_chk[b_chk["high"] >= np.minimum(b_chk["sl_s"], b_chk["lu_p"])].drop_duplicates(["code", "date"], keep="first").copy()
    hit_s["s_is_lu"] = (hit_s["high"] >= hit_s["lu_p"]).astype(int)

    hit_l = b_chk[b_chk["low"] <= np.maximum(b_chk["sl_l"], b_chk["ld_p"])].drop_duplicates(["code", "date"], keep="first").copy()
    hit_l["l_is_ld"] = (hit_l["low"] <= hit_l["ld_p"]).astype(int)

    pool = pool.merge(hit_s[["code", "date", "s_is_lu"]], on=["code", "date"], how="left")
    pool = pool.merge(hit_l[["code", "date", "l_is_ld"]], on=["code", "date"], how="left")

    raw_s = np.where(
        pool["s_is_lu"] == 1, -((pool["lu_p"] - pool["en_p"]) / pool["en_p"] * 100.0 + 0.50),
        np.where(pool["s_is_lu"] == 0, -((pool["sl_s"] - pool["en_p"]) / pool["en_p"] * 100.0), (pool["en_p"] - pool["ex_cl"]) / pool["en_p"] * 100.0)
    )
    raw_l = np.where(
        pool["l_is_ld"] == 1, ((pool["ld_p"] - pool["en_p"]) / pool["en_p"] * 100.0 - 0.50),
        np.where(pool["l_is_ld"] == 0, (pool["sl_l"] - pool["en_p"]) / pool["en_p"] * 100.0, (pool["ex_cl"] - pool["en_p"]) / pool["en_p"] * 100.0)
    )
    pool["net_short"] = raw_s - 0.30
    pool["net_long"] = raw_l - 0.30

    valid_dates = sorted(pool["date"].unique().tolist())
    if len(valid_dates) < 30:
        return lines + [f"⚠️ 有效 5m 天數不足 ({len(valid_dates)}日)。"]

    # 前 22 日熱身訓練，後 ~34 日『每 5 個交易日滾動重訓・0天隔離帶』盲測
    warmup_n = 22
    oos_dates = valid_dates[warmup_n:]
    feats_5m = [
        "prev_ret", "prev_ret3", "prev_vol_r5", "gap_pct", "ret_open_15",
        "diff_vwap15_pct", "pos15", "vol15_share", "vol15_r5", "mkt_gap", "mkt_bk15"
    ]
    pool = pool.dropna(subset=feats_5m).reset_index(drop=True)
    pool["pred_s"], pool["gate_s"] = np.nan, 999.0
    pool["pred_l"], pool["gate_l"] = np.nan, 999.0

    for w_idx in range(0, len(oos_dates), 5):
        wk_dates = oos_dates[w_idx:w_idx + 5]
        wk_start = wk_dates[0]
        tr = pool[pool["date"] < wk_start]
        te_idx = pool[pool["date"].isin(wk_dates)].index
        if len(tr) < 1500 or len(te_idx) == 0:
            continue
        sw = _time_decay_weights(tr["date"], wk_start, half_life_days=20.0, floor_w=0.35)

        # 空方模型：僅在平盤附近或以上 (en_p > prev_c * 0.985) 具放空可行性之樣本上訓練
        tr_s = tr[tr["en_p"] > tr["prev_c"] * 0.985]
        ms = lgb.LGBMRegressor(**LGB_STOCK_PARAMS)
        ms.fit(tr_s[feats_5m], np.clip(tr_s["net_short"].to_numpy(float), -5.0, 6.0), sample_weight=_time_decay_weights(tr_s["date"], wk_start, 20.0, 0.35))
        ps_tr = ms.predict(tr_s[feats_5m])
        pool.loc[te_idx, "pred_s"] = ms.predict(pool.loc[te_idx, feats_5m])
        pool.loc[te_idx, "gate_s"] = max(0.35, float(np.percentile(ps_tr, 96)))

        ml = lgb.LGBMRegressor(**LGB_STOCK_PARAMS)
        ml.fit(tr[feats_5m], np.clip(tr["net_long"].to_numpy(float), -5.0, 6.0), sample_weight=sw)
        pl_tr = ml.predict(tr[feats_5m])
        pool.loc[te_idx, "pred_l"] = ml.predict(pool.loc[te_idx, feats_5m])
        pool.loc[te_idx, "gate_l"] = max(0.35, float(np.percentile(pl_tr, 96)))

    oos_p = pool[pool["date"].isin(oos_dates)].copy()
    lines.append(f"📅 盲測視窗：<b>{oos_dates[0]} ~ {oos_dates[-1]}（共 {len(oos_dates)} 日｜每週滾動・0天隔離｜每日最多取3檔）</b>")

    def _eval_5m_picks(label, sub_cands, sort_col, ret_col):
        if sub_cands.empty:
            return f"• {label}：0筆"
        picked = sub_cands.sort_values(["date", sort_col], ascending=[True, False]).groupby("date").head(3)
        ra = picked[ret_col].to_numpy(float)
        dp = picked.groupby("date")[ret_col].mean()
        return (
            f"• <b>{label}</b>：{len(picked)}筆({picked['date'].nunique()}日)｜勝率 <b>{(ra>0).mean()*100:.1f}%</b>｜"
            f"單筆均 <b>{ra.mean():+.2f}%</b>｜PF <b>{_calc_pf(ra)}</b>｜日均組合累計 <b>{dp.sum():+.1f}%</b> (MDD -{_calc_mdd(dp):.1f}%)"
        )

    s2_cands = oos_p[
        (oos_p["en_p"] > oos_p["prev_c"] * 0.985)
        & (oos_p["prev_ret"] >= 5.5) & (oos_p["gap_pct"] >= 1.0) & (oos_p["gap_pct"] <= 6.5)
        & (oos_p["vol15_share"] >= 0.20) & (oos_p["diff_vwap15_pct"] < 0.0) & (oos_p["ret_open_15"] < 0.0)
    ]
    mls_cands = oos_p[(oos_p["en_p"] > oos_p["prev_c"] * 0.985) & (oos_p["pred_s"] >= oos_p["gate_s"])]
    union_s = pd.concat([s2_cands, mls_cands]).drop_duplicates(["code", "date"])
    inter_s = s2_cands[s2_cands["pred_s"] >= 0.20]
    mll_cands = oos_p[oos_p["pred_l"] >= oos_p["gate_l"]]

    lines.append(_eval_5m_picks("① 現役規則 S2 (爆量破VWAP空)", s2_cands, "vol15_share", "net_short"))
    lines.append(_eval_5m_picks("② 純ML自學 09:15當沖空", mls_cands, "pred_s", "net_short"))
    lines.append(_eval_5m_picks("③ 分開並存 (S2 ∪ ML空 Top3)", union_s, "pred_s", "net_short"))
    lines.append(_eval_5m_picks("④ 合併過濾 (S2 ∩ ML期望≥+0.2%)", inter_s, "pred_s", "net_short"))
    lines.append(_eval_5m_picks("⑤ 純ML自學 09:15當沖多", mll_cands, "pred_l", "net_long"))

    return lines


# ==============================================================================
# 戰役四：個股日線波段 T+20 (舊版 vs 升級版) ＋ 短線 T+3 (3天隔離多空) ＋ 台指 T+1
# ==============================================================================
def _build_fast_stock_ml_dataset():
    if not os.path.exists(STOCK_CACHE_PATH):
        return pd.DataFrame(), []

    df = pd.read_parquet(STOCK_CACHE_PATH)
    id_c = "code" if "code" in df.columns else "stock_id"
    df["code"] = df[id_c].astype(str).str.strip()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    for c in ["open", "max", "min", "close"]:
        df[c] = df[c].apply(sfloat)
    df = df[df["close"] > 0].sort_values(["code", "date"]).drop_duplicates(["code", "date"], keep="last").reset_index(drop=True)
    df["vol_lots"] = df["vol_lots"].apply(sfloat) if "vol_lots" in df.columns else (df["Trading_Volume"].apply(sfloat) / 1000.0)

    if os.path.exists(DEALER_HEDGE_PATH):
        try:
            dh = pd.read_parquet(DEALER_HEDGE_PATH)
            dh["code"], dh["date"] = dh["code"].astype(str).str.strip(), dh["date"].astype(str).str.slice(0, 10)
            df = df.merge(dh[["code", "date", "dh_lots"]].drop_duplicates(["code", "date"]), on=["code", "date"], how="left")
        except Exception:
            pass

    g = df.groupby("code", group_keys=False)
    df["prev_c"] = g["close"].shift(1)
    df["ret_1d"] = (df["close"] - df["prev_c"]) / df["prev_c"].replace(0, np.nan)
    df["range_pct"] = (df["max"] - df["min"]) / df["prev_c"].replace(0, np.nan)
    df["up_vol"] = np.where(df["ret_1d"] > 0, df["vol_lots"], 0.0)
    df["dn_vol"] = np.where(df["ret_1d"] < 0, df["vol_lots"], 0.0)
    df["on_ret"] = (df["open"] - df["prev_c"]) / df["prev_c"].replace(0, np.nan)
    df["in_ret"] = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)
    df["sh_asym"] = (
        (df[["open", "close"]].min(axis=1) - df["min"]) - (df["max"] - df[["open", "close"]].max(axis=1))
    ) / (df["max"] - df["min"]).replace(0, np.nan)

    factors = []
    for w in (3, 5, 10, 20, 60):
        df[f"mom_{w}d"] = g["close"].transform(lambda s, win=w: s / s.shift(win) - 1.0)
        factors.append(f"mom_{w}d")
    df["mom_acc_5_20"] = df["mom_5d"] - df["mom_20d"] / 4.0
    df["on_minus_in_10d"] = g["in_ret"].transform(lambda s: s.rolling(10).sum()) - g["on_ret"].transform(lambda s: s.rolling(10).sum())
    df["ret_std_20d"] = g["ret_1d"].transform(lambda s: s.rolling(20).std())
    df["ret_std_40d"] = g["ret_1d"].transform(lambda s: s.rolling(40).std())
    df["vol_comp_5_20"] = g["range_pct"].transform(lambda s: s.rolling(5).mean()) / g["range_pct"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    df["vol_comp_10_60"] = g["range_pct"].transform(lambda s: s.rolling(10).mean()) / g["range_pct"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    df["up_dn_vol_20d"] = g["up_vol"].transform(lambda s: s.rolling(20).sum()) / g["dn_vol"].transform(lambda s: s.rolling(20).sum()).replace(0, np.nan)
    df["sh_asym_10d"] = g["sh_asym"].transform(lambda s: s.rolling(10).mean())

    ma20 = g["close"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    ma60 = g["close"].transform(lambda s: s.rolling(60).mean()).replace(0, np.nan)
    hh60 = g["max"].transform(lambda s: s.rolling(60).max())
    ll60 = g["min"].transform(lambda s: s.rolling(60).min())
    df["bias_ma20"] = (df["close"] - ma20) / ma20
    df["bias_ma60"] = (df["close"] - ma60) / ma60
    df["pos_60d"] = (df["close"] - ll60) / (hh60 - ll60).replace(0, np.nan)
    vol_m20 = g["vol_lots"].transform(lambda s: s.rolling(20).mean()).replace(0, np.nan)
    df["vr1_20"] = df["vol_lots"] / vol_m20

    factors.extend([
        "mom_acc_5_20", "on_minus_in_10d", "ret_std_20d", "ret_std_40d",
        "vol_comp_5_20", "vol_comp_10_60", "up_dn_vol_20d", "sh_asym_10d",
        "bias_ma20", "bias_ma60", "pos_60d", "vr1_20"
    ])

    for col, pfx in [("foreign_lots", "f"), ("trust_lots", "t")]:
        if col in df.columns:
            df[col] = df[col].apply(sfloat)
            df[f"{pfx}_5d_r"] = g[col].transform(lambda s: s.rolling(5).sum()) / vol_m20
            df[f"{pfx}_20d_r"] = g[col].transform(lambda s: s.rolling(20).sum()) / vol_m20
            factors.extend([f"{pfx}_5d_r", f"{pfx}_20d_r"])

    if "dh_lots" in df.columns and df["dh_lots"].notna().sum() > 1000:
        df["dh_lots"] = df["dh_lots"].apply(sfloat)
        df["dh_3d_r"] = g["dh_lots"].transform(lambda s: s.rolling(3).sum()) / vol_m20
        df["dh_20d_r"] = g["dh_lots"].transform(lambda s: s.rolling(20).sum()) / vol_m20
        df["dh_z60"] = g["dh_lots"].transform(
            lambda s: (s - s.rolling(60, min_periods=20).mean()) / s.rolling(60, min_periods=20).std().replace(0, np.nan)
        ).fillna(0.0)
        factors.extend(["dh_3d_r", "dh_20d_r", "dh_z60"])

    # 大盤橫斷面廣度背景（當日全池收盤已知，零未來函數）
    mkt_ctx = df.groupby("date", as_index=False).agg(
        mkt_bias20=("bias_ma20", "mean"),
        mkt_above60=("bias_ma60", lambda s: float((s > 0).mean()))
    )
    df = df.merge(mkt_ctx, on="date", how="left")
    factors.extend(["mkt_bias20", "mkt_above60"])

    # 真實 T+1 開盤進場 -> T+20 / T+3 收盤出場報酬與精確結算日 label_end_date（嚴格隔離帶）
    en_op = g["open"].shift(-1)
    df["ret_t20_oc"] = (g["close"].shift(-20) - en_op) / en_op.replace(0, np.nan) * 100.0 - 0.25
    df["end_t20"] = g["date"].shift(-20)
    med20 = df.groupby("date")["ret_t20_oc"].transform("median")
    df["win_med20"] = np.where(df["ret_t20_oc"].notna(), (df["ret_t20_oc"] > med20).astype(float), np.nan)

    df["ret_t3_long"] = (g["close"].shift(-3) - en_op) / en_op.replace(0, np.nan) * 100.0 - 0.25
    df["ret_t3_short"] = (en_op - g["close"].shift(-3)) / en_op.replace(0, np.nan) * 100.0 - 0.30
    df["end_t3"] = g["date"].shift(-3)

    return df, factors


def _sim_non_overlap_stock_slots(oos_df, score_col, gate_col, ret_col, end_col, max_slots=8, max_new_per_day=2):
    cands = oos_df[(oos_df[score_col] >= oos_df[gate_col]) & oos_df[ret_col].notna() & oos_df[end_col].notna()].sort_values(
        ["date", score_col], ascending=[True, False]
    )
    by_d = {d: grp for d, grp in cands.groupby("date", sort=False)}
    all_d = sorted(oos_df["date"].unique().tolist())

    active = {}
    trades = []
    for d in all_d:
        active = {c: ex_d for c, ex_d in active.items() if ex_d > d}
        if len(active) >= max_slots or d not in by_d:
            continue
        added = 0
        for _, r in by_d[d].iterrows():
            if len(active) >= max_slots or added >= max_new_per_day:
                break
            c = str(r["code"])
            if c in active:
                continue
            active[c] = str(r[end_col])
            added += 1
            trades.append({"date": d, "exit_date": str(r[end_col]), "code": c, "net_ret": float(r[ret_col])})
    return pd.DataFrame(trades), all_d


def run_battle4_daily_swing_and_short_term():
    lines = ["━━━━━━━━━━━━━━━━━━", "📈 <b>【戰役四：個股日線波段 T+20 (舊版vs升級版) ＆ 短線 T+3 (3天隔離) 純ML盲測】</b>"]
    df, factors = _build_fast_stock_ml_dataset()
    if df.empty:
        return lines + ["⚠️ 找不到 stock_5y_cache.parquet。"]

    base_factors = [f for f in factors if not f.startswith(("dh_", "mkt_"))]
    oos_start = "2024-01-01"
    df = df.dropna(subset=base_factors).reset_index(drop=True)
    for f in factors:
        df[f] = df[f].fillna(0.0)

    # 預先計算每日橫斷面百分位秩，加速每季 ICIR 與去共線性篩選（僅使用同日橫斷面，零跨日偷看）
    rank_f = df.groupby("date")[factors].rank(pct=True) - 0.5
    rank_y20 = df.groupby("date")["ret_t20_oc"].rank(pct=True) - 0.5

    df["_yq"] = pd.to_datetime(df["date"]).dt.to_period("Q").astype(str)
    oos_quarters = sorted(df[df["date"] >= oos_start]["_yq"].unique().tolist())

    df["p_old20"], df["g_old20"] = np.nan, 999.0
    df["p_new20"], df["g_new20"] = np.nan, 999.0
    df["p_t3l"], df["g_t3l"] = np.nan, 999.0
    df["p_t3s"], df["g_t3s"] = np.nan, 999.0

    for yq in oos_quarters:
        q_idx = df[df["_yq"] == yq].index
        q_start = str(df.loc[q_idx, "date"].min())

        # --- A. T+20 嚴格 20 日隔離帶 (end_t20 < q_start) ---
        tr20_mask = (df["end_t20"] < q_start) & df["ret_t20_oc"].notna()
        tr20 = df[tr20_mask]
        if len(tr20) >= 5000:
            # 計算訓練期各因子 ICIR
            rf_sub = rank_f.loc[tr20.index]
            ry_sub = rank_y20.loc[tr20.index]
            ic_by_day = rf_sub.multiply(ry_sub, axis=0).groupby(tr20["date"]).mean()
            icir_s = (ic_by_day.mean() / ic_by_day.std().replace(0, np.nan)).abs().sort_values(ascending=False)

            # 1. 舊版 T+20 (無去共線、無權證/大盤因子、等權重、預測大於中位數)
            old_top9 = [f for f in icir_s.index if f in base_factors][:9]
            m_old = lgb.LGBMClassifier(**LGB_OLD_T20_PARAMS)
            m_old.fit(tr20[old_top9], tr20["win_med20"].astype(int))
            df.loc[q_idx, "p_old20"] = m_old.predict_proba(df.loc[q_idx, old_top9])[:, 1]
            df.loc[q_idx, "g_old20"] = 0.50  # 舊版無大盤空手門檻，每日皆選前茅

            # 2. 升級版 T+20 (去共線 |corr|<0.72 ＋ 權證避險流/大盤廣度 ＋ 時間衰減 ＋ 預測真實扣除成本淨報酬)
            recent_tr = tr20[tr20["date"] >= sorted(tr20["date"].unique())[-200:]]
            cmat = recent_tr[icir_s.index].corr(method="spearman").abs()
            new_top9 = []
            for fn in icir_s.index:
                if not any(float(cmat.loc[fn, sf]) >= 0.72 for sf in new_top9):
                    new_top9.append(fn)
                if len(new_top9) >= 9:
                    break
            sw20 = _time_decay_weights(tr20["date"], q_start, half_life_days=365.0, floor_w=0.30)
            m_new = lgb.LGBMRegressor(**LGB_STOCK_PARAMS)
            m_new.fit(tr20[new_top9], np.clip(tr20["ret_t20_oc"].to_numpy(float), -15.0, 25.0), sample_weight=sw20)
            pn_tr = m_new.predict(tr20[new_top9])
            df.loc[q_idx, "p_new20"] = m_new.predict(df.loc[q_idx, new_top9])
            df.loc[q_idx, "g_new20"] = max(1.20, float(np.percentile(pn_tr, 85)))

        # --- B. T+3 短線多空（僅 3 日隔離帶 end_t3 < q_start，緊貼近期市場風格） ---
        tr3_mask = (df["end_t3"] < q_start) & df["ret_t3_long"].notna()
        tr3 = df[tr3_mask]
        if len(tr3) >= 5000:
            sw3 = _time_decay_weights(tr3["date"], q_start, half_life_days=240.0, floor_w=0.25)
            m3l = lgb.LGBMRegressor(**LGB_STOCK_PARAMS)
            m3l.fit(tr3[factors], np.clip(tr3["ret_t3_long"].to_numpy(float), -9.0, 12.0), sample_weight=sw3)
            p3l_tr = m3l.predict(tr3[factors])
            df.loc[q_idx, "p_t3l"] = m3l.predict(df.loc[q_idx, factors])
            df.loc[q_idx, "g_t3l"] = max(0.45, float(np.percentile(p3l_tr, 92)))

            m3s = lgb.LGBMRegressor(**LGB_STOCK_PARAMS)
            m3s.fit(tr3[factors], np.clip(tr3["ret_t3_short"].to_numpy(float), -9.0, 12.0), sample_weight=sw3)
            p3s_tr = m3s.predict(tr3[factors])
            df.loc[q_idx, "p_t3s"] = m3s.predict(df.loc[q_idx, factors])
            df.loc[q_idx, "g_t3s"] = max(0.45, float(np.percentile(p3s_tr, 94)))

    oos_df = df[df["date"] >= oos_start].copy()
    lines.append("📅 盲測視窗：<b>2024-01 ~ 2026-12（3年每季滾動・T+1開盤進場・同股不疊倉組合模擬）</b>")

    def _fmt_port(label, tdf, all_d, slot_w):
        if tdf.empty:
            return f"• {label}：0筆 (模型判定無高勝率機會自動空手)"
        ra = tdf["net_ret"].to_numpy(float)
        eq_s = (tdf.groupby("exit_date")["net_ret"].sum() * slot_w).reindex(all_d, fill_value=0.0)
        return (
            f"• <b>{label}</b>：{len(tdf)}筆｜勝率 <b>{(ra>0).mean()*100:.1f}%</b>｜單筆均 <b>{ra.mean():+.2f}%</b>｜"
            f"PF <b>{_calc_pf(ra)}</b>｜組合淨值 <b>{eq_s.sum():+.1f}%</b> (MDD -{_calc_mdd(eq_s):.1f}%)"
        )

    t_old20, d_all = _sim_non_overlap_stock_slots(oos_df, "p_old20", "g_old20", "ret_t20_oc", "end_t20", max_slots=8, max_new_per_day=2)
    t_new20, _ = _sim_non_overlap_stock_slots(oos_df, "p_new20", "g_new20", "ret_t20_oc", "end_t20", max_slots=8, max_new_per_day=2)
    t_3l, _ = _sim_non_overlap_stock_slots(oos_df, "p_t3l", "g_t3l", "ret_t3_long", "end_t3", max_slots=5, max_new_per_day=2)
    t_3s, _ = _sim_non_overlap_stock_slots(oos_df, "p_t3s", "g_t3s", "ret_t3_short", "end_t3", max_slots=5, max_new_per_day=2)

    lines.append("<b>[A] 個股 T+20 波段多單（最多持倉8檔，單檔佔12.5%）：</b>")
    lines.append(_fmt_port("① 現行舊版 T+20 (中位數標籤/無去重)", t_old20, d_all, 0.125))
    lines.append(_fmt_port("② 升級版 T+20 (絕對報酬+去重+權證流)", t_new20, d_all, 0.125))
    lines.append("<b>[B] 個股 T+3 短線多空（僅3天隔離帶，最多持倉5檔，單檔佔15%）：</b>")
    lines.append(_fmt_port("③ 純ML自學 T+3 個股短多", t_3l, d_all, 0.15))
    lines.append(_fmt_port("④ 純ML自學 T+3 個股短空 (含信心門檻)", t_3s, d_all, 0.15))

    return lines


def main():
    now_tw = datetime.utcnow() + timedelta(hours=8)
    today_str = now_tw.strftime("%Y-%m-%d")
    start_5y = (now_tw - timedelta(days=1860)).strftime("%Y-%m-%d")
    rng = np.random.default_rng(20261222)

    tx_df = prepare_tx_daily_df(start_5y, today_str)

    header = [
        f"🤖 <b>【全週期純ML自學引擎 vs 現役規則主力・無偷看滾動盲測大對決】</b>（{today_str}）",
        "🔬 嚴格 Walk-Forward 樣本外測試｜真實 T+1 / 09:15 進場扣成本｜並列『獨立雙軌 vs 合併共振』",
        "━━━━━━━━━━━━━━━━━━",
    ]
    sec1 = run_battle1_hedge_shield_and_ml(tx_df, rng)
    sec2 = run_battle2_tx_intraday_0lag_ml(tx_df)
    sec3 = run_battle3_stock_5m_0lag_ml()
    sec4 = run_battle4_daily_swing_and_short_term()

    send_chunked_telegram([header + sec1, sec2 + sec3, sec4])


if __name__ == "__main__":
    main()
